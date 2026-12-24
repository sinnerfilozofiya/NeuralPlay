#!/usr/bin/env python3
"""Play loop for DemonAttack.

Modes:
  empty  — scrub a recorded window; keys print action ids (wiring check)
  model  — start from the last 4 real frames, then only the neural network (no ALE),
           running continuously at --fps with the keys you are holding (pygame).
           Works with a diffusion checkpoint (runs/diffusion/...) or VAE+GRU/MDN (runs/dynamics/...)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import ACTION_HINTS, DEFAULT_PROCESSED, GAME_ACTION_HINTS  # noqa: E402
from src.world import N_START_FRAMES, load_world  # noqa: E402

# OpenCV reports one key at a time, so the combined moves get their own keys.
KEY_TO_ACTION = {
    ord("s"): 0,  # NOOP
    ord(" "): 1,  # FIRE
    ord("d"): 2,  # RIGHT
    ord("a"): 3,  # LEFT
    ord("c"): 4,  # RIGHTFIRE
    ord("z"): 5,  # LEFTFIRE
}
UPNDOWN_KEY_TO_ACTION = {
    ord("s"): 0,  # NOOP (empty mode)
    ord(" "): 1,  # FIRE
    ord("w"): 2,  # UP
    ord("x"): 3,  # DOWN
    ord("c"): 4,  # UPFIRE
    ord("z"): 5,  # DOWNFIRE
}


def game_from_cfg(cfg: dict) -> str:
    return str((cfg.get("data") or {}).get("game") or "DemonAttack")


def hints_for(game: str) -> dict[int, str]:
    return GAME_ACTION_HINTS.get(game, ACTION_HINTS)


def keys_for(game: str) -> dict[int, int]:
    return UPNDOWN_KEY_TO_ACTION if game == "UpNDown" else KEY_TO_ACTION


def help_line(game: str) -> str:
    if game == "UpNDown":
        return "W/Up go up | S/Down go down | Space jump | C up+jump | Z down+jump | Q quit"
    return "A left | D right | Space fire | Z left+fire | C right+fire | S nothing | Q quit"


def load_config(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def load_window(processed_dir: Path, index: int = 0) -> np.ndarray:
    frames_path = processed_dir / "train" / "frames.npy"
    if not frames_path.is_file():
        raise FileNotFoundError(
            f"Missing {frames_path}. Run scripts/process_data.py first."
        )
    frames = np.load(frames_path, mmap_mode="r")
    idx = int(index) % len(frames)
    return np.array(frames[idx], copy=True, dtype=np.uint8)


def upscale_gray(frame: np.ndarray, scale: int = 8) -> np.ndarray:
    h, w = frame.shape[:2]
    return cv2.resize(frame, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)


def _fonts():
    try:
        return (
            ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14),
            ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16),
        )
    except OSError:
        f = ImageFont.load_default()
        return f, f


def draw_hud(
    gray_upscaled: np.ndarray,
    *,
    title: str,
    status: str,
    game: str = "DemonAttack",
) -> np.ndarray:
    rgb = np.stack([gray_upscaled] * 3, axis=-1)
    img = Image.fromarray(rgb)
    banner_h = 72
    canvas = Image.new("RGB", (img.width, img.height + banner_h), (18, 18, 18))
    canvas.paste(img, (0, banner_h))
    draw = ImageDraw.Draw(canvas)
    font, font_big = _fonts()
    draw.text((8, 6), title, fill=(80, 220, 180), font=font_big)
    draw.text((8, 28), help_line(game), fill=(200, 200, 200), font=font)
    draw.text((8, 48), status, fill=(255, 220, 120), font=font)
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("empty", "model"), default="model")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    p.add_argument("--processed-dir", type=Path, default=None)
    p.add_argument("--frame-index", type=int, default=0)
    p.add_argument("--scale", type=int, default=8)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--dynamics-checkpoint", type=Path, default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--temperature", type=float, default=None,
                   help="Model mode, MDN only: randomness of the imagined future (0 = most likely)")
    p.add_argument("--fps", type=int, default=15, help="Model mode: the data is 15 steps per second")
    p.add_argument("--start-split", choices=("train", "val"), default="val",
                   help="Model mode: where the real start frame comes from")
    p.add_argument("--record", type=Path, default=None,
                   help="Model mode: save the window as <path>.mp4 and a half-size <path>.gif on exit")
    p.add_argument("--autopilot", type=int, default=0, metavar="SECONDS",
                   help="Model mode: the scripted player holds the buttons for this many seconds, then quits")
    p.add_argument("--latency-log", type=Path, default=None,
                   help="Model mode: write per-step input-to-display timings (JSON) here on exit")
    return p.parse_args()


def save_recording(frames: list[np.ndarray], path: Path, fps: int) -> None:
    """frames: RGB [H, W, 3] window captures."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    mp4 = path.with_suffix(".mp4")
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()
    small = [Image.fromarray(f).resize((w // 2, h // 2), Image.BILINEAR) for f in frames]
    small[0].save(path.with_suffix(".gif"), save_all=True, append_images=small[1:], duration=1000 // fps,
                  loop=0, optimize=True)
    print(f"Recorded {len(frames)} frames ({len(frames) / fps:.1f} s) to {mp4} and {path.with_suffix('.gif')}")


def run_empty(args: argparse.Namespace, processed: Path, game: str) -> None:
    hints = hints_for(game)
    keymap = keys_for(game)
    window_frames = load_window(processed, args.frame_index)
    t_max = int(window_frames.shape[0])
    print(f"Loaded window shape={window_frames.shape}")
    print("Empty mode: keypress advances RECORDED frames (not model).")
    if args.smoke:
        print("Smoke OK.")
        return

    t = 0
    last_action: int | None = None
    win = "NeuralPlay play (empty)"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    while True:
        view = upscale_gray(window_frames[t], args.scale)
        if last_action is None:
            status = f"t={t}/{t_max - 1} | press a key to advance"
        else:
            status = f"t={t}/{t_max - 1} | last {last_action} ({hints.get(last_action)})"
        canvas = draw_hud(
            view,
            title="Empty loop — recorded scrub (not a model)",
            game=game,
            status=status,
        )
        cv2.imshow(win, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        if key in keymap:
            last_action = keymap[key]
            t = (t + 1) % t_max
            print(f"action_id={last_action} ({hints.get(last_action)}) t={t}")
    cv2.destroyAllWindows()


def held_action(pressed, game: str = "DemonAttack") -> int:
    """Map the keys held right now to one action id for the selected game."""
    import pygame

    fire = pressed[pygame.K_SPACE]
    if game == "UpNDown":
        up = pressed[pygame.K_w] or pressed[pygame.K_UP]
        down = pressed[pygame.K_s] or pressed[pygame.K_DOWN]
        if up and down:
            up = down = False
        if up:
            return 4 if fire else 2
        if down:
            return 5 if fire else 3
        return 1 if fire else 0

    left = pressed[pygame.K_a] or pressed[pygame.K_LEFT]
    right = pressed[pygame.K_d] or pressed[pygame.K_RIGHT]
    if left and right:
        left = right = False
    if left:
        return 5 if fire else 3
    if right:
        return 4 if fire else 2
    return 1 if fire else 0


def load_start_frames(processed: Path, split: str) -> np.ndarray:
    frames_path = processed / split / "frames.npy"
    if not frames_path.is_file():
        raise FileNotFoundError(f"Missing {frames_path}. Run scripts/process_data.py first.")
    return np.load(frames_path, mmap_mode="r")


def run_model(args: argparse.Namespace, cfg: dict, processed: Path) -> None:
    game = game_from_cfg(cfg)
    hints = hints_for(game)
    import os

    if args.smoke:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    from scripts.autoplay import scripted_actions

    device_s = args.device or cfg.get("device", "cuda:0")
    if device_s.startswith("cuda") and not torch.cuda.is_available():
        device_s = "cpu"
    device = torch.device(device_s)

    default_ckpt = (cfg.get("imagination") or {}).get("checkpoint") or cfg["dynamics"]["checkpoint"]
    dyn_ckpt = Path(args.dynamics_checkpoint or default_ckpt)
    if not dyn_ckpt.is_absolute():
        dyn_ckpt = ROOT / dyn_ckpt
    if not dyn_ckpt.is_file():
        raise FileNotFoundError(f"Missing checkpoint {dyn_ckpt}. Train with scripts/train_diffusion.py")

    print(f"Loading imagination {dyn_ckpt}")
    world = load_world(dyn_ckpt, device, temperature=args.temperature)
    torch.manual_seed(args.frame_index)

    starts = load_start_frames(processed, args.start_split)
    start_actions = np.load(processed / args.start_split / "actions.npy")
    rng = np.random.default_rng(args.frame_index)
    window_idx = int(args.frame_index) % len(starts)

    def reset(idx: int) -> np.ndarray:
        frames = np.array(starts[idx, :N_START_FRAMES], dtype=np.uint8)
        world.reset(torch.from_numpy(frames[None]).to(device),
                    torch.from_numpy(start_actions[idx : idx + 1, :N_START_FRAMES]).to(device))
        return frames[-1]

    real_start = reset(window_idx)
    frame = real_start

    pygame.init()
    pygame_driver = pygame.display.get_driver()
    size = 64 * args.scale
    panel_h = 70
    screen = pygame.display.set_mode((size * 2 + 10, size + panel_h))
    pygame.display.set_caption(f"NeuralPlay — {game} imagined by a neural network")
    font = pygame.font.Font(None, 22)
    clock = pygame.time.Clock()

    def to_surface(gray: np.ndarray):
        rgb = np.repeat(gray.T[:, :, None], 3, axis=2)
        return pygame.transform.scale(pygame.surfarray.make_surface(rgb), (size, size))

    print(
        f"Model mode at {args.fps} fps: {N_START_FRAMES} real start frames, then only the neural network (no game engine).\n"
        + (
            "Hold W/Up or S/Down, Space to jump (combine them). Nothing held = NOOP.\n"
            if game == "UpNDown"
            else "Hold A/Left or D/Right to move, Space to fire (combine them). Nothing held = NOOP.\n"
        )
        + "P pause | R restart from a new real frame | Q/Esc quit"
    )
    step, paused, running = 0, False, True
    action = 0
    script = scripted_actions(rng, args.autopilot * args.fps) if args.autopilot else None
    recorded: list[np.ndarray] = []
    read_to_shown_ms: list[float] = []
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif ev.key == pygame.K_p:
                    paused = not paused
                elif ev.key == pygame.K_r:
                    window_idx = int(rng.integers(len(starts)))
                    real_start = reset(window_idx)
                    frame, step = real_start, 0

        if script is not None and step >= len(script):
            break
        t_read = time.perf_counter()
        if not paused:
            action = int(script[step]) if script is not None else held_action(pygame.key.get_pressed(), game)
            frame = world.step(torch.tensor([action], device=device))[0].cpu().numpy()
            step += 1

        screen.fill((18, 18, 18))
        screen.blit(to_surface(frame), (0, panel_h))
        screen.blit(to_surface(real_start), (size + 10, panel_h))
        lines = [
            (f"Imagined step {step} ({step / args.fps:.1f}s)   action: {hints[action]}"
             + ("   PAUSED" if paused else ""), (255, 220, 120)),
            (help_line(game) + "  P pause  R restart", (200, 200, 200)),
            (f"left: neural network only        right: the real start frame ({args.start_split} window {window_idx})",
             (80, 220, 180)),
        ]
        for i, (text, color) in enumerate(lines):
            screen.blit(font.render(text, True, color), (8, 6 + i * 21))
        pygame.display.flip()
        if not paused:
            read_to_shown_ms.append(1000 * (time.perf_counter() - t_read))
        if args.record is not None and not paused:
            recorded.append(pygame.surfarray.array3d(screen).transpose(1, 0, 2).copy())
        clock.tick(args.fps)

        if args.smoke and step >= 30:
            print(f"Smoke OK. {step} steps, last frame mean={frame.mean() / 255:.4f}")
            break

    pygame.quit()
    if args.record is not None and recorded:
        save_recording(recorded, args.record, args.fps)
    if args.latency_log is not None and read_to_shown_ms:
        ms = np.array(read_to_shown_ms[10:] or read_to_shown_ms)  # skip warm-up steps
        tick = 1000 / args.fps
        # Keys are read once per tick, so a press waits 0..tick ms (tick/2 on average) before it is read.
        stats = {"checkpoint": str(dyn_ckpt.relative_to(ROOT)) if dyn_ckpt.is_relative_to(ROOT) else str(dyn_ckpt),
                 "fps": args.fps, "steps": int(len(ms)), "video_driver": pygame_driver,
                 "read_to_shown_ms": {"mean": float(ms.mean()), "p50": float(np.median(ms)),
                                      "p95": float(np.percentile(ms, 95)), "max": float(ms.max())},
                 "tick_ms": tick,
                 "press_to_shown_ms_mean": float(tick / 2 + ms.mean()),
                 "press_to_shown_ms_worst": float(tick + np.percentile(ms, 95))}
        args.latency_log.parent.mkdir(parents=True, exist_ok=True)
        args.latency_log.write_text(json.dumps(stats, indent=2) + "\n")
        print(f"Latency: keys read -> frame shown {stats['read_to_shown_ms']['mean']:.1f} ms mean "
              f"(p95 {stats['read_to_shown_ms']['p95']:.1f}); key press -> shown "
              f"{stats['press_to_shown_ms_mean']:.1f} ms mean, {stats['press_to_shown_ms_worst']:.1f} ms worst "
              f"at {args.fps} fps. Wrote {args.latency_log}")
    print("Exited model play loop.")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    processed = Path(args.processed_dir or cfg["data"]["processed_dir"])
    if not processed.is_absolute():
        processed = ROOT / processed

    game = game_from_cfg(cfg)
    hints = hints_for(game)
    keymap = keys_for(game)
    if args.mode == "empty":
        for k, aid in sorted(keymap.items(), key=lambda kv: kv[1]):
            label = "space" if k == ord(" ") else chr(k)
            print(f"  key={label!r:6} -> {aid} {hints.get(aid)}")
        run_empty(args, processed, game)
    else:
        run_model(args, cfg, processed)


if __name__ == "__main__":
    main()
