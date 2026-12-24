#!/usr/bin/env python3
"""Progress media for the story and the README: every imagination we built, side by side.

All models start from the same 4 real val frames and receive the same scripted button presses
(the autoplay player). A real recording from the same start is shown for reference; it follows
its own recorded buttons, not the script.

Writes to docs/story/figures/ (tracked by git):
  progress_01_side_by_side.gif   one game, all models, --seconds of play
  progress_02_strip.png          4 games x moments (0, 1, 2, 5, 10, 20, 30 s), one block per model
  progress_03_health.png         30-second health curves of all models (from autoplay report.json)

  .venv/bin/python scripts/make_progress_media.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.autoplay import FPS, scripted_actions  # noqa: E402
from src.dataset import ACTION_HINTS  # noqa: E402
from src.world import N_START_FRAMES, load_world  # noqa: E402

OUT = ROOT / "docs" / "story" / "figures"

# (label, checkpoint, temperature, autoplay report folder)
MODELS = [
    ("1. VAE + GRU", "runs/dynamics/d3_actions/best.pt", None, "d3_actions"),
    ("2. VAE + MDN", "runs/dynamics/d6_mdn/best.pt", 0.5, "d6_mdn_t0.5"),
    ("3. Diffusion (ours)", "runs/diffusion/diff1/best.pt", None, "diff1"),
]
DIAMOND_REPORT = "diamond_reference"


def font(size: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def tile(gray: np.ndarray, scale: int) -> Image.Image:
    return Image.fromarray(gray).resize((64 * scale, 64 * scale), Image.NEAREST).convert("RGB")


def play_all(device, starts: np.ndarray, acts: np.ndarray, frames_va, actions_va, seed: int) -> dict[str, np.ndarray]:
    """label -> [G, n+1, 64, 64] uint8 (index 0 = last real start frame)."""
    out = {}
    start_frames = torch.from_numpy(np.asarray(frames_va[starts, :N_START_FRAMES])).to(device)
    start_actions = torch.from_numpy(actions_va[starts, :N_START_FRAMES]).to(device)
    a_t = torch.from_numpy(acts).to(device)
    for label, ckpt, temp, _ in MODELS:
        torch.manual_seed(seed)
        world = load_world(ROOT / ckpt, device, temperature=temp)
        world.reset(start_frames, start_actions)
        frames = [start_frames[:, -1].cpu().numpy()]
        for t in range(acts.shape[1]):
            frames.append(world.step(a_t[:, t]).cpu().numpy())
        out[label] = np.stack(frames, axis=1)
        print(f"played {label}")
        del world
        torch.cuda.empty_cache()
    return out


def real_clip(timeline: np.ndarray, pos: int, n: int) -> np.ndarray:
    return timeline[pos : pos + n + 1]


def side_by_side_gif(dreams: dict, real: np.ndarray, acts: np.ndarray, path: Path, scale: int = 3) -> None:
    labels = ["Real game (recorded)"] + list(dreams)
    cell, head, foot, gap = 64 * scale, 30, 26, 6
    f_lab, f_info = font(14), font(13)
    n = acts.shape[1]
    gif = []
    for t in range(n + 1):
        canvas = Image.new("RGB", (len(labels) * (cell + gap) - gap, head + cell + foot), (18, 18, 18))
        d = ImageDraw.Draw(canvas)
        panels = [real[t]] + [dreams[k][0, t] for k in dreams]
        for i, (lab, fr) in enumerate(zip(labels, panels)):
            x = i * (cell + gap)
            color = (120, 200, 255) if i == 0 else ((80, 220, 140) if "Diffusion" in lab else (255, 190, 90))
            d.text((x + 4, 7), lab, fill=color, font=f_lab)
            canvas.paste(tile(fr, scale), (x, head))
        btn = ACTION_HINTS[int(acts[0, t - 1])] if t else "start (real)"
        d.text((4, head + cell + 5), f"{t / FPS:4.1f} s   scripted button: {btn}   (real game follows its own recorded buttons)",
               fill=(230, 230, 230), font=f_info)
        gif.append(canvas)
    gif[0].save(path, save_all=True, append_images=gif[1:], duration=1000 // FPS, loop=0, optimize=True)


def strip(dreams: dict, reals: list[np.ndarray], path: Path, seconds: int, scale: int = 2) -> None:
    marks = [s for s in (0, 1, 2, 5, 10, 20, 30) if s <= seconds]
    games = range(len(reals))
    cell, lab_w, gap, head = 64 * scale, 150, 10, 22
    blocks = [("Real game (recorded)", np.stack(reals))] + list(dreams.items())
    h = head + len(blocks) * (len(games) * (cell + 2) + gap)
    canvas = Image.new("RGB", (lab_w + len(marks) * (cell + 2), h), (18, 18, 18))
    d = ImageDraw.Draw(canvas)
    for c, s in enumerate(marks):
        d.text((lab_w + c * (cell + 2) + 4, 4), "start" if s == 0 else f"{s} s", fill=(255, 255, 255), font=font(13))
    y = head
    for lab, fr in blocks:
        color = (120, 200, 255) if lab.startswith("Real") else ((80, 220, 140) if "Diffusion" in lab else (255, 190, 90))
        d.text((6, y + 6), lab.replace(" (", "\n("), fill=color, font=font(13))
        for g in games:
            for c, s in enumerate(marks):
                canvas.paste(tile(fr[g, min(s * FPS, fr.shape[1] - 1)], scale), (lab_w + c * (cell + 2), y))
            y += cell + 2
        y += gap
    canvas.save(path)


def health_chart(path: Path) -> None:
    base = ROOT / "outputs" / "figures" / "autoplay"
    series = [(lab, base / rep / "report.json") for lab, _, _, rep in MODELS]
    series.append(("DIAMOND (reference, its own RGB data)", base / DIAMOND_REPORT / "report.json"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    real = None
    for lab, p in series:
        if not p.is_file():
            print(f"missing {p}; run scripts/autoplay.py for it")
            continue
        rep = json.loads(p.read_text())
        real = real or rep.get("references", {}).get("real_game")
        ps = rep["per_second"]
        style = dict(lw=2.5, color="tab:green") if "Diffusion" in lab else (
            dict(lw=1.5, ls="--", color="gray") if "DIAMOND" in lab else dict(lw=1.5))
        secs = np.arange(1, len(ps["peak"]) + 1)
        for ax, key in zip(axes, ("peak", "enemy_px", "ship_obeys")):
            ax.plot(secs, ps[key], label=lab, **style)
    titles = {"peak": "Sharpness: brightest enemy-area pixel", "enemy_px": "Lit pixels above the ship (blobs inflate this)",
              "ship_obeys": "Ship moves the way the button says"}
    for ax, key in zip(axes, ("peak", "enemy_px", "ship_obeys")):
        if real and key in real:
            ax.axhline(real[key], color="tab:blue", ls=":", label="real game")
        ax.set_title(titles[key], fontsize=10)
        ax.set_xlabel("seconds of imagined play")
    axes[2].set_ylim(0, 1.05)
    axes[0].legend(fontsize=8)
    fig.suptitle("30 seconds of play, same scripted player: how each imagination holds up")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--gif-seconds", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gif-game", type=int, default=1, help="Which of the 4 strip games goes in the GIF")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    device = torch.device(cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")
    processed = ROOT / cfg["data"]["processed_dir"] / "val"
    frames_va = np.load(processed / "frames.npy", mmap_mode="r")
    actions_va = np.load(processed / "actions.npy")
    stride = int(cfg["data"]["stride"])

    starts = np.linspace(0, len(frames_va) - 1, 6).astype(np.int64)[1:5]
    n = args.seconds * FPS
    rng = np.random.default_rng(args.seed)
    acts = np.stack([scripted_actions(rng, n) for _ in starts])
    dreams = play_all(device, starts, acts, frames_va, actions_va, args.seed)

    # Real recordings from the same moments: consecutive windows overlap by (T - stride) frames.
    reals = []
    for s in starts:
        clip = [np.asarray(frames_va[s, N_START_FRAMES - 1 :])]
        w = s + 1
        while sum(len(c) for c in clip) < n + 1 and w < len(frames_va):
            clip.append(np.asarray(frames_va[w, frames_va.shape[1] - stride :]))
            w += 1
        clip = np.concatenate(clip)
        if len(clip) < n + 1:
            clip = np.concatenate([clip, np.repeat(clip[-1:], n + 1 - len(clip), axis=0)])
        reals.append(clip[: n + 1])

    OUT.mkdir(parents=True, exist_ok=True)
    g = args.gif_game
    m = args.gif_seconds * FPS
    side_by_side_gif({k: v[g : g + 1, : m + 1] for k, v in dreams.items()}, reals[g][: m + 1], acts[g : g + 1, :m],
                     OUT / "progress_01_side_by_side.gif")
    strip(dreams, reals, OUT / "progress_02_strip.png", args.seconds)
    health_chart(OUT / "progress_03_health.png")
    print(f"Wrote {OUT}/progress_01_side_by_side.gif, progress_02_strip.png, progress_03_health.png")


if __name__ == "__main__":
    main()
