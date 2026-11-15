#!/usr/bin/env python3
"""Watch the frozen VAE redraw DemonAttack frames, side by side with the real game.

Panels: real frame | VAE reconstruction | overlay (green drawn, red missed, blue drawn but not real).
Frames come from the val split (games the VAE never trained on), played as a continuous video.

Keys:
  Space  play / pause
  D / A  next / previous frame (while paused)
  R      jump to a random point
  S      save a screenshot to outputs/figures/view_vae/
  Q/Esc  quit

Example:
  .venv/bin/python scripts/view_vae.py
  .venv/bin/python scripts/view_vae.py --save-gif 200     # no window; writes a GIF instead
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import error_overlay, fg_metrics, load_hud_mask  # noqa: E402
from src.models import load_frozen_vae  # noqa: E402

OUT = ROOT / "outputs" / "figures" / "view_vae"


def timeline(frames: np.ndarray, stride: int) -> np.ndarray:
    """Windows overlap by (T - stride); take the first `stride` frames of each for one continuous stream."""
    return frames[:, :stride].reshape(-1, *frames.shape[2:])


@torch.no_grad()
def reconstruct(vae, frame_u8: np.ndarray, device) -> np.ndarray:
    x = torch.from_numpy(frame_u8).float().div(255).view(1, 1, *frame_u8.shape).to(device)
    return vae.decode(vae.encode_mu(x))[0, 0].clamp(0, 1).cpu().numpy()


def compose(real_u8: np.ndarray, recon: np.ndarray, scale: int, label: str) -> np.ndarray:
    """BGR image: three panels plus a caption bar."""
    real = real_u8.astype(np.float32) / 255.0
    panels = [
        cv2.cvtColor(real_u8, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor((recon * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(error_overlay(recon, real), cv2.COLOR_RGB2BGR),
    ]
    size = real_u8.shape[0] * scale
    gap = np.full((size, 6, 3), 40, np.uint8)
    row = []
    for i, p in enumerate(panels):
        row.append(cv2.resize(p, (size, size), interpolation=cv2.INTER_NEAREST))
        if i < 2:
            row.append(gap)
    body = np.hstack(row)
    bar = np.full((52, body.shape[1], 3), 25, np.uint8)
    titles = ["real game", "VAE redraw", "green=drawn red=missed blue=extra"]
    for i, t in enumerate(titles):
        cv2.putText(bar, t, (i * (size + 6) + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 230, 200), 1)
    cv2.putText(bar, label, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    return np.vstack([bar, body])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    p.add_argument("--vae", type=Path, default=None, help="Default: visual.checkpoint from config")
    p.add_argument("--split", default="val", choices=("train", "val"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--scale", type=int, default=6)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--save-gif", type=int, default=0, help="If >0, write this many frames to a GIF and exit")
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    device = torch.device(args.device or (cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu"))
    processed = ROOT / cfg["data"]["processed_dir"]
    vae_path = args.vae or ROOT / cfg["visual"]["checkpoint"]
    vae = load_frozen_vae(vae_path, device)
    hud = load_hud_mask(processed / "hud_mask.npy")

    frames = timeline(np.load(processed / args.split / "frames.npy", mmap_mode="r"), int(cfg["data"]["stride"]))
    n = len(frames)
    print(f"VAE: {vae_path}\n{args.split}: {n} frames")

    def render(i: int, status: str = "") -> np.ndarray:
        real = np.asarray(frames[i])
        recon = reconstruct(vae, real, device)
        m = fg_metrics(torch.from_numpy(recon)[None, None], torch.from_numpy(real / 255.0).float()[None, None], hud)
        label = (
            f"frame {i}/{n - 1}   play_recall {m['play_recall']:.2f}   "
            f"play_precision {m['play_precision']:.2f}   {status}"
        )
        return compose(real, recon, args.scale, label)

    if args.save_gif > 0:
        OUT.mkdir(parents=True, exist_ok=True)
        imgs = [
            Image.fromarray(cv2.cvtColor(render(i), cv2.COLOR_BGR2RGB))
            for i in range(args.start, min(args.start + args.save_gif, n))
        ]
        path = OUT / f"{args.split}_{args.start}_{len(imgs)}.gif"
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / args.fps), loop=0)
        print(f"Wrote {path}")
        return

    i = args.start
    playing = True
    rng = np.random.default_rng()
    win = "NeuralPlay VAE viewer"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    print("This is a recorded game: it tests whether the VAE can redraw what it sees. Keys do not control it.")
    print("Space play/pause | D/A step (paused) | R random | S screenshot | Q quit")
    frame_ms = 1000.0 / args.fps
    next_tick = time.monotonic() * 1000 + frame_ms
    img = render(i, "playing")
    while True:
        cv2.imshow(win, img)
        key = cv2.waitKey(10) & 0xFF
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:  # window closed with the X button
            break
        redraw = False
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            playing = not playing
            redraw = True
        elif key == ord("d") and not playing:
            i, redraw = (i + 1) % n, True
        elif key == ord("a") and not playing:
            i, redraw = (i - 1) % n, True
        elif key == ord("r"):
            i, redraw = int(rng.integers(n)), True
        elif key == ord("s"):
            OUT.mkdir(parents=True, exist_ok=True)
            path = OUT / f"{args.split}_frame_{i:05d}.png"
            cv2.imwrite(str(path), img)
            print(f"saved {path}")
        # Advance on a clock, so pressing keys never speeds playback up.
        now = time.monotonic() * 1000
        if playing and now >= next_tick:
            i, redraw = (i + 1) % n, True
            next_tick = now + frame_ms
        if redraw:
            img = render(i, "playing" if playing else "paused")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
