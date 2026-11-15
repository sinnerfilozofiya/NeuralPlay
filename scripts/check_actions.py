#!/usr/bin/env python3
"""Find out what each DemonAttack action id really does, from the recordings alone.

For every frame we locate the player's ship (bright pixels just above the ground bar)
and measure:
  - movement: how far the ship moves left/right after action a_t
  - firing: whether new laser pixels appear just above the ship after a_t

Effects can show up a frame or two late (frame stacking, emulator delay), so every
measurement is repeated for lags 0..3 frames.

Example:
  .venv/bin/python scripts/check_actions.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import DEFAULT_PROCESSED  # noqa: E402
from src.metrics import ship_x  # noqa: E402

LASER_ROWS = slice(38, 52)  # space just above the ship where the player's laser starts
FG = 25  # 0.1 * 255
N_ACTIONS = 6


def laser_pixels(frames: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Bright pixels in a narrow column above the ship. frames [N,T,64,64], x [N,T]."""
    band = frames[..., LASER_ROWS, :] > FG  # [N,T,R,64]
    idx = np.arange(frames.shape[-1])
    near = np.abs(idx[None, None, :] - np.nan_to_num(x, nan=-100)[..., None]) <= 2  # [N,T,64]
    return (band & near[..., None, :]).sum(axis=(-2, -1)).astype(np.float64)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED)
    p.add_argument("--split", default="train")
    p.add_argument("--max-lag", type=int, default=3)
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "figures" / "check_actions")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    d = args.processed_dir / args.split
    frames = np.load(d / "frames.npy", mmap_mode="r")
    actions = np.load(d / "actions.npy")
    n, t = actions.shape
    print(f"{args.split}: {n} windows x {t} frames")

    xs, lasers = [], []
    for s in range(0, n, 1024):
        block = np.asarray(frames[s : s + 1024])
        x = ship_x(block)
        xs.append(x)
        lasers.append(laser_pixels(block, x))
    x = np.concatenate(xs)  # [N,T]
    laser = np.concatenate(lasers)
    print(f"ship found in {np.isfinite(x).mean():.1%} of frames")

    report = {"split": args.split, "ship_found_share": float(np.isfinite(x).mean()), "lags": {}}
    for lag in range(args.max_lag + 1):
        # action at time i, effect measured between frames i+lag and i+lag+1
        a = actions[:, : t - lag - 1]
        dx = x[:, lag + 1 :] - x[:, lag:-1] if lag + 1 < t else None
        dl = laser[:, lag + 1 :] - laser[:, lag:-1]
        dx = dx[:, : a.shape[1]]
        dl = dl[:, : a.shape[1]]
        rows = {}
        for k in range(N_ACTIONS):
            m = (a == k) & np.isfinite(dx)
            ml = a == k
            rows[k] = {
                "count": int(m.sum()),
                "mean_dx": float(dx[m].mean()) if m.any() else float("nan"),
                "share_left": float((dx[m] < -0.25).mean()) if m.any() else float("nan"),
                "share_right": float((dx[m] > 0.25).mean()) if m.any() else float("nan"),
                "share_new_laser": float((dl[ml] >= 2).mean()) if ml.any() else float("nan"),
            }
        report["lags"][lag] = rows
        print(f"\nlag {lag}: effect between frame t+{lag} and t+{lag + 1}")
        print("  id   count   mean dx (px)   moves left   moves right   new laser")
        for k, r in rows.items():
            print(
                f"  {k:2d} {r['count']:7d}   {r['mean_dx']:+8.3f}      {r['share_left']:7.1%}     "
                f"{r['share_right']:7.1%}     {r['share_new_laser']:7.1%}"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    save_chart(report, args.out_dir / "action_effects.png")
    print(f"\nWrote {args.out_dir}")


def save_chart(report: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lags = sorted(report["lags"], key=int)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    width = 0.8 / len(lags)
    for j, lag in enumerate(lags):
        rows = report["lags"][lag]
        ids = sorted(rows, key=int)
        pos = np.arange(len(ids)) + j * width
        axes[0].bar(pos, [rows[k]["mean_dx"] for k in ids], width, label=f"lag {lag}")
        axes[1].bar(pos, [rows[k]["share_new_laser"] for k in ids], width, label=f"lag {lag}")
    for ax, title in zip(axes, ("ship movement after action (px, + = right)", "new laser above ship after action")):
        ax.set_xticks(np.arange(N_ACTIONS) + 0.4 - width / 2)
        ax.set_xticklabels([f"id {k}" for k in range(N_ACTIONS)])
        ax.set_title(title, fontsize=10)
        ax.axhline(0, color="k", lw=0.6)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
