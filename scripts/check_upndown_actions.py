#!/usr/bin/env python3
"""Check what each UpNDown action id does, from the processed recordings.

UpNDown's ALE minimal set is NOOP, FIRE, UP, DOWN, UPFIRE, DOWNFIRE.
LEFT and RIGHT are not in the set. The generic Atari list (3 RIGHT, 4 LEFT, 5 DOWN)
is wrong for this game.

What we measure, inside each 16-frame window:
  - vertical road scroll: UP and DOWN should push the playfield opposite ways
  - hop: FIRE / UPFIRE / DOWNFIRE should lift the bright car (smaller y)

  .venv/bin/python scripts/check_upndown_actions.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import UPNDOWN_ACTION_HINTS  # noqa: E402

N_ACTIONS = 6
PLAY = slice(8, 58)
BRIGHT = 140


def vshift(a: np.ndarray, b: np.ndarray, maxs: int = 4) -> int:
    """Best integer row shift that aligns playfield row-means of a onto b."""
    ra = a[PLAY].mean(axis=1).astype(np.float32)
    rb = b[PLAY].mean(axis=1).astype(np.float32)
    ra -= ra.mean()
    rb -= rb.mean()
    best_s, best = 0, -1e9
    for s in range(-maxs, maxs + 1):
        if s >= 0:
            aa, bb = ra[s:], rb[: len(rb) - s]
        else:
            aa, bb = ra[:s], rb[-s:]
        if len(aa) < 10:
            continue
        denom = float(np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-6)
        score = float(np.dot(aa, bb) / denom)
        if score > best:
            best_s, best = s, score
    return best_s


def bright_y(frame: np.ndarray) -> float:
    play = frame.copy()
    play[:8] = 0
    play[58:] = 0
    mask = play > BRIGHT
    if int(mask.sum()) < 4:
        return float("nan")
    ys, _xs = np.where(mask)
    return float(ys.mean())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed" / "UpNDown")
    p.add_argument("--split", default="train")
    p.add_argument("--max-windows", type=int, default=4000)
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "figures" / "check_upndown_actions")
    args = p.parse_args()

    d = args.processed_dir / args.split
    frames = np.load(d / "frames.npy", mmap_mode="r")
    actions = np.load(d / "actions.npy")
    n = min(len(actions), args.max_windows)
    t = actions.shape[1]
    print(f"{args.split}: using {n} / {len(actions)} windows x {t} frames")

    shifts = {k: [] for k in range(N_ACTIONS)}
    hops = {k: [] for k in range(N_ACTIONS)}
    for i in range(n):
        block = np.asarray(frames[i])
        for k in range(t - 1):
            a = int(actions[i, k])
            shifts[a].append(vshift(block[k], block[k + 1]))
            y0, y1 = bright_y(block[k]), bright_y(block[k + 1])
            if np.isfinite(y0) and np.isfinite(y1):
                hops[a].append(y1 - y0)

    report = {"split": args.split, "n_windows": n, "actions": {}}
    print("  id  name       n     road_shift   hop_dy (neg = car moves up)")
    for k in range(N_ACTIONS):
        row = {
            "name": UPNDOWN_ACTION_HINTS[k],
            "count": len(shifts[k]),
            "mean_road_shift": float(np.mean(shifts[k])) if shifts[k] else float("nan"),
            "mean_hop_dy": float(np.mean(hops[k])) if hops[k] else float("nan"),
            "hop_count": len(hops[k]),
        }
        report["actions"][k] = row
        print(
            f"  {k:2d}  {row['name']:<8s} {row['count']:6d}  {row['mean_road_shift']:+7.2f}     {row['mean_hop_dy']:+6.2f}"
        )

    up = report["actions"][2]["mean_road_shift"]
    down = report["actions"][3]["mean_road_shift"]
    fire_hop = np.nanmean(
        [report["actions"][k]["mean_hop_dy"] for k in (1, 4, 5)]
    )
    noop_hop = report["actions"][0]["mean_hop_dy"]
    opposite = np.isfinite(up) and np.isfinite(down) and (up * down < 0) and abs(up - down) > 0.15
    hops_ok = np.isfinite(fire_hop) and np.isfinite(noop_hop) and fire_hop < noop_hop - 0.2
    ok = bool(opposite and hops_ok)
    report["up_down_opposite_scroll"] = bool(opposite)
    report["fire_hops_more_than_noop"] = bool(hops_ok)
    report["labels_match_motion"] = ok
    print(
        f"\nUP vs DOWN road shift opposite: {'PASS' if opposite else 'FAIL'} "
        f"(UP {up:+.2f}, DOWN {down:+.2f})"
    )
    print(
        f"FIRE family hops more than NOOP: {'PASS' if hops_ok else 'FAIL'} "
        f"(fire {fire_hop:+.2f}, NOOP {noop_hop:+.2f})"
    )
    print(f"Labels match motion: {'PASS' if ok else 'FAIL'}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
