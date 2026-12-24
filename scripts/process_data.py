#!/usr/bin/env python3
"""Build processed Atari windows under data/processed/<game>/.

Example (small pilot set ~200k source frames):
  .venv/bin/python scripts/process_data.py --max-frames 200000 --preview
  .venv/bin/python scripts/process_data.py --game UpNDown --max-frames 200000 --preview
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import (  # noqa: E402
    ACTION_HINTS,
    DEFAULT_PROCESSED,
    DEFAULT_RAW,
    GAME_ACTION_HINTS,
    episode_id,
    iter_windows,
    list_episodes,
    load_episode_arrays,
    make_episode_splits,
    save_split_arrays,
)

GAMES = {
    "DemonAttack": {
        "raw": DEFAULT_RAW,
        "out": DEFAULT_PROCESSED,
    },
    "UpNDown": {
        "raw": ROOT / "data" / "raw" / "UpNDown" / "jat" / "atari-upndown",
        "out": ROOT / "data" / "processed" / "UpNDown",
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", choices=tuple(GAMES), default="DemonAttack")
    p.add_argument("--raw-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--frame-size", type=int, default=64)
    p.add_argument("--window-length", type=int, default=16)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument(
        "--max-frames",
        type=int,
        default=200_000,
        help="Max source frames to consume from train+val (0 = all). Test is capped separately.",
    )
    p.add_argument(
        "--test-frame-cap",
        type=int,
        default=8_000,
        help="Max frames per test episode for the pilot set (0 = full).",
    )
    p.add_argument("--preview", action="store_true")
    return p.parse_args()


def add_windows(
    buf: dict,
    eid: str,
    frames,
    actions,
    window_length: int,
    stride: int,
) -> int:
    n0 = len(buf["frames"])
    for w_frames, w_actions in iter_windows(frames, actions, window_length, stride):
        buf["frames"].append(w_frames)
        buf["actions"].append(w_actions)
        buf["episode_ids"].append(eid)
    return len(buf["frames"]) - n0


def main() -> None:
    args = parse_args()
    spec = GAMES[args.game]
    args.raw_dir = args.raw_dir or spec["raw"]
    args.out_dir = args.out_dir or spec["out"]
    hints = GAME_ACTION_HINTS[args.game]
    episodes = list_episodes(args.raw_dir)
    if not episodes:
        raise SystemExit(f"No episodes under {args.raw_dir}")

    splits = make_episode_splits(episodes, seed=args.seed, val_ratio=args.val_ratio)
    id_to_ref = {episode_id(e): e for e in episodes}

    print(f"Episodes: {len(episodes)}")
    for name, ids in splits.items():
        print(f"  {name}: {len(ids)} -> {ids}")

    buffers = {
        k: {"frames": [], "actions": [], "episode_ids": []} for k in ("train", "val", "test")
    }
    total_budget = args.max_frames if args.max_frames > 0 else 10**18
    # Reserve ~10% of the pilot budget for val so train cannot starve it.
    val_budget = max(args.window_length * 64, int(total_budget * 0.1)) if total_budget < 10**18 else 10**18
    train_budget = max(args.window_length, total_budget - val_budget) if total_budget < 10**18 else 10**18

    def consume(split_name: str, budget: int) -> int:
        used = 0
        for eid in sorted(splits[split_name]):
            if used >= budget:
                break
            ref = id_to_ref[eid]
            print(f"[{split_name}] {eid} (len={ref.length})")
            frames, actions, _ = load_episode_arrays(
                ref, raw_dir=args.raw_dir, frame_size=args.frame_size
            )
            remaining = budget - used
            if frames.shape[0] > remaining:
                take = max(args.window_length, remaining)
                frames = frames[:take]
                actions = actions[:take]
            n = add_windows(
                buffers[split_name],
                eid,
                frames,
                actions,
                args.window_length,
                args.stride,
            )
            used += frames.shape[0]
            print(f"  windows=+{n}  frames_used={used}/{budget}")
        return used

    train_used = consume("train", train_budget)
    val_used = consume("val", val_budget)
    print(f"Budget split: train_used={train_used}/{train_budget} val_used={val_used}/{val_budget}")

    # Test: always include, optionally capped per episode for the pilot.
    for eid in sorted(splits["test"]):
        ref = id_to_ref[eid]
        print(f"[test] {eid} (len={ref.length})")
        frames, actions, _ = load_episode_arrays(
            ref, raw_dir=args.raw_dir, frame_size=args.frame_size
        )
        if args.test_frame_cap > 0:
            frames = frames[: args.test_frame_cap]
            actions = actions[: args.test_frame_cap]
        n = add_windows(
            buffers["test"], eid, frames, actions, args.window_length, args.stride
        )
        print(f"  windows=+{n}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "game": args.game,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(args.raw_dir.resolve()),
        "frame_size": args.frame_size,
        "window_length": args.window_length,
        "stride": args.stride,
        "seed": args.seed,
        "max_frames": args.max_frames,
        "test_frame_cap": args.test_frame_cap,
        "episode_splits": splits,
        "counts": {},
    }

    for split_name, buf in buffers.items():
        if not buf["frames"]:
            print(f"WARNING: no windows for {split_name}")
            continue
        meta = {
            "split": split_name,
            "n_windows": len(buf["frames"]),
            "window_length": args.window_length,
            "frame_size": args.frame_size,
            "n_channels": 1,
            "dtype_frames": "uint8",
            "episode_ids": sorted(set(buf["episode_ids"])),
            "action_hints": {str(k): v for k, v in hints.items()},
            "frame_channel": "last (current frame of the JAT RGBA stack)",
        }
        out = args.out_dir / split_name
        save_split_arrays(out, buf["frames"], buf["actions"], meta)
        manifest["counts"][split_name] = {
            "windows": len(buf["frames"]),
            "episodes": len(set(buf["episode_ids"])),
        }
        print(f"Wrote {out} ({len(buf['frames'])} windows)")

    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {args.out_dir / 'manifest.json'}")

    if args.preview:
        _write_preview(args.out_dir, buffers["train"]["frames"])


def _write_preview(out_dir: Path, train_windows: list) -> None:
    from PIL import Image, ImageDraw

    if not train_windows:
        return
    win = train_windows[0]
    n = min(8, win.shape[0])
    cell = win.shape[1]
    scale = 4
    canvas = Image.new("L", (cell * scale * n, cell * scale + 24), 20)
    draw = ImageDraw.Draw(canvas)
    for i in range(n):
        tile = Image.fromarray(win[i], mode="L").resize(
            (cell * scale, cell * scale), Image.NEAREST
        )
        canvas.paste(tile, (i * cell * scale, 0))
        draw.text((i * cell * scale + 4, cell * scale + 4), f"t={i}", fill=220)
    path = out_dir / "preview_train_window0.png"
    canvas.convert("RGB").save(path)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
