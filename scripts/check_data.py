#!/usr/bin/env python3
"""Stage 0: sanity-check the processed DemonAttack data before any training.

No model is involved. For each split it reports shapes, pixel statistics, how
much of each frame is foreground (pixels brighter than the threshold), the
action balance, and how often consecutive frames are identical. It also writes
a frame grid with the foreground mask under each frame.

Example:
  .venv/bin/python scripts/check_data.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import ACTION_HINTS, DEFAULT_PROCESSED  # noqa: E402


def action_hints_for(processed_dir: Path) -> dict[int, str]:
    meta = processed_dir / "train" / "meta.json"
    if meta.is_file():
        raw = json.loads(meta.read_text()).get("action_hints") or {}
        if raw:
            return {int(k): v for k, v in raw.items()}
    return ACTION_HINTS

SPLITS = ("train", "val", "test")


def split_stats(frames: np.ndarray, actions: np.ndarray, fg_thresh_u8: int, hints: dict[int, str],
                chunk: int = 512) -> dict:
    """frames: uint8 [N,T,H,W] (memory-mapped), actions: [N,T]."""
    n, t, h, w = frames.shape
    hist = np.zeros(256, dtype=np.int64)
    fg_frac_per_frame = []
    identical_next = 0
    pairs = 0
    for s in range(0, n, chunk):
        block = np.asarray(frames[s : s + chunk])
        hist += np.bincount(block.reshape(-1), minlength=256)
        fg = block > fg_thresh_u8
        fg_frac_per_frame.append(fg.mean(axis=(2, 3)).reshape(-1))
        same = np.all(block[:, 1:] == block[:, :-1], axis=(2, 3))
        identical_next += int(same.sum())
        pairs += same.size
    fg_frac = np.concatenate(fg_frac_per_frame)
    total = hist.sum()
    values = np.arange(256)
    mean = float((hist * values).sum() / total) / 255.0
    act_counts = np.bincount(np.asarray(actions).reshape(-1), minlength=len(hints))
    return {
        "windows": int(n),
        "window_length": int(t),
        "frame_hw": [int(h), int(w)],
        "dtype": str(frames.dtype),
        "pixel_min": int(np.nonzero(hist)[0].min()) / 255.0,
        "pixel_max": int(np.nonzero(hist)[0].max()) / 255.0,
        "pixel_mean": mean,
        "fg_pixel_share": float(hist[fg_thresh_u8 + 1 :].sum() / total),
        "fg_share_per_frame": {
            "p05": float(np.percentile(fg_frac, 5)),
            "median": float(np.median(fg_frac)),
            "p95": float(np.percentile(fg_frac, 95)),
        },
        "frames_with_no_fg": float((fg_frac == 0).mean()),
        "flash_frames_fg_over_30pct": float((fg_frac > 0.3).mean()),
        "identical_consecutive_frames": float(identical_next / max(pairs, 1)),
        "action_share": {
            f"{i}_{hints[i]}": float(c / act_counts.sum()) for i, c in enumerate(act_counts)
        },
        "_hist": hist,
    }


def row_fg_share(frames: np.ndarray, fg_thresh_u8: int, chunk: int = 512) -> np.ndarray:
    """Share of foreground pixels in each image row, averaged over all frames."""
    count = np.zeros(frames.shape[2], dtype=np.float64)
    total = 0
    for s in range(0, frames.shape[0], chunk):
        block = np.asarray(frames[s : s + chunk]) > fg_thresh_u8
        count += block.mean(axis=3).sum(axis=(0, 1))
        total += block.shape[0] * block.shape[1]
    return count / total


def hud_mask(size: int, play_top: int, play_bottom: int) -> np.ndarray:
    """True outside the play area rows [play_top, play_bottom)."""
    mask = np.ones((size, size), dtype=bool)
    mask[play_top:play_bottom] = False
    return mask


def save_frame_grid(
    split_frames: dict[str, np.ndarray],
    out_path: Path,
    fg_thresh_u8: int,
    per_split: int = 8,
    scale: int = 3,
    seed: int = 0,
) -> None:
    """One block per split: a row of frames and, under it, their foreground masks (white = fg)."""
    rng = np.random.default_rng(seed)
    cell = 64 * scale
    label_h = 18
    rows = []
    for name, frames in split_frames.items():
        idx = rng.choice(frames.shape[0], size=per_split, replace=False)
        ts = rng.integers(0, frames.shape[1], size=per_split)
        imgs = [np.asarray(frames[i, t]) for i, t in zip(idx, ts)]
        masks = [((im > fg_thresh_u8) * 255).astype(np.uint8) for im in imgs]
        rows.append((f"{name}: frames (top) / foreground mask > {fg_thresh_u8 / 255:.2f} (bottom)", imgs, masks))
    width = cell * per_split
    height = len(rows) * (label_h + 2 * cell + 10)
    canvas = Image.new("L", (width, height), 40)
    draw = ImageDraw.Draw(canvas)
    y = 0
    for label, imgs, masks in rows:
        draw.text((4, y + 3), label, fill=230)
        y += label_h
        for i, (im, m) in enumerate(zip(imgs, masks)):
            canvas.paste(Image.fromarray(im).resize((cell, cell), Image.NEAREST), (i * cell, y))
            canvas.paste(Image.fromarray(m).resize((cell, cell), Image.NEAREST), (i * cell, y + cell))
        y += 2 * cell + 10
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path)


def save_histogram(hists: dict[str, np.ndarray], out_path: Path, fg_thresh_u8: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    for name, h in hists.items():
        ax.semilogy(np.arange(256) / 255.0, h / h.sum(), label=name)
    ax.axvline(fg_thresh_u8 / 255.0, color="k", ls="--", lw=1, label="fg threshold")
    ax.set_xlabel("pixel value")
    ax.set_ylabel("share of pixels (log)")
    ax.set_title(f"{out_path.parent.name} processed pixel histogram")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED)
    p.add_argument("--fg-thresh", type=float, default=0.1)
    p.add_argument("--play-top", type=int, default=6, help="First play-area row (score is above).")
    p.add_argument(
        "--play-bottom",
        type=int,
        default=57,
        help="First row below the play area (ground bar and lives start here).",
    )
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "figures" / "check_data")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    fg_u8 = int(round(args.fg_thresh * 255))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hints = action_hints_for(args.processed_dir)

    report: dict = {"processed_dir": str(args.processed_dir), "fg_thresh": args.fg_thresh, "splits": {}}
    hists = {}
    split_frames = {}
    for name in SPLITS:
        d = args.processed_dir / name
        frames = np.load(d / "frames.npy", mmap_mode="r")
        actions = np.load(d / "actions.npy", mmap_mode="r")
        stats = split_stats(frames, actions, fg_u8, hints)
        hists[name] = stats.pop("_hist")
        report["splits"][name] = stats
        split_frames[name] = frames

    rows = row_fg_share(split_frames["train"], fg_u8)
    hud = hud_mask(rows.size, args.play_top, args.play_bottom)
    np.save(args.processed_dir / "hud_mask.npy", hud)
    Image.fromarray((hud * 255).astype(np.uint8)).resize((256, 256), Image.NEAREST).save(
        args.out_dir / "hud_mask.png"
    )
    report["hud_mask"] = {
        "path": str(args.processed_dir / "hud_mask.npy"),
        "play_rows": [args.play_top, args.play_bottom - 1],
        "train_row_fg_share": [round(float(v), 4) for v in rows],
    }
    for name, frames in split_frames.items():
        play = 0.0
        n_frames = 0
        for s in range(0, frames.shape[0], 512):
            block = np.asarray(frames[s : s + 512]) > fg_u8
            play += float((block & ~hud).sum())
            n_frames += block.shape[0] * block.shape[1]
        report["splits"][name]["play_fg_pixel_share"] = play / (n_frames * hud.size)

    save_frame_grid(split_frames, args.out_dir / "frame_grid.png", fg_u8)
    save_histogram(hists, args.out_dir / "pixel_histogram.png", fg_u8)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    for name, s in report["splits"].items():
        pf = s["fg_share_per_frame"]
        print(
            f"{name:5s} windows={s['windows']:6d} T={s['window_length']} hw={s['frame_hw']} "
            f"range=[{s['pixel_min']:.2f},{s['pixel_max']:.2f}] mean={s['pixel_mean']:.3f} "
            f"fg_share={s['fg_pixel_share']:.3%} play_fg_share={s['play_fg_pixel_share']:.3%} (per-frame p05/med/p95 "
            f"{pf['p05']:.2%}/{pf['median']:.2%}/{pf['p95']:.2%}) "
            f"no_fg_frames={s['frames_with_no_fg']:.2%} flash_frames={s['flash_frames_fg_over_30pct']:.2%} identical_next={s['identical_consecutive_frames']:.2%}"
        )
        print("      actions: " + "  ".join(f"{k}={v:.1%}" for k, v in s["action_share"].items()))
    m = report["hud_mask"]
    print(f"play area rows {m['play_rows']}; HUD mask -> {m['path']}")
    print("train fg share per row: " + " ".join(f"{i}:{v:.2f}" for i, v in enumerate(m["train_row_fg_share"])))
    print("Wrote", args.out_dir)


if __name__ == "__main__":
    main()
