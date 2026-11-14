#!/usr/bin/env python3
"""Inspect raw datasets: frame strips, action histograms, episode stats.

Writes figures and a JSON summary under outputs/figures/inspect/.
"""

from __future__ import annotations

import io
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "figures" / "inspect"
OUT.mkdir(parents=True, exist_ok=True)

ATARI_GAMES = {
    "DemonAttack": ROOT / "data/raw/DemonAttack/jat/atari-demonattack",
    "UpNDown": ROOT / "data/raw/UpNDown/jat/atari-upndown",
    "KungFuMaster": ROOT / "data/raw/KungFuMaster/jat/atari-kungfumaster",
}

# Common Atari discrete action labels (game-dependent; useful as a legend hint).
ATARI_ACTION_HINT = {
    0: "NOOP",
    1: "FIRE",
    2: "UP",
    3: "RIGHT",
    4: "LEFT",
    5: "DOWN",
    6: "UPRIGHT",
    7: "UPLEFT",
    8: "DOWNRIGHT",
    9: "DOWNLEFT",
    10: "UPFIRE",
    11: "DOWNFIRE",
    12: "RIGHTFIRE",
    13: "LEFTFIRE",
}


def decode_frame(item: dict) -> Image.Image:
    return Image.open(io.BytesIO(item["bytes"])).convert("RGB")


def load_atari_episodes(folder: Path, max_episodes: int = 30):
    episodes = []
    files = sorted(folder.glob("train-*.parquet")) + sorted(folder.glob("test-*.parquet"))
    for path in files:
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            table = pf.read_row_group(rg)
            for i in range(table.num_rows):
                imgs = table.column("image_observations")[i].as_py()
                acts = table.column("discrete_actions")[i].as_py()
                rews = table.column("rewards")[i].as_py()
                split = "test" if "test-" in path.name else "train"
                episodes.append(
                    {
                        "split": split,
                        "file": path.name,
                        "length": len(acts),
                        "actions": acts,
                        "rewards": rews,
                        "images": imgs,
                    }
                )
                if len(episodes) >= max_episodes:
                    return episodes
    return episodes


def save_frame_strip(game: str, episode: dict, out_path: Path, n: int = 12) -> None:
    imgs = episode["images"]
    acts = episode["actions"]
    idxs = np.linspace(0, len(imgs) - 1, n, dtype=int)
    frames = [decode_frame(imgs[i]) for i in idxs]
    w, h = frames[0].size
    scale = max(1, 128 // max(w, h))
    tw, th = w * scale, h * scale
    label_h = 28
    canvas = Image.new("RGB", (tw * n, th + label_h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    for col, (idx, frame) in enumerate(zip(idxs, frames)):
        canvas.paste(frame.resize((tw, th), Image.NEAREST), (col * tw, 0))
        a = acts[int(idx)]
        label = f"t={idx} a={a}"
        draw.text((col * tw + 4, th + 6), label, fill=(220, 220, 220))
    canvas.save(out_path)


def save_action_hist(game: str, action_counts: Counter, out_path: Path) -> None:
    ids = sorted(action_counts)
    vals = [action_counts[i] for i in ids]
    labels = [f"{i}\n{ATARI_ACTION_HINT.get(i, '')}" for i in ids]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(range(len(ids)), vals, color="#3b82f6")
    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("count")
    ax.set_title(f"{game} — action histogram (sampled episodes)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def save_length_hist(game: str, lengths: list[int], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(lengths, bins=min(20, max(5, len(lengths))), color="#10b981", edgecolor="white")
    ax.set_xlabel("episode length (frames)")
    ax.set_ylabel("episodes")
    ax.set_title(f"{game} — episode lengths")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def inspect_atari(game: str, folder: Path) -> dict:
    print(f"\n=== {game} ===")
    episodes = load_atari_episodes(folder, max_episodes=40)
    if not episodes:
        return {"game": game, "error": "no episodes"}

    lengths = [e["length"] for e in episodes]
    action_counts: Counter = Counter()
    reward_nonzero = 0
    reward_total = 0
    for e in episodes:
        action_counts.update(e["actions"])
        reward_total += len(e["rewards"])
        reward_nonzero += sum(1 for r in e["rewards"] if r != 0)

    # Frame strips from 3 episodes
    for i, ep in enumerate(episodes[:3]):
        save_frame_strip(game, ep, OUT / f"{game}_strip_ep{i}.png", n=12)

    # Temporal zoom: consecutive frames around mid-episode
    ep0 = episodes[0]
    mid = len(ep0["images"]) // 2
    zoom = {
        "images": ep0["images"][mid : mid + 16],
        "actions": ep0["actions"][mid : mid + 16],
    }
    # reuse strip saver with fake episode dict
    save_frame_strip(game, zoom, OUT / f"{game}_zoom_mid16.png", n=min(16, len(zoom["images"])))

    save_action_hist(game, action_counts, OUT / f"{game}_actions.png")
    save_length_hist(game, lengths, OUT / f"{game}_lengths.png")

    # Schema / sample action sequence
    sample_actions = episodes[0]["actions"][:40]
    frame0 = decode_frame(episodes[0]["images"][0])
    summary = {
        "game": game,
        "format": "jat-parquet",
        "episodes_sampled": len(episodes),
        "frame_size": list(frame0.size),
        "length_mean": float(np.mean(lengths)),
        "length_median": float(np.median(lengths)),
        "length_min": int(np.min(lengths)),
        "length_max": int(np.max(lengths)),
        "n_actions": len(action_counts),
        "action_counts": {str(k): int(v) for k, v in sorted(action_counts.items())},
        "nonzero_reward_rate": reward_nonzero / max(reward_total, 1),
        "sample_actions_head": sample_actions,
        "splits": Counter(e["split"] for e in episodes),
    }
    print(
        f"  episodes={summary['episodes_sampled']} "
        f"frame={summary['frame_size']} "
        f"len~{summary['length_median']:.0f} "
        f"actions={summary['n_actions']}"
    )
    return summary


def inspect_mario() -> dict:
    print("\n=== SuperMarioBros ===")
    root = ROOT / "data/raw/SuperMarioBros/smb_worldmodel/frames"
    files = sorted(root.rglob("*.npz"))
    if not files:
        return {"game": "SuperMarioBros", "error": "no npz"}

    # Sample evenly for strip + action stats
    step = max(1, len(files) // 5000)
    sample_files = files[::step][:5000]
    acts: Counter = Counter()
    frames_for_strip = []
    strip_idxs = np.linspace(0, len(files) - 1, 12, dtype=int)
    for i in strip_idxs:
        d = np.load(files[int(i)])
        frames_for_strip.append((int(i), d["frame"], d["action"]))

    for f in sample_files:
        d = np.load(f)
        acts[tuple(np.asarray(d["action"]).astype(int).tolist())] += 1

    # Strip
    h, w = frames_for_strip[0][1].shape[:2]
    scale = max(1, 96 // max(h, w)) if max(h, w) < 96 else 1
    # Mario is already ~224x256; keep readable but not huge
    tw, th = w // 2, h // 2
    label_h = 36
    canvas = Image.new("RGB", (tw * 12, th + label_h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    for col, (idx, frame, action) in enumerate(frames_for_strip):
        im = Image.fromarray(frame).resize((tw, th), Image.NEAREST)
        canvas.paste(im, (col * tw, 0))
        a = np.asarray(action).astype(int)
        # Up Down Left Right A B Start Select
        bits = "".join("1" if x else "0" for x in a)
        draw.text((col * tw + 4, th + 4), f"#{idx}\n{bits}", fill=(220, 220, 220))
    canvas.save(OUT / "SuperMarioBros_strip.png")

    # Consecutive zoom near start of archive
    zoom_n = 12
    start = len(files) // 3
    canvas2 = Image.new("RGB", (tw * zoom_n, th + label_h), (18, 18, 18))
    draw2 = ImageDraw.Draw(canvas2)
    for col in range(zoom_n):
        d = np.load(files[start + col])
        im = Image.fromarray(d["frame"]).resize((tw, th), Image.NEAREST)
        canvas2.paste(im, (col * tw, 0))
        a = np.asarray(d["action"]).astype(int)
        bits = "".join("1" if x else "0" for x in a)
        draw2.text((col * tw + 4, th + 4), f"+{col}\n{bits}", fill=(220, 220, 220))
    canvas2.save(OUT / "SuperMarioBros_zoom.png")

    # Action pattern bar chart (top 12)
    top = acts.most_common(12)
    labels = ["".join(str(x) for x in k) for k, _ in top]
    vals = [v for _, v in top]
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.bar(range(len(vals)), vals, color="#f59e0b")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("count")
    ax.set_title("SuperMarioBros — top action bit-patterns [UDLRABSS]")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "SuperMarioBros_actions.png", dpi=140)
    plt.close(fig)

    d0 = np.load(files[0])
    summary = {
        "game": "SuperMarioBros",
        "format": "npz-frame+action",
        "n_frames": len(files),
        "frame_size": list(d0["frame"].shape),
        "action_dim": int(np.asarray(d0["action"]).shape[0]),
        "unique_action_patterns_subsample": len(acts),
        "top_actions": [
            {"bits": list(k), "count": int(v)} for k, v in acts.most_common(8)
        ],
        "action_legend": ["Up", "Down", "Left", "Right", "A", "B", "Start", "Select"],
    }
    print(
        f"  frames={summary['n_frames']} "
        f"shape={summary['frame_size']} "
        f"unique_actions~{summary['unique_action_patterns_subsample']}"
    )
    return summary


def main() -> None:
    summaries = []
    for game, folder in ATARI_GAMES.items():
        if folder.exists():
            summaries.append(inspect_atari(game, folder))
        else:
            print(f"missing {folder}")
    mario_dir = ROOT / "data/raw/SuperMarioBros"
    if mario_dir.exists():
        summaries.append(inspect_mario())

    summary_path = OUT / "summary.json"
    # Make splits JSON-serializable
    clean = []
    for s in summaries:
        s = dict(s)
        if "splits" in s:
            s["splits"] = dict(s["splits"])
        clean.append(s)
    summary_path.write_text(json.dumps(clean, indent=2) + "\n")
    print(f"\nWrote figures to {OUT}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
