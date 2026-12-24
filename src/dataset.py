"""DemonAttack frame–action windows from the JAT parquet dump.

Contract:
- grayscale decode from JAT packed PNG (last channel = current frame)
- resize to 64x64
- contiguous windows of length T (default 16)
- windows never cross episode boundaries
- split by episode (train / val / test)
"""

from __future__ import annotations

import io
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "data" / "raw" / "DemonAttack" / "jat" / "atari-demonattack"
DEFAULT_PROCESSED = ROOT / "data" / "processed" / "DemonAttack"

# Verified from ship motion and new lasers in the recordings (scripts/check_actions.py);
# matches ALE's minimal action set for DemonAttack.
ACTION_HINTS = {
    0: "NOOP",
    1: "FIRE",
    2: "RIGHT",
    3: "LEFT",
    4: "RIGHTFIRE",
    5: "LEFTFIRE",
}

# ALE minimal set for UpNDown, confirmed with ale_py and scripts/check_upndown_actions.py.
# LEFT/RIGHT are not in this game's minimal set: 3 is DOWN, not RIGHT.
UPNDOWN_ACTION_HINTS = {
    0: "NOOP",
    1: "FIRE",
    2: "UP",
    3: "DOWN",
    4: "UPFIRE",
    5: "DOWNFIRE",
}

GAME_ACTION_HINTS = {
    "DemonAttack": ACTION_HINTS,
    "UpNDown": UPNDOWN_ACTION_HINTS,
}


@dataclass(frozen=True)
class EpisodeRef:
    file: str
    row: int
    length: int
    jat_split: str  # "train" or "test" from the parquet filename


def list_episodes(raw_dir: Path | str = DEFAULT_RAW) -> list[EpisodeRef]:
    raw_dir = Path(raw_dir)
    episodes: list[EpisodeRef] = []
    for path in sorted(raw_dir.glob("*.parquet")):
        jat_split = "test" if path.name.startswith("test") else "train"
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            table = pf.read_row_group(rg, columns=["discrete_actions"])
            for i in range(table.num_rows):
                length = len(table.column("discrete_actions")[i].as_py())
                episodes.append(
                    EpisodeRef(
                        file=path.name,
                        row=i,
                        length=length,
                        jat_split=jat_split,
                    )
                )
    return episodes


def episode_id(ref: EpisodeRef) -> str:
    return f"{ref.file}::row{ref.row}"


def make_episode_splits(
    episodes: list[EpisodeRef],
    seed: int = 0,
    val_ratio: float = 0.1,
) -> dict[str, list[str]]:
    """Hold out JAT test episodes; split remaining into train/val by episode."""
    test_ids = [episode_id(e) for e in episodes if e.jat_split == "test"]
    train_pool = [e for e in episodes if e.jat_split == "train"]
    rng = random.Random(seed)
    order = train_pool[:]
    rng.shuffle(order)
    n_val = max(1, int(round(len(order) * val_ratio))) if len(order) > 1 else 0
    val_ids = [episode_id(e) for e in order[:n_val]]
    train_ids = [episode_id(e) for e in order[n_val:]]
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def decode_frame_gray(item: dict) -> np.ndarray:
    """Decode one JAT observation to uint8 HxW grayscale (the current frame)."""
    arr = np.asarray(Image.open(io.BytesIO(item["bytes"])), dtype=np.uint8)
    # JAT packs 4 stacked frames into RGBA, oldest first: channel c at step t equals
    # channel 0 at step t+c. The last channel is the current screen; channel 0 is
    # 3 steps old and makes actions appear to act 3 frames late.
    return arr[:, :, -1]


def resize_gray(frame: np.ndarray, size: int = 64) -> np.ndarray:
    img = Image.fromarray(frame, mode="L")
    img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def load_episode_arrays(
    ref: EpisodeRef,
    raw_dir: Path | str = DEFAULT_RAW,
    frame_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return frames [T,H,W], actions [T], rewards [T]."""
    raw_dir = Path(raw_dir)
    path = raw_dir / ref.file
    pf = pq.ParquetFile(path)
    # Episodes are small in count; read the matching row group by scanning.
    offset = 0
    for rg in range(pf.num_row_groups):
        table = pf.read_row_group(rg)
        n = table.num_rows
        if offset <= ref.row < offset + n:
            local = ref.row - offset
            imgs = table.column("image_observations")[local].as_py()
            acts = np.asarray(table.column("discrete_actions")[local].as_py(), dtype=np.int64)
            rews = np.asarray(table.column("rewards")[local].as_py(), dtype=np.float32)
            frames = np.stack(
                [resize_gray(decode_frame_gray(im), frame_size) for im in imgs],
                axis=0,
            )
            return frames, acts, rews
        offset += n
    raise IndexError(f"Episode row {ref.row} not found in {path}")


def iter_windows(
    frames: np.ndarray,
    actions: np.ndarray,
    window_length: int = 16,
    stride: int = 8,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    t = frames.shape[0]
    if t < window_length:
        return
    for start in range(0, t - window_length + 1, stride):
        end = start + window_length
        yield frames[start:end], actions[start:end]


class WindowDataset(Dataset):
    """Loads a processed DemonAttack shard written by scripts/process_data.py."""

    def __init__(self, split_dir: Path | str):
        self.split_dir = Path(split_dir)
        meta_path = self.split_dir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing {meta_path}")
        self.meta = json.loads(meta_path.read_text())
        self.frames = np.load(self.split_dir / "frames.npy", mmap_mode="r")
        self.actions = np.load(self.split_dir / "actions.npy", mmap_mode="r")
        assert len(self.frames) == len(self.actions)

    def __len__(self) -> int:
        return int(self.frames.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        # frames: uint8 [T,H,W] -> float [T,1,H,W] in [0,1]
        x = torch.from_numpy(np.array(self.frames[idx], copy=True)).float().div_(255.0).unsqueeze(1)
        a = torch.from_numpy(np.array(self.actions[idx], copy=True)).long()
        return {"frames": x, "actions": a}


def save_split_arrays(
    out_dir: Path,
    frames: list[np.ndarray],
    actions: list[np.ndarray],
    meta: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    f = np.stack(frames, axis=0)  # [N,T,H,W]
    a = np.stack(actions, axis=0)  # [N,T]
    np.save(out_dir / "frames.npy", f)
    np.save(out_dir / "actions.npy", a)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
