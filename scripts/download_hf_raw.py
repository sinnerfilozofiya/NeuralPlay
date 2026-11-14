#!/usr/bin/env python3
"""Download frame–action datasets into data/raw/ via Hugging Face (no GCS / billing).

Examples:
  .venv/bin/python scripts/download_hf_raw.py --all
  .venv/bin/python scripts/download_hf_raw.py demonattack
  .venv/bin/python scripts/download_hf_raw.py upndown mario
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# Name -> (repo_id, allow_patterns or None, local folder, notes)
DATASETS = {
    "demonattack": {
        "repo_id": "jat-project/jat-dataset",
        "allow_patterns": ["atari-demonattack/*"],
        "local_dir": RAW / "DemonAttack" / "jat",
        "notes": "JAT Atari Demon Attack parquet (frames + actions). GCS DQN Replay bucket is closed.",
    },
    "upndown": {
        "repo_id": "jat-project/jat-dataset",
        "allow_patterns": ["atari-upndown/*"],
        "local_dir": RAW / "UpNDown" / "jat",
        "notes": "JAT Atari UpNDown parquet (~3.3 GB). Side-scrolling candidate from the plan.",
    },
    "kungfumaster": {
        "repo_id": "jat-project/jat-dataset",
        "allow_patterns": ["atari-kungfumaster/*"],
        "local_dir": RAW / "KungFuMaster" / "jat",
        "notes": "JAT Atari Kung-Fu Master parquet. Extra side-scroller for inspection.",
    },
    "mario": {
        "repo_id": "DylanRiden/smb-worldmodel-data",
        "allow_patterns": None,
        "local_dir": RAW / "SuperMarioBros" / "smb_worldmodel",
        "notes": (
            "Super Mario Bros frames+actions (~307 MB zip): 224x256 RGB, "
            "8-button vectors from TAS playthroughs. Not Atari; for raw comparison only. "
            "Proposal final model still locks to ONE game."
        ),
        "extract_zip": "smb_frames.zip",
    },
}


def write_manifest(name: str, meta: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": name,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo_id": meta["repo_id"],
        "local_dir": str(meta["local_dir"]),
        "notes": meta["notes"],
        "source": "huggingface",
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def download_one(name: str) -> None:
    import zipfile

    meta = DATASETS[name]
    dest: Path = meta["local_dir"]
    dest.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {name} ===")
    print(f"repo: {meta['repo_id']}")
    print(f"dest: {dest}")
    print(meta["notes"])
    kwargs = {
        "repo_id": meta["repo_id"],
        "repo_type": "dataset",
        "local_dir": str(dest),
    }
    if meta.get("allow_patterns") is not None:
        kwargs["allow_patterns"] = meta["allow_patterns"]
    snapshot_download(**kwargs)
    zip_name = meta.get("extract_zip")
    if zip_name:
        zip_path = dest / zip_name
        extract_dir = dest / "frames"
        if zip_path.is_file() and not extract_dir.exists():
            print(f"extracting {zip_path.name} -> {extract_dir}")
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)
    write_manifest(name, meta, dest / "SOURCE.json")
    print(f"done: {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "games",
        nargs="*",
        choices=sorted(DATASETS.keys()),
        help="Which datasets to download",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download demonattack, upndown, and mario",
    )
    args = parser.parse_args()
    names = list(args.games)
    if args.all:
        names = ["demonattack", "upndown", "mario"]
    if not names:
        parser.error("Pass game names or --all")
    for name in names:
        download_one(name)
    print("\nAll requested downloads finished.")


if __name__ == "__main__":
    main()
