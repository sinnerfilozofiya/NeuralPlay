#!/usr/bin/env python3
"""Encode every processed frame into its VAE summary (latent mean) once, for dynamics training.

The dynamics model only ever sees these 128-number summaries, so encoding them once
makes dynamics training fast and guarantees every run uses the same frozen eyes.

Output: data/latents/<vae_run_name>/{train,val}.npz with
  z        float32 [N, T, latent_dim]   latent mean of each frame
  actions  int64   [N, T]               action taken after seeing frame t

Example:
  .venv/bin/python scripts/encode_latents.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import load_frozen_vae  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    p.add_argument("--vae", type=Path, default=None, help="Default: visual.checkpoint from config")
    p.add_argument("--splits", nargs="+", default=["train", "val"], help="Test stays untouched until the end")
    p.add_argument("--batch-windows", type=int, default=256)
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    device = torch.device(cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")
    processed = ROOT / cfg["data"]["processed_dir"]
    vae_path = Path(args.vae or cfg["visual"]["checkpoint"])
    if not vae_path.is_absolute():
        vae_path = ROOT / vae_path
    vae = load_frozen_vae(vae_path, device)
    out_dir = ROOT / "data" / "latents" / vae_path.parent.name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"VAE: {vae_path}\nOut: {out_dir}")

    for split in args.splits:
        frames = np.load(processed / split / "frames.npy", mmap_mode="r")  # [N,T,H,W] uint8
        actions = np.load(processed / split / "actions.npy")
        n, t, h, w = frames.shape
        z = np.zeros((n, t, vae.latent_dim), dtype=np.float32)
        for s in range(0, n, args.batch_windows):
            block = torch.from_numpy(np.array(frames[s : s + args.batch_windows])).to(device)
            x = block.float().div_(255.0).view(-1, 1, h, w)
            z[s : s + len(block)] = vae.encode_mu(x).view(len(block), t, -1).cpu().numpy()
        np.savez(out_dir / f"{split}.npz", z=z, actions=actions)
        spread = z.reshape(-1, z.shape[-1]).std(axis=0).mean()
        print(f"{split}: z {z.shape}  mean |z|={np.abs(z).mean():.3f}  per-dim spread={spread:.3f}")

    meta = {
        "vae_checkpoint": str(vae_path),
        "processed_dir": str(processed),
        "splits": args.splits,
        "latent": "encoder mean (no sampling)",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Done.")


if __name__ == "__main__":
    main()
