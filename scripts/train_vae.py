#!/usr/bin/env python3
"""Train the DemonAttack convolutional VAE on processed windows.

Every run writes runs/vae/<run_name>/ with config.yaml, log.csv, grids/,
best.pt (best val play_recall), last.pt and summary.json.

Examples:
  # Stage 2: can the model memorise one fixed batch?
  .venv/bin/python scripts/train_vae.py --overfit-batch 64 --loss weighted

  # Stage 3: short comparison on a train subset
  .venv/bin/python scripts/train_vae.py --run-name s3_mse --loss mse --epochs 5 --max-train-windows 5000

  # Stage 4: full run with early stopping
  .venv/bin/python scripts/train_vae.py --run-name s4_weighted --loss weighted --epochs 50
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import WindowDataset  # noqa: E402
from src.metrics import FgCounter, error_overlay, load_hud_mask  # noqa: E402
from src.models import ConvVAE, vae_loss  # noqa: E402


class FrameFromWindows(Dataset):
    """One frame per window. Train: a random frame each time. Val: a fixed frame per window."""

    def __init__(self, window_ds: Dataset, fixed: bool = False):
        self.window_ds = window_ds
        self.fixed = fixed

    def __len__(self) -> int:
        return len(self.window_ds)

    def __getitem__(self, idx: int) -> torch.Tensor:
        frames = self.window_ds[idx]["frames"]  # [T,1,H,W]
        t = idx % frames.shape[0] if self.fixed else random.randrange(frames.shape[0])
        return frames[t]


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save_recon_grid(
    real: torch.Tensor,
    recon: torch.Tensor,
    out_path: Path,
    n: int = 8,
    scale: int = 4,
) -> None:
    """Rows: real, recon, foreground overlay (green drawn, red missed, blue drawn but not real)."""
    n = min(n, real.size(0))
    real_f = real[:n, 0].detach().cpu().clamp(0, 1).numpy()
    recon_f = recon[:n, 0].detach().cpu().clamp(0, 1).numpy()
    h = real_f.shape[1]
    cell = h * scale
    gap = 8
    canvas = Image.new("RGB", (cell * n, cell * 3 + gap * 2), (30, 30, 30))
    for i in range(n):
        r = Image.fromarray((real_f[i] * 255).astype(np.uint8), mode="L").convert("RGB")
        c = Image.fromarray((recon_f[i] * 255).astype(np.uint8), mode="L").convert("RGB")
        o = Image.fromarray(error_overlay(recon_f[i], real_f[i]), mode="RGB")
        for row, tile in enumerate((r, c, o)):
            canvas.paste(tile.resize((cell, cell), Image.NEAREST), (i * cell, row * (cell + gap)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


@torch.no_grad()
def recon_mean(model: ConvVAE, x: torch.Tensor) -> torch.Tensor:
    """Deterministic reconstruction from the latent mean (no sampling noise)."""
    return model.decode(model.encode_mu(x))


def beta_at(epoch: int, beta: float, warmup_epochs: int) -> float:
    """Linear warmup over the first warmup_epochs (1-based epochs)."""
    if warmup_epochs <= 0:
        return beta
    return beta * min(1.0, epoch / warmup_epochs)


@torch.no_grad()
def evaluate(model, loader, device, beta, args, hud_mask) -> dict:
    model.eval()
    totals = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
    counter = FgCounter(hud_mask)
    n = 0
    for batch in loader:
        x = batch.to(device, non_blocking=True)
        recon, mu, logvar = model(x)
        _, stats = vae_loss(recon, x, mu, logvar, beta=beta, loss_type=args.loss, fg_weight=args.fg_weight)
        for k in totals:
            totals[k] += stats[k] * x.size(0)
        n += x.size(0)
        counter.update(model.decode(mu), x)
    out = {k: v / max(n, 1) for k, v in totals.items()}
    out.update(counter.result())
    return out


def run_overfit(args, model, opt, train_windows, device, hud_mask) -> None:
    """Stage 2: memorise one fixed batch. If this fails, the model or data is broken."""
    rng = np.random.default_rng(args.seed_used)
    idx = rng.choice(len(train_windows), size=args.overfit_batch, replace=False)
    ts = rng.integers(0, train_windows.frames.shape[1], size=args.overfit_batch)
    x = torch.stack([train_windows[int(i)]["frames"][int(t)] for i, t in zip(idx, ts)]).to(device)

    out = args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"Overfit {x.size(0)} fixed train frames for {args.overfit_steps} steps -> {out}")
    for step in range(1, args.overfit_steps + 1):
        model.train()
        recon, mu, logvar = model(x)
        loss, stats = vae_loss(
            recon, x, mu, logvar, beta=args.beta, loss_type=args.loss, fg_weight=args.fg_weight
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == 1 or step % args.log_every == 0 or step == args.overfit_steps:
            model.eval()
            counter = FgCounter(hud_mask)
            counter.update(recon_mean(model, x), x)
            m = counter.result()
            row = {"step": step, **stats, **m}
            rows.append(row)
            print(
                f"step {step:5d} loss={stats['loss']:.5f} recon={stats['recon']:.5f} kl={stats['kl']:.3f} "
                f"fg_recall={m['fg_recall']:.3f} play_recall={m['play_recall']:.3f} "
                f"play_precision={m['play_precision']:.3f} psnr={m['psnr']:.2f}"
            )
    model.eval()
    save_recon_grid(x, recon_mean(model, x), out / "overfit_final.png")
    with (out / "log.csv").open("w") as f:
        keys = list(rows[0].keys())
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6g}" for k in keys) + "\n")
    final = rows[-1]
    verdict = "PASS" if final["play_recall"] > 0.9 else "FAIL"
    print(f"Stage 2 gate (play_recall > 0.9 on the memorised batch): {verdict} ({final['play_recall']:.3f})")
    print(f"Grid: {out / 'overfit_final.png'}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    p.add_argument("--processed-dir", type=Path, default=None)
    p.add_argument("--run-name", type=str, default=None, help="Folder under runs/vae/ (default: timestamp_loss)")
    p.add_argument("--run-dir", type=Path, default=None, help="Explicit run folder (overrides --run-name)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--beta", type=float, default=None, help="Default: visual.beta from config")
    p.add_argument("--beta-warmup-epochs", type=int, default=5)
    p.add_argument("--loss", choices=("mse", "weighted"), default="weighted")
    p.add_argument("--fg-weight", type=float, default=10.0, help="Weight on bright target pixels (--loss weighted)")
    p.add_argument("--patience", type=int, default=8, help="Stop after this many epochs without val play_recall gain")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--max-train-windows", type=int, default=0, help="If >0, fixed random subset of train windows")
    p.add_argument("--overfit-batch", type=int, default=0, help="If >0, Stage 2: train only on this many fixed frames")
    p.add_argument("--overfit-steps", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=100)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    args.seed_used = seed
    set_seed(seed)
    if args.beta is None:
        args.beta = float(cfg["visual"].get("beta", 0.001))

    device_s = args.device or cfg.get("device", "cuda:0")
    if device_s.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available; falling back to CPU.")
        device_s = "cpu"
    device = torch.device(device_s)

    processed = Path(args.processed_dir or cfg["data"]["processed_dir"])
    if not processed.is_absolute():
        processed = ROOT / processed
    latent_dim = int(cfg["visual"]["latent_dim"])
    batch_size = args.batch_size or int(cfg["visual"]["batch_size"])
    channels = int(cfg["data"].get("channels", 1))

    hud_path = processed / "hud_mask.npy"
    if not hud_path.is_file():
        raise FileNotFoundError(f"{hud_path} missing; run scripts/check_data.py first")
    hud_mask = load_hud_mask(hud_path, device)

    train_windows = WindowDataset(processed / "train")
    val_windows = WindowDataset(processed / "val")

    model = ConvVAE(latent_dim=latent_dim, in_channels=channels).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    if args.overfit_batch > 0:
        args.run_dir = args.run_dir or ROOT / "runs" / "vae" / f"stage2_overfit_{args.loss}"
        run_overfit(args, model, opt, train_windows, device, hud_mask)
        return

    run_name = args.run_name or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.loss}"
    run_dir = args.run_dir or ROOT / "runs" / "vae" / run_name
    if (run_dir / "log.csv").exists():
        raise FileExistsError(f"{run_dir} already has a log.csv; pick a new --run-name")
    (run_dir / "grids").mkdir(parents=True, exist_ok=True)

    train_base: Dataset = train_windows
    if 0 < args.max_train_windows < len(train_windows):
        idx = list(range(len(train_windows)))
        random.Random(seed).shuffle(idx)
        train_base = Subset(train_windows, sorted(idx[: args.max_train_windows]))
    train_ds = FrameFromWindows(train_base)
    val_ds = FrameFromWindows(val_windows, fixed=True)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=g,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=256,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    # Same val frames in every grid, spread across the val split.
    grid_idx = np.linspace(0, len(val_ds) - 1, 8).astype(int)
    grid_x = torch.stack([val_ds[int(i)] for i in grid_idx]).to(device)

    run_config = {
        "run_name": run_dir.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "torch": str(torch.__version__),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "seed": seed,
        "processed_dir": str(processed),
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "latent_dim": latent_dim,
        "in_channels": channels,
        "batch_size": batch_size,
        "epochs_max": args.epochs,
        "lr": args.lr,
        "beta": args.beta,
        "beta_warmup_epochs": args.beta_warmup_epochs,
        "loss": args.loss,
        "fg_weight": args.fg_weight if args.loss == "weighted" else None,
        "patience": args.patience,
        "selection_metric": "val play_recall (per-frame, latent mean)",
        "params": sum(p.numel() for p in model.parameters()),
        "command": " ".join(sys.argv),
        "base_config": cfg,
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(run_config, sort_keys=False))

    fields = [
        "epoch", "beta", "seconds",
        "train_loss", "train_recon", "train_kl",
        "val_loss", "val_recon", "val_kl",
        "val_play_recall", "val_play_precision", "val_fg_recall", "val_fg_precision", "val_fg_mse",
        "val_mse", "val_psnr",
    ]
    log_f = (run_dir / "log.csv").open("w", newline="")
    writer = csv.DictWriter(log_f, fieldnames=fields)
    writer.writeheader()

    print(
        f"Run {run_dir.name} on {device} | loss={args.loss} fg_weight={args.fg_weight} lr={args.lr} "
        f"beta={args.beta} (warmup {args.beta_warmup_epochs} ep) batch={batch_size} "
        f"train={len(train_ds)} val={len(val_ds)} epochs<={args.epochs} patience={args.patience}"
    )

    best = {"epoch": 0, "val_play_recall": -1.0}
    stale = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        beta = beta_at(epoch, args.beta, args.beta_warmup_epochs)
        model.train()
        running = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
        n = 0
        for batch in train_loader:
            x = batch.to(device, non_blocking=True)
            recon, mu, logvar = model(x)
            loss, stats = vae_loss(recon, x, mu, logvar, beta=beta, loss_type=args.loss, fg_weight=args.fg_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            for k in running:
                running[k] += stats[k] * x.size(0)
            n += x.size(0)
        train_stats = {k: v / max(n, 1) for k, v in running.items()}
        val = evaluate(model, val_loader, device, beta, args, hud_mask)

        save_recon_grid(grid_x, recon_mean(model, grid_x), run_dir / "grids" / f"epoch_{epoch:03d}.png")

        row = {
            "epoch": epoch,
            "beta": beta,
            "seconds": round(time.time() - t0, 1),
            **{f"train_{k}": v for k, v in train_stats.items()},
            **{f"val_{k}": val[k] for k in ("loss", "recon", "kl", "play_recall", "play_precision",
                                             "fg_recall", "fg_precision", "fg_mse", "mse", "psnr")},
        }
        writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
        log_f.flush()

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "latent_dim": latent_dim,
            "in_channels": channels,
            "beta": beta,
            "loss": args.loss,
            "fg_weight": args.fg_weight,
            "val": val,
            "seed": seed,
            "run_name": run_dir.name,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        torch.save(ckpt, run_dir / "last.pt")
        improved = val["play_recall"] > best["val_play_recall"]
        if improved:
            best = {"epoch": epoch, **{f"val_{k}": v for k, v in val.items()}}
            torch.save(ckpt, run_dir / "best.pt")
            stale = 0
        else:
            stale += 1
        print(
            f"epoch {epoch:03d} beta={beta:.5f} {row['seconds']:5.1f}s  "
            f"train loss={train_stats['loss']:.5f}  val loss={val['loss']:.5f}  "
            f"val play_recall={val['play_recall']:.3f} play_precision={val['play_precision']:.3f} "
            f"fg_recall={val['fg_recall']:.3f} psnr={val['psnr']:.2f}"
            + ("  *best" if improved else f"  (no gain {stale}/{args.patience})")
        )
        if stale >= args.patience:
            print(f"Early stop: no val play_recall gain for {args.patience} epochs.")
            break
    log_f.close()

    summary = {
        "run_name": run_dir.name,
        "epochs_run": epoch,
        "stopped_early": stale >= args.patience,
        "best": best,
        "best_checkpoint": str(run_dir / "best.pt"),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Done. Best epoch {best['epoch']}: val play_recall={best['val_play_recall']:.3f} "
        f"-> {run_dir / 'best.pt'}"
    )


if __name__ == "__main__":
    main()
