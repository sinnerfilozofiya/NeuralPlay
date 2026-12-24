#!/usr/bin/env python3
"""Train the diffusion world model: draw the next frame from noise, given 4 frames and 4 buttons.

Works on the processed 64x64 frames directly (no VAE). The overlapping 16-frame windows are
stitched back into continuous games, so a sample can start anywhere inside a game:
  context = frames t-3..t, buttons t-3..t  ->  target = frame t+1   (buttons[t] moves t -> t+1)

Each run writes runs/diffusion/<run_name>/ with config.yaml, log.csv, grids/, best.pt, last.pt,
summary.json.

What is measured at every check (val split, never trained on):
  - val denoising loss on a fixed set of samples and noise (the selection metric)
  - dreams along the recorded buttons: only the first 4 frames are real, then the model feeds
    itself; play_recall / play_precision / ship error at 1, 8 and 32 steps
  - "health" of the dream: peak enemy brightness and lit enemy pixels, vs the real frames

Examples:
  .venv/bin/python scripts/train_diffusion.py --overfit-batch 16            # memorisation gate
  .venv/bin/python scripts/train_diffusion.py --run-name diff1              # real training
  .venv/bin/python scripts/train_diffusion.py --run-name diff2 --context-noise 0.1 \\
      --init runs/diffusion/diff1/best.pt --epochs 40                       # fix sparse enemies
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.autoplay import health  # noqa: E402
from scripts.train_dynamics import git_commit, set_seed, ship_err, to_timeline  # noqa: E402
from src.diffusion import (  # noqa: E402
    DiffusionConfig,
    DiffusionImagination,
    DiffusionWorldModel,
    load_diffusion,
    save_diffusion,
)
from src.metrics import FgCounter, error_overlay, load_hud_mask  # noqa: E402

HORIZONS = (1, 8, 32)


def stitch_frame_windows(frames: np.ndarray, stride: int) -> list[np.ndarray]:
    """Windows overlap by (T - stride) identical frames inside one game. Return window ids per game."""
    T = frames.shape[1]
    same = np.array([np.array_equal(frames[i, stride:], frames[i + 1, : T - stride]) for i in range(len(frames) - 1)])
    return np.split(np.arange(len(frames)), np.where(~same)[0] + 1)


def load_split(processed: Path, split: str, stride: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Continuous frames [N,H,W] uint8, actions [N] int64 and the length of each game."""
    frames = np.load(processed / split / "frames.npy", mmap_mode="r")
    actions = np.load(processed / split / "actions.npy")
    games = stitch_frame_windows(frames, stride)
    f_tl = to_timeline(np.asarray(frames), games, stride)
    a_tl = to_timeline(actions, games, stride)
    return np.concatenate(f_tl), np.concatenate(a_tl).astype(np.int64), [len(g) for g in f_tl]


def last_context_positions(lengths: list[int], n_ctx: int, ahead: int) -> np.ndarray:
    """Positions t (last real context frame) with t-n_ctx+1 >= game start and t+ahead inside the game."""
    out, offset = [], 0
    for n in lengths:
        out.append(offset + np.arange(n_ctx - 1, n - ahead))
        offset += n
    return np.concatenate(out)


class Frames:
    """The whole timeline on the GPU as uint8; batches are gathered by position."""

    def __init__(self, frames: np.ndarray, actions: np.ndarray, n_ctx: int, device: torch.device):
        self.f = torch.from_numpy(frames).to(device)
        self.a = torch.from_numpy(actions).to(device)
        self.back = torch.arange(-n_ctx + 1, 1, device=device)

    @staticmethod
    def to_unit(x: torch.Tensor) -> torch.Tensor:
        return x.float().div(127.5).sub(1)

    def batch(self, t: torch.Tensor):
        """t [B] -> context [B,n_ctx,1,H,W], actions [B,n_ctx], target [B,1,H,W], all in [-1, 1]."""
        pos = t[:, None] + self.back
        return self.to_unit(self.f[pos]).unsqueeze(2), self.a[pos], self.to_unit(self.f[t + 1]).unsqueeze(1)


class Evaluator:
    """Fixed val checks: denoising loss on fixed noise, and dreams along the recorded buttons."""

    def __init__(self, data: Frames, lengths: list[int], hud, n_ctx: int, seed: int,
                 n_loss: int = 2048, n_dream: int = 256, game: str = "DemonAttack"):
        self.data, self.hud, self.n_ctx, self.seed = data, hud, n_ctx, seed
        self.game = game
        dev = data.f.device
        t1 = last_context_positions(lengths, n_ctx, 1)
        self.t_loss = torch.from_numpy(t1[np.linspace(0, len(t1) - 1, n_loss).astype(np.int64)]).to(dev)
        tH = last_context_positions(lengths, n_ctx, max(HORIZONS))
        self.t_dream = torch.from_numpy(tH[np.linspace(0, len(tH) - 1, n_dream).astype(np.int64)]).to(dev)
        H = max(HORIZONS)
        self.fut = self.t_dream[:, None] + torch.arange(1, H + 1, device=dev)
        real = data.f[self.fut].cpu().numpy()  # [n, H, 64, 64]
        self.real = real
        self.real_health = {k: float(np.nanmean(v)) for k, v in health(real.reshape(-1, 64, 64)).items() if k != "ship_x"}

    @torch.no_grad()
    def val_loss(self, model: DiffusionWorldModel) -> float:
        tot = 0.0
        with torch.random.fork_rng(devices=[self.data.f.device] if self.data.f.is_cuda else []):
            torch.manual_seed(self.seed)
            for s in range(0, len(self.t_loss), 256):
                ctx, act, tgt = self.data.batch(self.t_loss[s : s + 256])
                tot += model.loss(tgt, ctx, act).item() * len(tgt)
        return tot / len(self.t_loss)

    @torch.no_grad()
    def dream(self, model: DiffusionWorldModel, t: torch.Tensor, steps: int) -> np.ndarray:
        """Only frames t-3..t are real; returns imagined frames t+1..t+steps as uint8 [B, steps, H, W]."""
        imag = DiffusionImagination(model)
        pos = t[:, None] + self.data.back
        imag.reset(self.data.f[pos], self.data.a[pos])
        out = [imag.step(self.data.a[t + k]) for k in range(steps)]
        return torch.stack(out, dim=1).cpu().numpy()

    def run(self, model: DiffusionWorldModel) -> dict:
        out = {"loss": self.val_loss(model)}
        with torch.random.fork_rng(devices=[self.data.f.device] if self.data.f.is_cuda else []):
            torch.manual_seed(self.seed)
            pred = self.dream(model, self.t_dream, max(HORIZONS))
        for h in HORIZONS:
            p = torch.from_numpy(pred[:, h - 1]).float().div(255).unsqueeze(1)
            r = torch.from_numpy(self.real[:, h - 1]).float().div(255).unsqueeze(1)
            c = FgCounter(self.hud.cpu())
            c.update(p, r)
            res = c.result()
            out[f"play_recall_h{h}"] = res["play_recall"]
            out[f"play_precision_h{h}"] = res["play_precision"]
            if self.game == "DemonAttack":
                out[f"ship_err_h{h}"], out[f"ship_found_h{h}"] = ship_err(pred[:, h - 1], self.real[:, h - 1])
            else:
                out[f"ship_err_h{h}"], out[f"ship_found_h{h}"] = float("nan"), float("nan")
        hp = health(pred.reshape(-1, 64, 64))
        out["peak"] = float(np.nanmean(hp["peak"]))
        out["enemy_px"] = float(np.nanmean(hp["enemy_px"]))
        out["_pred"] = pred
        return out


def save_dream_grid(pred: np.ndarray, real: np.ndarray, rows_idx: list[int], path: Path, scale: int = 3) -> None:
    """For each example: real future | imagined future | overlay, at 8 steps between 1 and 32."""
    cols = np.array([1, 2, 4, 8, 12, 16, 24, 32]) - 1
    cell = 64 * scale
    rows = []
    for b in rows_idx:
        r = real[b, cols].astype(np.float32) / 255
        p = pred[b, cols].astype(np.float32) / 255
        rows += [[np.stack([x] * 3, -1) for x in r], [np.stack([x] * 3, -1) for x in p],
                 [error_overlay(x, y).astype(np.float32) / 255 for x, y in zip(p, r)]]
    canvas = Image.new("RGB", (cell * len(cols), len(rows) * (cell + 4)), (30, 30, 30))
    for i, row in enumerate(rows):
        for j, tile in enumerate(row):
            im = Image.fromarray((tile * 255).astype(np.uint8)).resize((cell, cell), Image.NEAREST)
            canvas.paste(im, (j * cell, i * (cell + 4)))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def lr_at(step: int, warmup: int) -> float:
    return min(1.0, step / max(1, warmup))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--epochs", type=int, default=40, help="An 'epoch' here is --steps-per-epoch updates, then a check")
    p.add_argument("--steps-per-epoch", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--channels", type=int, nargs="+", default=[64, 64, 64, 64])
    p.add_argument("--patience", type=int, default=8, help="Early stop on val denoising loss")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--overfit-batch", type=int, default=0, help="Memorise this many fixed train samples")
    p.add_argument("--overfit-steps", type=int, default=2000)
    p.add_argument("--context-noise", type=float, default=0.0,
                   help="Std of Gaussian added to the 4 remembered screens during training "
                        "(GameNGen). 0.1 is a small smudge; 0 = off (diff1). Only used while training; "
                        "play and val dreams stay clean.")
    p.add_argument("--init", type=Path, default=None,
                   help="Start from an existing diffusion checkpoint (e.g. runs/diffusion/diff1/best.pt)")
    return p.parse_args()


def overfit(model, opt, train: Frames, t_train: np.ndarray, args, seed: int, warmup: int) -> None:
    g = torch.Generator().manual_seed(seed)
    t = torch.from_numpy(t_train[torch.randperm(len(t_train), generator=g)[: args.overfit_batch].numpy()]).to(train.f.device)
    ctx, act, tgt = train.batch(t)
    copy_err = float(((ctx[:, -1] - tgt) ** 2).mean())
    print(f"Overfit {len(t)} fixed train samples for {args.overfit_steps} steps (copy-last pixel err {copy_err:.5f})")
    for step in range(1, args.overfit_steps + 1):
        for gr in opt.param_groups:
            gr["lr"] = args.lr * lr_at(step, warmup)
        model.train()
        loss = model.loss(tgt, ctx, act)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        if step == 1 or step % 250 == 0:
            print(f"step {step:5d} train loss={loss.item():.5f}")
    model.eval()
    torch.manual_seed(seed)
    gen = model.sample(ctx, act)
    err = float(((gen - tgt) ** 2).mean())
    ratio = err / copy_err
    verdict = "PASS" if ratio < 0.1 else "FAIL"
    print(f"Drawn-from-noise pixel err on the memorised samples: {err:.5f}")
    print(f"Memorisation gate (err < 10% of copy-last): {verdict} ({ratio:.1%})")


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    set_seed(seed)
    device = torch.device(cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    processed = ROOT / cfg["data"]["processed_dir"]
    stride = int(cfg["data"]["stride"])
    game = str(cfg["data"].get("game") or "DemonAttack")
    mcfg = DiffusionConfig(
        n_actions=int(cfg["dynamics"]["n_actions"]),
        channels=list(args.channels),
        context_noise=args.context_noise,
    )
    n_ctx = mcfg.n_context

    t0 = time.time()
    f_tr, a_tr, len_tr = load_split(processed, "train", stride)
    f_va, a_va, len_va = load_split(processed, "val", stride)
    train, val = Frames(f_tr, a_tr, n_ctx, device), Frames(f_va, a_va, n_ctx, device)
    t_train = last_context_positions(len_tr, n_ctx, 1)
    print(f"Stitched {len(len_tr)} train games ({len(f_tr)} frames, {len(t_train)} samples) and "
          f"{len(len_va)} val games ({len(f_va)} frames) in {time.time() - t0:.0f}s")

    model = DiffusionWorldModel(mcfg).to(device)
    if args.init is not None:
        init_path = args.init if args.init.is_absolute() else ROOT / args.init
        src = load_diffusion(init_path, device)
        missing, unexpected = model.load_state_dict(src.state_dict(), strict=False)
        if unexpected:
            raise RuntimeError(f"--init has unexpected keys: {unexpected}")
        print(f"Loaded weights from {init_path}"
              + (f" (ignored config-only keys: {missing})" if missing else ""))
        del src
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_params = sum(p.numel() for p in model.parameters())

    if args.overfit_batch > 0:
        overfit(model, opt, train, t_train, args, seed, args.warmup)
        return

    hud = load_hud_mask(processed / "hud_mask.npy", device)
    ev = Evaluator(val, len_va, hud, n_ctx, seed, game=game)
    if game == "DemonAttack":
        print("Real val frames: peak {peak:.1f}, enemy px {enemy_px:.1f}".format(**ev.real_health))
    else:
        print(f"{game}: ship / enemy health numbers are DemonAttack-only; watch val loss and the dream grids.")

    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = ROOT / "runs" / "diffusion" / run_name
    if (run_dir / "log.csv").exists():
        raise FileExistsError(f"{run_dir} already has a log.csv; pick a new --run-name")
    (run_dir / "grids").mkdir(parents=True, exist_ok=True)
    config = {
        "run_name": run_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "torch": str(torch.__version__),
        "device": str(device),
        "seed": seed,
        "processed_dir": str(processed),
        "game": game,
        "train_samples": int(len(t_train)),
        "model": asdict(mcfg),
        "params": n_params,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup": args.warmup,
        "grad_clip": args.grad_clip,
        "batch_size": args.batch_size,
        "context_noise": args.context_noise,
        "init": str(args.init) if args.init else None,
        "steps_per_epoch": args.steps_per_epoch,
        "epochs_max": args.epochs,
        "patience": args.patience,
        "selection_metric": "val denoising loss (fixed samples and noise)",
        "real_val_health": ev.real_health,
        "command": " ".join(sys.argv),
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    fields = ["epoch", "step", "seconds", "train_loss", "val_loss", "peak", "enemy_px"] + [
        f"val_{k}_h{h}" for h in HORIZONS for k in ("play_recall", "play_precision", "ship_err", "ship_found")]
    log_f = (run_dir / "log.csv").open("w", newline="")
    writer = csv.DictWriter(log_f, fieldnames=fields)
    writer.writeheader()
    print(f"Run {run_name} | params={n_params:,} channels={args.channels} lr={args.lr} batch={args.batch_size} "
          f"context_noise={args.context_noise} "
          f"{args.steps_per_epoch} steps/epoch, up to {args.epochs} epochs")

    t_train_gpu = torch.from_numpy(t_train).to(device)
    best = {"epoch": 0, "loss": math.inf}
    stale, step = 0, 0
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        run_loss = 0.0
        for _ in range(args.steps_per_epoch):
            step += 1
            for gr in opt.param_groups:
                gr["lr"] = args.lr * lr_at(step, args.warmup)
            idx = torch.randint(0, len(t_train_gpu), (args.batch_size,), device=device)
            ctx, act, tgt = train.batch(t_train_gpu[idx])
            loss = model.loss(tgt, ctx, act)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            run_loss += loss.item() / args.steps_per_epoch
        model.eval()
        val = ev.run(model)
        pred = val.pop("_pred")
        save_dream_grid(pred, ev.real, [len(pred) // 8, len(pred) * 5 // 8], run_dir / "grids" / f"epoch_{epoch:03d}.png")

        row = {"epoch": epoch, "step": step, "seconds": round(time.time() - t_ep, 1), "train_loss": run_loss,
               "val_loss": val["loss"], "peak": val["peak"], "enemy_px": val["enemy_px"]}
        row.update({f"val_{k}": v for k, v in val.items() if f"val_{k}" in fields})
        writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
        log_f.flush()

        ckpt_extra = {"epoch": epoch, "step": step, "val": val, "seed": seed, "run_name": run_name}
        save_diffusion(run_dir / "last.pt", model, **ckpt_extra)
        improved = val["loss"] < best["loss"]
        if improved:
            best = {"epoch": epoch, **val}
            save_diffusion(run_dir / "best.pt", model, **ckpt_extra)
            stale = 0
        else:
            stale += 1
        print(
            f"epoch {epoch:03d} {row['seconds']:5.0f}s  train={run_loss:.4f}  val={val['loss']:.4f}  "
            "recall/precision " + " ".join(f"h{h}={val[f'play_recall_h{h}']:.2f}/{val[f'play_precision_h{h}']:.2f}" for h in HORIZONS)
            + (
                "  ship err " + " ".join(f"h{h}={val[f'ship_err_h{h}']:.1f}px" for h in HORIZONS)
                + f"  peak {val['peak']:.0f} (real {ev.real_health['peak']:.0f})"
                if game == "DemonAttack"
                else ""
            )
            + ("  *best" if improved else f"  (no gain {stale}/{args.patience})")
        )
        if stale >= args.patience:
            print(f"Early stop: no val improvement for {args.patience} epochs.")
            break
    log_f.close()
    summary = {"run_name": run_name, "epochs_run": epoch, "steps": step, "best": best, "real_val_health": ev.real_health}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Done. Best epoch {best['epoch']} (val loss {best['loss']:.4f}). Checkpoint: {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
