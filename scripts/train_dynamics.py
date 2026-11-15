#!/usr/bin/env python3
"""Train the "imagination": a GRU that predicts the next VAE summary from (summary, action).

Works on summaries cached by scripts/encode_latents.py. Each run writes
runs/dynamics/<run_name>/ with config.yaml, log.csv, grids/, best.pt, last.pt, summary.json.

What is measured (val split, never trained on):
  - latent error at 1..8 steps of open-loop imagination (only the start frame is real)
  - the same error for the "copy the last frame" baseline, which the model must beat
  - ship position error in the decoded frames, at 1 and 8 steps
  - play_recall of the decoded frames against the real frames, at 1 and 8 steps

Examples:
  .venv/bin/python scripts/train_dynamics.py --baseline-only                 # Stage D1
  .venv/bin/python scripts/train_dynamics.py --overfit-batch 32              # Stage D2
  .venv/bin/python scripts/train_dynamics.py --run-name d3_actions           # Stage D3
  .venv/bin/python scripts/train_dynamics.py --run-name d3_no_actions --no-actions
  .venv/bin/python scripts/train_dynamics.py --run-name d5_long32 --seq-len 33 --rollout-steps 32
  .venv/bin/python scripts/train_dynamics.py --run-name d6_mdn --model mdn --seq-len 33 --rollout-steps 32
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
import torch.nn.functional as F
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import FgCounter, error_overlay, load_hud_mask, ship_x  # noqa: E402
from src.models import DynamicsGRU, MDNDynamicsGRU, load_frozen_vae, mdn_nll  # noqa: E402



def report_horizons(steps: int) -> tuple[int, ...]:
    """Horizons with decoded-frame metrics: 1 step, 8 steps (comparable across runs), and the last step."""
    return tuple(sorted({h for h in (1, 8, steps) if h <= steps}))


def stitch_games(z: np.ndarray, stride: int) -> list[np.ndarray]:
    """Windows overlap by (T - stride) frames inside one game. Return window ids grouped per game."""
    T = z.shape[1]
    same = np.abs(z[:-1, stride:] - z[1:, : T - stride]).max(axis=(1, 2)) < 1e-4
    cuts = np.where(~same)[0] + 1
    return np.split(np.arange(len(z)), cuts)


def to_timeline(x: np.ndarray, game_windows: list[np.ndarray], stride: int) -> list[np.ndarray]:
    """Join overlapping windows of one game back into its continuous frame sequence."""
    return [np.concatenate([x[w[:-1], :stride].reshape(-1, *x.shape[2:]), x[w[-1]]]) for w in game_windows]


def clip_starts(lengths: list[int], seq_len: int, stride: int) -> np.ndarray:
    """Start positions (in the concatenated timeline) of clips that stay inside one game."""
    out, offset = [], 0
    for n in lengths:
        out.append(offset + np.arange(0, n - seq_len + 1, stride))
        offset += n
    return np.concatenate(out)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except OSError:
        return "unknown"


def batch_loss(dyn, z, a, rollout_steps: int, rollout_weight: float) -> tuple[torch.Tensor, dict]:
    """Teacher forcing (real summary in, every step) + open-loop rollout (own predictions fed back).

    The MDN is scored by the likelihood of the real next summaries under its mixtures, both with
    real inputs and while feeding back its own samples."""
    if isinstance(dyn, MDNDynamicsGRU):
        nll_tf = mdn_nll(*dyn.mixture_teacher_forcing(z, a), z[:, 1:])
        nll_ro = dyn.free_running_nll(z, a, rollout_steps)
        loss = nll_tf + rollout_weight * nll_ro
        return loss, {"loss": loss.item(), "tf": nll_tf.item(), "rollout": nll_ro.item()}
    pred_tf = dyn.forward_teacher_forcing(z, a)
    loss_tf = F.mse_loss(pred_tf, z[:, 1:])
    pred_ro = dyn.forward_rollout(z[:, 0], a, steps=rollout_steps)
    loss_ro = F.mse_loss(pred_ro, z[:, 1 : rollout_steps + 1])
    loss = loss_tf + rollout_weight * loss_ro
    return loss, {"loss": loss.item(), "tf": loss_tf.item(), "rollout": loss_ro.item()}


def u8(x: torch.Tensor) -> np.ndarray:
    return (x.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def ship_err(pred_u8: np.ndarray, real_u8: np.ndarray) -> tuple[float, float]:
    """Mean |x_pred - x_real| over frames where both ships are found, and the share found in pred."""
    xp = ship_x(pred_u8, max_cols=12)
    xr = ship_x(real_u8)
    ok = np.isfinite(xp) & np.isfinite(xr)
    found = float(np.isfinite(xp)[np.isfinite(xr)].mean()) if np.isfinite(xr).any() else float("nan")
    return (float(np.abs(xp - xr)[ok].mean()) if ok.any() else float("nan")), found


class Evaluator:
    """Fixed val evaluation: all windows for latent error, a fixed subset for decoded-frame metrics."""

    def __init__(self, z_val, a_val, frames_val, vae, hud_mask, steps: int, n_decode: int = 512):
        self.z, self.a, self.vae, self.hud, self.steps = z_val, a_val, vae, hud_mask, steps
        self.horizons = report_horizons(steps)
        self.idx = torch.from_numpy(np.linspace(0, len(z_val) - 1, n_decode).astype(np.int64))
        sub = frames_val[self.idx.numpy()]  # [n, T, H, W] uint8
        self.real = {h: sub[:, h] for h in self.horizons}

    @torch.no_grad()
    def latent_errors(self, pred_fn) -> np.ndarray:
        errs = torch.zeros(self.steps, device=self.z.device)
        for s in range(0, len(self.z), 512):
            z, a = self.z[s : s + 512], self.a[s : s + 512]
            pred = pred_fn(z, a)
            errs += ((pred - z[:, 1 : self.steps + 1]) ** 2).mean(dim=2).sum(dim=0)
        return (errs / len(self.z)).cpu().numpy()

    @torch.no_grad()
    def decoded(self, pred_fn) -> dict:
        z, a = self.z[self.idx.to(self.z.device)], self.a[self.idx.to(self.z.device)]
        pred = pred_fn(z, a)
        out = {}
        for h in self.horizons:
            img = self.vae.decode(pred[:, h - 1])
            real = torch.from_numpy(self.real[h]).to(img.device).float().div(255).unsqueeze(1)
            c = FgCounter(self.hud)
            c.update(img, real)
            out[f"play_recall_h{h}"] = c.result()["play_recall"]
            err, found = ship_err(u8(img[:, 0]), self.real[h])
            out[f"ship_err_h{h}"] = err
            out[f"ship_found_h{h}"] = found
        return out

    def run(self, pred_fn) -> dict:
        lat = self.latent_errors(pred_fn)
        out = {f"lat_h{h}": float(lat[h - 1]) for h in range(1, self.steps + 1)}
        out.update(self.decoded(pred_fn))
        return out


def copy_last(z: torch.Tensor, a: torch.Tensor, steps: int) -> torch.Tensor:
    return z[:, :1].expand(-1, steps, -1)


def save_rollout_grid(vae, dyn, z, a, frames_u8, path: Path, steps: int, scale: int = 3) -> None:
    """For each example: real future | imagined future | overlay. Only frame 0 is real input.

    At most 8 columns: every step for 8-step runs, evenly spaced steps for longer ones."""
    with torch.no_grad():
        pred = dyn.forward_rollout(z[:, 0], a, steps=steps)
        imgs = vae.decode(pred.reshape(-1, pred.size(-1))).view(z.size(0), steps, 64, 64).clamp(0, 1).cpu().numpy()
    cols = np.unique(np.linspace(1, steps, min(steps, 8)).round().astype(int))
    cell = 64 * scale
    rows = []
    for b in range(z.size(0)):
        real = frames_u8[b, cols].astype(np.float32) / 255
        pred_b = imgs[b, cols - 1]
        rows += [
            [np.stack([r] * 3, -1) for r in real],
            [np.stack([p] * 3, -1) for p in pred_b],
            [error_overlay(p, r).astype(np.float32) / 255 for p, r in zip(pred_b, real)],
        ]
    canvas = Image.new("RGB", (cell * len(cols), len(rows) * (cell + 4)), (30, 30, 30))
    for r, row in enumerate(rows):
        for c, tile in enumerate(row):
            im = Image.fromarray((tile * 255).astype(np.uint8)).resize((cell, cell), Image.NEAREST)
            canvas.paste(im, (c * cell, r * (cell + 4)))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    p.add_argument("--latents", type=Path, default=None, help="Default: data/latents/<vae run>/")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--hidden-dim", type=int, default=None, help="Default: dynamics.hidden_dim from config")
    p.add_argument("--rollout-steps", type=int, default=None, help="Default: dynamics.rollout_steps from config")
    p.add_argument("--seq-len", type=int, default=16,
                   help="Clip length. 16 = the stored windows; longer clips are cut from the stitched games")
    p.add_argument("--rollout-weight", type=float, default=1.0)
    p.add_argument("--model", choices=("gru", "mdn"), default="gru",
                   help="gru: predicts one average future. mdn: World Models mixture, samples one future")
    p.add_argument("--n-mix", type=int, default=5, help="MDN: mixture components per latent dim")
    p.add_argument("--temperature", type=float, default=1.0, help="MDN: sampling randomness for val rollouts")
    p.add_argument("--no-actions", action="store_true", help="Ablation: hide the actions (always feed id 0)")
    p.add_argument("--patience", type=int, default=8, help="Early stop on val latent error at the last rollout step")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--baseline-only", action="store_true", help="Stage D1: report the copy-last baseline and exit")
    p.add_argument("--overfit-batch", type=int, default=0, help="Stage D2: memorise this many fixed windows")
    p.add_argument("--overfit-steps", type=int, default=2000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    set_seed(seed)
    device = torch.device(cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")
    hidden = args.hidden_dim or int(cfg["dynamics"]["hidden_dim"])
    steps = args.rollout_steps or int(cfg["dynamics"]["rollout_steps"])
    n_actions = int(cfg["dynamics"]["n_actions"])

    vae_path = Path(cfg["visual"]["checkpoint"])
    vae_path = vae_path if vae_path.is_absolute() else ROOT / vae_path
    lat_dir = args.latents or ROOT / "data" / "latents" / vae_path.parent.name
    meta = json.loads((lat_dir / "meta.json").read_text())
    if Path(meta["vae_checkpoint"]).resolve() != vae_path.resolve():
        raise RuntimeError(f"{lat_dir} was encoded with {meta['vae_checkpoint']}, config uses {vae_path}")
    processed = ROOT / cfg["data"]["processed_dir"]

    tr, va = np.load(lat_dir / "train.npz"), np.load(lat_dir / "val.npz")
    window_len, stride, seq_len = tr["z"].shape[1], int(cfg["data"]["stride"]), args.seq_len
    if steps >= seq_len:
        raise ValueError(f"--rollout-steps {steps} needs --seq-len of at least {steps + 1}")
    frames_va_win = np.load(processed / "val" / "frames.npy", mmap_mode="r")
    if seq_len == window_len:
        z_tl = torch.from_numpy(tr["z"]).to(device)
        a_tl = torch.from_numpy(tr["actions"]).to(device)
        n_train = len(z_tl)

        def get_train(idx):
            return z_tl[idx], a_tl[idx]

        z_va_np, a_va_np, frames_va = va["z"], va["actions"], frames_va_win
    else:
        games = stitch_games(tr["z"], stride)
        tl_z = to_timeline(tr["z"], games, stride)
        starts = torch.from_numpy(clip_starts([len(g) for g in tl_z], seq_len, 1)).to(device)
        z_tl = torch.from_numpy(np.concatenate(tl_z)).to(device)
        a_tl = torch.from_numpy(np.concatenate(to_timeline(tr["actions"], games, stride))).to(device)
        offsets = torch.arange(seq_len, device=device)
        n_train = len(starts)

        def get_train(idx):
            pos = starts[idx][:, None] + offsets
            return z_tl[pos], a_tl[pos]

        vgames = stitch_games(va["z"], stride)
        vz = to_timeline(va["z"], vgames, stride)
        pos = clip_starts([len(g) for g in vz], seq_len, seq_len // 2)[:, None] + np.arange(seq_len)
        z_va_np = np.concatenate(vz)[pos]
        a_va_np = np.concatenate(to_timeline(va["actions"], vgames, stride))[pos]
        frames_va = np.concatenate(to_timeline(np.asarray(frames_va_win), vgames, stride))[pos]
        print(f"Stitched {len(games)} train games ({len(z_tl)} frames) and {len(vgames)} val games; "
              f"{seq_len}-frame clips: {n_train} train starts, {len(z_va_np)} val clips")
    z_va = torch.from_numpy(z_va_np).to(device)
    a_va = torch.from_numpy(a_va_np).to(device)
    if args.no_actions:
        a_tl, a_va = torch.zeros_like(a_tl), torch.zeros_like(a_va)
    n_batches = len(tr["z"]) // args.batch_size
    vae = load_frozen_vae(vae_path, device)
    hud = load_hud_mask(processed / "hud_mask.npy", device)
    ev = Evaluator(z_va, a_va, frames_va, vae, hud, steps)
    hs = ev.horizons

    base = ev.run(lambda z, a: copy_last(z, a, steps))
    print(
        "Copy-last baseline (val): latent err " + " ".join(f"h{h}={base[f'lat_h{h}']:.4f}" for h in hs)
        + " | ship err " + " ".join(f"h{h}={base[f'ship_err_h{h}']:.2f}px" for h in hs)
        + " | play_recall " + " ".join(f"h{h}={base[f'play_recall_h{h}']:.3f}" for h in hs)
    )
    if args.baseline_only:
        name = "baseline_copy_last.json" if steps == 8 and seq_len == window_len else f"baseline_copy_last_h{steps}.json"
        out = ROOT / "runs" / "dynamics" / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(base, indent=2) + "\n")
        print(f"Wrote {out}")
        return

    is_mdn = args.model == "mdn"
    if is_mdn:
        dyn = MDNDynamicsGRU(latent_dim=z_va.size(-1), n_actions=n_actions, hidden_dim=hidden, n_mix=args.n_mix)
        dyn.temperature = args.temperature
    else:
        dyn = DynamicsGRU(latent_dim=z_va.size(-1), n_actions=n_actions, hidden_dim=hidden)
    dyn = dyn.to(device)
    opt = torch.optim.Adam(dyn.parameters(), lr=args.lr)

    if args.overfit_batch > 0:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(n_train, generator=g)[: args.overfit_batch].to(device)
        z, a = get_train(idx)
        copy_err = float(((copy_last(z, a, steps) - z[:, 1 : steps + 1]) ** 2).mean())
        print(f"Overfit {len(idx)} fixed {seq_len}-frame train clips for {args.overfit_steps} steps (copy-last err {copy_err:.4f})")
        for step in range(1, args.overfit_steps + 1):
            dyn.train()
            loss, st = batch_loss(dyn, z, a, steps, args.rollout_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step == 1 or step % 250 == 0:
                print(f"step {step:5d} train loss={st['loss']:.5f}")
        dyn.eval()
        if is_mdn:
            dyn.temperature = 0.0
        with torch.no_grad():
            ro = float(((dyn.forward_rollout(z[:, 0], a, steps=steps) - z[:, 1 : steps + 1]) ** 2).mean())
        print(f"{steps}-step imagination err on the memorised clips: {ro:.5f}" + (" (most likely future)" if is_mdn else ""))
        ratio = ro / copy_err
        verdict = "PASS" if ratio < 0.1 else "FAIL"
        print(f"Stage D2 gate ({steps}-step err < 10% of copy-last on the memorised clips): {verdict} ({ratio:.1%})")
        return

    run_name = args.run_name or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}{'_noact' if args.no_actions else ''}"
    run_dir = ROOT / "runs" / "dynamics" / run_name
    if (run_dir / "log.csv").exists():
        raise FileExistsError(f"{run_dir} already has a log.csv; pick a new --run-name")
    (run_dir / "grids").mkdir(parents=True, exist_ok=True)
    grid_idx = np.array([150, 1400]) if seq_len == window_len else (np.array([0.075, 0.7]) * len(z_va)).astype(int)
    grid_z, grid_a = z_va[grid_idx], a_va[grid_idx]
    grid_frames = np.asarray(frames_va[grid_idx])

    config = {
        "run_name": run_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "torch": str(torch.__version__),
        "device": str(device),
        "seed": seed,
        "vae_checkpoint": str(vae_path),
        "latents": str(lat_dir),
        "seq_len": seq_len,
        "train_clips": n_train,
        "val_clips": len(z_va),
        "hidden_dim": hidden,
        "rollout_steps": steps,
        "rollout_weight": args.rollout_weight,
        "model": args.model,
        "n_mix": args.n_mix if is_mdn else None,
        "temperature": args.temperature if is_mdn else None,
        "no_actions": args.no_actions,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "epochs_max": args.epochs,
        "patience": args.patience,
        "selection_metric": "val NLL (teacher forcing)" if is_mdn else f"val latent error at h{steps} (open loop)",
        "params": sum(p.numel() for p in dyn.parameters()),
        "baseline_copy_last": base,
        "command": " ".join(sys.argv),
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    fields = ["epoch", "seconds", "train_loss", "train_tf", "train_rollout", "val_nll"] + [
        f"val_lat_h{h}" for h in range(1, steps + 1)
    ] + [f"val_{k}_h{h}" for h in hs for k in ("ship_err", "ship_found", "play_recall")]
    log_f = (run_dir / "log.csv").open("w", newline="")
    writer = csv.DictWriter(log_f, fieldnames=fields)
    writer.writeheader()

    print(
        f"Run {run_name} | model={args.model}{f' K={args.n_mix} temp={args.temperature}' if is_mdn else ''} hidden={hidden} rollout={steps} actions={'HIDDEN' if args.no_actions else 'used'} "
        f"seq={seq_len} lr={args.lr} batch={args.batch_size} train={n_train} val={len(z_va)} params={config['params']:,}"
    )
    key = "nll" if is_mdn else f"lat_h{steps}"
    best = {"epoch": 0, key: float("inf")}
    cuda_devs = [device] if device.type == "cuda" else []

    def evaluate(grid_path: Path) -> dict:
        """Val metrics with a fixed sampling seed, so MDN numbers are comparable between epochs."""
        with torch.random.fork_rng(devices=cuda_devs):
            torch.manual_seed(seed)
            out = ev.run(lambda z, a: dyn.forward_rollout(z[:, 0], a, steps=steps))
            save_rollout_grid(vae, dyn, grid_z, grid_a, grid_frames, grid_path, steps)
        if is_mdn:
            tot = 0.0
            with torch.no_grad():
                for s in range(0, len(z_va), 256):
                    zb, ab = z_va[s : s + 256], a_va[s : s + 256]
                    tot += mdn_nll(*dyn.mixture_teacher_forcing(zb, ab), zb[:, 1:]).item() * len(zb)
            out["nll"] = tot / len(z_va)
        return out

    stale = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        dyn.train()
        perm = torch.randperm(n_train, device=device)[: n_batches * args.batch_size]
        run = {"loss": 0.0, "tf": 0.0, "rollout": 0.0}
        for b in range(n_batches):
            idx = perm[b * args.batch_size : (b + 1) * args.batch_size]
            loss, st = batch_loss(dyn, *get_train(idx), steps, args.rollout_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            for k in run:
                run[k] += st[k] / n_batches
        dyn.eval()
        val = evaluate(run_dir / "grids" / f"epoch_{epoch:03d}.png")

        row = {"epoch": epoch, "seconds": round(time.time() - t0, 1), **{f"train_{k}": v for k, v in run.items()}}
        row.update({f"val_{k}": v for k, v in val.items() if f"val_{k}" in fields})
        writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
        log_f.flush()

        ckpt = {
            "epoch": epoch,
            "model": dyn.state_dict(),
            "latent_dim": z_va.size(-1),
            "n_actions": n_actions,
            "hidden_dim": hidden,
            "rollout_steps": steps,
            "seq_len": seq_len,
            "model_type": args.model,
            "n_mix": args.n_mix,
            "temperature": args.temperature,
            "no_actions": args.no_actions,
            "vae_checkpoint": str(vae_path),
            "val": val,
            "seed": seed,
            "run_name": run_name,
        }
        torch.save(ckpt, run_dir / "last.pt")
        improved = val[key] < best[key]
        if improved:
            best = {"epoch": epoch, **val}
            torch.save(ckpt, run_dir / "best.pt")
            stale = 0
        else:
            stale += 1
        beat = val[f"lat_h{steps}"] / base[f"lat_h{steps}"]
        print(
            f"epoch {epoch:03d} {row['seconds']:4.1f}s  train={run['loss']:.4f}  "
            + (f"val nll={val['nll']:.4f}  " if is_mdn else "")
            + f"val err h1={val['lat_h1']:.4f} h8={val['lat_h8']:.4f}"
            + (f" h{steps}={val[f'lat_h{steps}']:.4f}" if steps != 8 else "")
            + f" ({beat:.0%} of copy-last)  ship err "
            + " ".join(f"h{h}={val[f'ship_err_h{h}']:.2f}px" for h in hs if h > 1)
            + ("  *best" if improved else f"  (no gain {stale}/{args.patience})")
        )
        if stale >= args.patience:
            print(f"Early stop: no val improvement for {args.patience} epochs.")
            break
    log_f.close()
    summary = {"run_name": run_name, "epochs_run": epoch, "best": best, "baseline_copy_last": base}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Done. Best epoch {best['epoch']}" + (f" (val nll {best['nll']:.4f})" if is_mdn else "")
        + f": {steps}-step err {best[f'lat_h{steps}']:.4f} vs copy-last {base[f'lat_h{steps}']:.4f} "
        f"({best[f'lat_h{steps}'] / base[f'lat_h{steps}']:.0%}); ship err h{steps} {best[f'ship_err_h{steps}']:.2f}px "
        f"vs {base[f'ship_err_h{steps}']:.2f}px"
    )
    print(f"Checkpoint: {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
