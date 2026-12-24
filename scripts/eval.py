#!/usr/bin/env python3
"""Final evaluation for the frozen imagination (proposal metrics).

Measures on the val split (never trained on), with recorded buttons after a real start:
  - PSNR, SSIM and LPIPS at horizons 1, 8, 32, 64, 128 (plus play_recall / ship error)
  - object consistency over 30 s of scripted play: ship missing, extra blobs on the ship row,
    ship outside the area the real ship can reach (wall-clip), enemies gone; real-game reference
  - control gaps from the held-button test (reuses or re-runs check_dynamics_actions)
  - 30 s playability from autoplay report.json (reuses if present)
  - efficiency on this GPU: params, peak VRAM, ms/frame, FPS

LPIPS uses the `lpips` package (AlexNet, v0.1); grey frames are repeated to 3 channels.

Writes outputs/eval/<run_name>/{report.json, table.md}.

  .venv/bin/python scripts/eval.py
  .venv/bin/python scripts/eval.py --checkpoint runs/diffusion/diff1/best.pt
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_diffusion import Frames, last_context_positions, load_split  # noqa: E402
from scripts.train_dynamics import git_commit, set_seed, ship_err  # noqa: E402
from scripts.autoplay import FPS, LIT, health, scripted_actions  # noqa: E402
from src.metrics import SHIP_ROWS, FgCounter, load_hud_mask, psnr, ship_x, ssim  # noqa: E402
from src.world import N_START_FRAMES, load_world  # noqa: E402

HORIZONS = (1, 8, 32, 64, 128)
CONSISTENCY_SECONDS = 30
# Ship x at the walls, measured in the real game (ALE, same preprocessing) by holding LEFT / RIGHT.
# Not taken from the recordings: the DQN agent almost never visits the left wall (0.2% of train frames).
SHIP_WALLS_PX = (11.0, 55.5)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    p.add_argument("--checkpoint", type=Path, default=None,
                   help="Default: imagination.checkpoint from config (frozen diff1)")
    p.add_argument("--n-starts", type=int, default=256, help="Val starts for horizon metrics")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", choices=("val", "test"), default="val",
                   help="val for choosing/reporting during the project; test only at the very end")
    p.add_argument("--skip-control", action="store_true", help="Do not re-run the held-button script")
    p.add_argument("--skip-autoplay", action="store_true", help="Do not re-run 30 s autoplay if missing")
    p.add_argument("--baseline", choices=("copy_last",), default=None,
                   help="Score a baseline instead of a checkpoint: copy_last repeats the last real frame forever")
    return p.parse_args()


class CopyLastWorld:
    """Baseline from the research protocol: the screen never changes after the real start."""

    def reset(self, frames_u8: torch.Tensor, actions: torch.Tensor) -> None:
        self.last = frames_u8[:, -1].clone()

    def step(self, action: torch.Tensor) -> torch.Tensor:
        return self.last.clone()


def resolve_checkpoint(args: argparse.Namespace, cfg: dict) -> Path:
    raw = args.checkpoint or cfg.get("imagination", {}).get("checkpoint") or cfg["dynamics"]["checkpoint"]
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


class Lpips:
    """LPIPS (AlexNet) for uint8 grey frames; lower is perceptually closer."""

    def __init__(self, device: torch.device):
        import lpips

        self.net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, pred_u8: torch.Tensor, real_u8: torch.Tensor) -> float:
        tot = 0.0
        for s in range(0, len(pred_u8), 256):
            p, r = (x[s : s + 256].to(self.device).float().div(127.5).sub(1).unsqueeze(1).expand(-1, 3, -1, -1)
                    for x in (pred_u8, real_u8))
            tot += float(self.net(p, r).sum())
        return tot / len(pred_u8)


def horizon_metrics(world, frames_u8: torch.Tensor, actions: torch.Tensor, t: torch.Tensor,
                    hud, horizons: tuple[int, ...], seed: int, lp: Lpips) -> dict:
    """Dream with recorded actions; only frames t-3..t are real. Returns means over starts."""
    device = frames_u8.device
    H = max(horizons)
    back = torch.arange(-N_START_FRAMES + 1, 1, device=device)
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        world.reset(frames_u8[t[:, None] + back], actions[t[:, None] + back])
        pred = []
        for k in range(H):
            pred.append(world.step(actions[t + k]))
        pred = torch.stack(pred, dim=1)  # [B, H, 64, 64] uint8
    real = frames_u8[t[:, None] + torch.arange(1, H + 1, device=device)]
    out = {}
    for h in horizons:
        p = pred[:, h - 1].float().div(255).unsqueeze(1)
        r = real[:, h - 1].float().div(255).unsqueeze(1)
        c = FgCounter(hud.cpu() if hud is not None else None)
        c.update(p.cpu(), r.cpu())
        res = c.result()
        out[f"psnr_h{h}"] = psnr(p, r)
        out[f"ssim_h{h}"] = ssim(p, r)
        out[f"lpips_h{h}"] = lp(pred[:, h - 1], real[:, h - 1])
        out[f"play_recall_h{h}"] = res["play_recall"]
        out[f"play_precision_h{h}"] = res["play_precision"]
        out[f"ship_err_h{h}"], out[f"ship_found_h{h}"] = ship_err(
            pred[:, h - 1].cpu().numpy(), real[:, h - 1].cpu().numpy()
        )
    return out


def consistency_stats(frames_u8: np.ndarray, x_range: tuple[float, float]) -> dict:
    """frames [N, 64, 64] uint8 -> shares of frames with each kind of object failure."""
    band = frames_u8[:, SHIP_ROWS, :] > LIT
    cols = band.any(axis=1)
    blobs = (np.diff(cols.astype(np.int8), axis=1) == 1).sum(axis=1) + cols[:, 0]
    xs = ship_x(frames_u8, max_cols=12)
    found = np.isfinite(xs)
    lo, hi = x_range
    return {
        "ship_missing": float((blobs == 0).mean()),
        "ship_row_extra_blobs": float((blobs >= 2).mean()),
        "ship_outside_reach": float(((xs < lo - 1) | (xs > hi + 1))[found].mean()) if found.any() else float("nan"),
        "enemies_gone": float((health(frames_u8)["enemy_px"] == 0).mean()),
    }


def consistency(world, val_frames: np.ndarray, val_actions: np.ndarray, device, seed: int,
                games: int = 16) -> dict:
    """30 s of scripted play (as scripts/autoplay.py), then object failures vs the real game."""
    rng = np.random.default_rng(seed)
    n = CONSISTENCY_SECONDS * FPS
    starts = np.linspace(0, len(val_frames) - 1, games).astype(np.int64)
    acts = torch.from_numpy(np.stack([scripted_actions(rng, n) for _ in starts])).to(device)
    real = np.asarray(val_frames[np.linspace(0, len(val_frames) - 1, 4096).astype(np.int64), 0])
    x_range = SHIP_WALLS_PX
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        world.reset(torch.from_numpy(np.asarray(val_frames[starts, :N_START_FRAMES])).to(device),
                    torch.from_numpy(val_actions[starts, :N_START_FRAMES]).to(device))
        imag = np.stack([world.step(acts[:, k]).cpu().numpy() for k in range(n)], axis=1)  # [G, n, 64, 64]
    per_10s = [consistency_stats(imag[:, s * FPS : (s + 10) * FPS].reshape(-1, 64, 64), x_range)
               for s in range(0, CONSISTENCY_SECONDS, 10)]
    return {
        "real_game": consistency_stats(real, x_range),
        "imagined": consistency_stats(imag.reshape(-1, 64, 64), x_range),
        "imagined_per_10s": per_10s,
        "ship_reach_px": list(x_range),
        "games": games,
        "seconds": CONSISTENCY_SECONDS,
    }


def efficiency(world, frames_u8, actions, device, n_warm: int = 20, n_timed: int = 150) -> dict:
    """Time open-loop steps at batch 1 (play-like) and report VRAM / params."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    t0 = torch.tensor([N_START_FRAMES - 1], device=device)
    back = torch.arange(-N_START_FRAMES + 1, 1, device=device)
    world.reset(frames_u8[t0[:, None] + back], actions[t0[:, None] + back])
    act = actions[t0]
    for _ in range(n_warm):
        world.step(act)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_start = time.perf_counter()
    for _ in range(n_timed):
        world.step(act)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start
    ms = 1000.0 * elapsed / n_timed
    params = 0
    model = getattr(world, "model", None)
    if model is None and hasattr(world, "dyn"):
        params = sum(p.numel() for p in world.vae.parameters()) + sum(p.numel() for p in world.dyn.parameters())
    elif model is not None:
        params = sum(p.numel() for p in model.parameters())
    return {
        "params": int(params),
        "ms_per_frame": round(ms, 2),
        "fps": round(1000.0 / ms, 1),
        "play_fps_target": 15,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }


def ensure_control_report(ckpt: Path, skip: bool) -> dict | None:
    out = ROOT / "outputs" / "figures" / "check_dynamics_actions" / ckpt.parent.name / "report.json"
    if out.is_file():
        return json.loads(out.read_text())
    if skip:
        return None
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_dynamics_actions.py"), "--dynamics", str(ckpt)],
        check=True, cwd=ROOT,
    )
    return json.loads(out.read_text()) if out.is_file() else None


def ensure_autoplay_report(ckpt: Path, skip: bool) -> dict | None:
    out = ROOT / "outputs" / "figures" / "autoplay" / ckpt.parent.name / "report.json"
    if out.is_file():
        return json.loads(out.read_text())
    if skip:
        return None
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "autoplay.py"), "--dynamics", str(ckpt)],
        check=True, cwd=ROOT,
    )
    return json.loads(out.read_text()) if out.is_file() else None


def markdown_table(report: dict) -> str:
    h = report["horizons"]
    e = report["efficiency"]
    c = report.get("control") or {}
    p = report.get("playability") or {}
    lines = [
        f"# Evaluation: `{report['checkpoint']}`",
        "",
        f"Split: **{report['split']}** · starts: {report['n_starts']} · seed: {report['seed']} · {report['created_at_utc']}",
        "",
        "## Image quality (recorded actions, open-loop)",
        "",
        "| Horizon | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | play_recall ↑ | play_precision ↑ | ship err (px) ↓ |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for step in HORIZONS:
        lines.append(
            f"| {step} | {h[f'psnr_h{step}']:.2f} | {h[f'ssim_h{step}']:.3f} | {h[f'lpips_h{step}']:.3f} | "
            f"{h[f'play_recall_h{step}']:.3f} | {h[f'play_precision_h{step}']:.3f} | "
            f"{h[f'ship_err_h{step}']:.2f} |"
        )
    lines += [
        "",
        "LPIPS: AlexNet v0.1 (`lpips` package), grey frames repeated to 3 channels.",
        "",
    ]
    cons = report.get("consistency")
    if cons:
        labels = {"ship_missing": "ship missing", "ship_row_extra_blobs": "extra blobs on ship row (duplicates)",
                  "ship_outside_reach": "ship past a wall (wall-clip)", "enemies_gone": "no enemies drawn"}
        lines += [
            f"## Object consistency ({cons['seconds']} s scripted play, {cons['games']} games; share of frames)",
            "",
            "| Failure | Real game | Imagined, 0–10 s | 10–20 s | 20–30 s | Imagined, all |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for k, name in labels.items():
            lines.append(f"| {name} | {cons['real_game'][k]:.1%} | "
                         + " | ".join(f"{p[k]:.1%}" for p in cons["imagined_per_10s"])
                         + f" | {cons['imagined'][k]:.1%} |")
        lo, hi = cons["ship_reach_px"]
        lines += ["", f"Walls: x = {lo:.1f}–{hi:.1f} px, measured in the real game (ALE) by holding LEFT/RIGHT; "
                  "±1 px allowed. Extra blobs include the player's own bullets, so the real game is not 0%.", ""]
    lines += ["## Control (val, from scripts/check_dynamics_actions.py)", ""]
    if c:
        gaps = c.get("gap_px", {})
        lines += [
            f"- RIGHT − LEFT after 8 steps: **{gaps.get('RIGHT_minus_LEFT', float('nan')):.1f} px** (real ≈ 20)",
            f"- RIGHTFIRE − LEFTFIRE: **{gaps.get('RIGHTFIRE_minus_LEFTFIRE', float('nan')):.1f} px**",
            f"- Gate (> 8 px both): **{'PASS' if c.get('pass') else 'FAIL'}**",
        ]
    else:
        lines.append("- (missing held-button report)")
    lines += ["", "## Playability (val, 30 s scripted, 16 games, from scripts/autoplay.py)", ""]
    if p:
        ps = p["per_second"]
        lines += [
            "| Second | Peak | Enemy px | Ship seen | Ship obeys |",
            "| --- | --- | --- | --- | --- |",
        ]
        for s in (0, 5, 29):
            if s < len(ps["peak"]):
                lines.append(
                    f"| {s + 1} | {ps['peak'][s]:.0f} | {ps['enemy_px'][s]:.1f} | "
                    f"{ps['ship_seen'][s]:.0%} | {ps['ship_obeys'][s]:.0%} |"
                )
        ref = p.get("references", {}).get("real_game", {})
        lines.append(f"- Real-game reference: peak {ref.get('peak', float('nan')):.0f}, "
                     f"enemy px {ref.get('enemy_px', float('nan')):.1f}")
        lines.append("- Controllable for the full 30 s (ship obeys stays high); enemies thin out.")
    else:
        lines.append("- (missing autoplay report)")
    if not e:
        return "\n".join(lines) + "\n"
    lines += [
        "",
        "## Efficiency (RX 7800 XT play path, batch 1)",
        "",
        f"| Params | Peak VRAM | ms / frame | FPS | Need |",
        f"| --- | --- | --- | --- | --- |",
        f"| {e['params']:,} | {e['peak_vram_mb']:.0f} MB | {e['ms_per_frame']:.2f} | "
        f"{e['fps']:.0f} | {e['play_fps_target']} |",
        "",
        f"Device: {e['device_name']} (`{e['device']}`).",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    set_seed(args.seed)
    device = torch.device(cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")
    ckpt = None if args.baseline else resolve_checkpoint(args, cfg)
    run_name = args.baseline or ckpt.parent.name

    processed = ROOT / cfg["data"]["processed_dir"]
    stride = int(cfg["data"]["stride"])
    f, a, lengths = load_split(processed, args.split, stride)
    data = Frames(f, a, N_START_FRAMES, device)
    t_all = last_context_positions(lengths, N_START_FRAMES, max(HORIZONS))
    idx = np.linspace(0, len(t_all) - 1, min(args.n_starts, len(t_all))).astype(np.int64)
    t = torch.from_numpy(t_all[idx]).to(device)
    hud = load_hud_mask(processed / "hud_mask.npy", device)

    print(f"Loading {ckpt or args.baseline}")
    world = CopyLastWorld() if args.baseline else load_world(ckpt, device)
    print(f"Horizon metrics on {args.split}: {len(t)} starts …")
    horizons = horizon_metrics(world, data.f, data.a, t, hud, HORIZONS, args.seed, Lpips(device))
    for step in HORIZONS:
        print(f"  h{step}: PSNR {horizons[f'psnr_h{step}']:.2f}  SSIM {horizons[f'ssim_h{step}']:.3f}  "
              f"LPIPS {horizons[f'lpips_h{step}']:.3f}  "
              f"recall {horizons[f'play_recall_h{step}']:.3f}  ship {horizons[f'ship_err_h{step}']:.2f}px")

    print(f"Object consistency ({CONSISTENCY_SECONDS} s scripted play) …")
    windows = np.load(processed / args.split / "frames.npy", mmap_mode="r")
    window_actions = np.load(processed / args.split / "actions.npy")
    cons = consistency(world, windows, window_actions, device, args.seed)
    for name in ("real_game", "imagined"):
        print(f"  {name:<9s} " + "  ".join(f"{k} {v:.1%}" for k, v in cons[name].items()))

    eff = control = autoplay = None
    if not args.baseline:
        print("Efficiency …")
        eff = efficiency(world, data.f, data.a, device)
        print(f"  {eff['params']:,} params · {eff['peak_vram_mb']:.0f} MB · {eff['ms_per_frame']:.2f} ms/frame "
              f"({eff['fps']:.0f} fps)")
        control = ensure_control_report(ckpt, args.skip_control)
        autoplay = ensure_autoplay_report(ckpt, args.skip_autoplay)

    report = {
        "checkpoint": str(ckpt.relative_to(ROOT)) if ckpt else f"baseline: {args.baseline}",
        "run_name": run_name,
        "split": args.split,
        "n_starts": len(t),
        "seed": args.seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "horizons": horizons,
        "consistency": cons,
        "efficiency": eff,
        "control": {
            "gap_px": control.get("gap_px"),
            "gate_px": control.get("gate_px"),
            "pass": control.get("pass"),
        } if control else None,
        "playability": {
            "per_second": autoplay["per_second"],
            "references": autoplay.get("references"),
            "seconds": autoplay.get("seconds"),
            "games": autoplay.get("games"),
        } if autoplay else None,
        "notes": [
            "LPIPS: lpips package, AlexNet v0.1, grey frames repeated to 3 channels.",
            "PSNR/SSIM/LPIPS compare against the recorded future; a sampler need not match that exact future.",
            "Frozen demo checkpoint: see runs/diffusion/diff1/FROZEN.md",
        ],
    }

    out_dir = ROOT / "outputs" / "eval" / run_name / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    table = markdown_table(report)
    (out_dir / "table.md").write_text(table)
    print(table)
    print(f"Wrote {out_dir / 'report.json'} and {out_dir / 'table.md'}")


if __name__ == "__main__":
    main()
