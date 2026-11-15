#!/usr/bin/env python3
"""Slow-path diagnostic — NO training.

Inspect frozen VAE and dynamics separately before trusting play.py.

Gates:
  A) VAE reconstruction on held-out frames
  B) Dynamics one-step (teacher forcing): real z_t + a_t -> pred z_{t+1}
  C) Dynamics open-loop rollout for 8 steps from z_0

Writes figures + metrics under outputs/figures/diagnose/ and stops.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import WindowDataset  # noqa: E402
from src.metrics import error_overlay, fg_metrics, load_hud_mask  # noqa: E402
from src.models import DynamicsGRU, load_frozen_vae  # noqa: E402

OUT = ROOT / "outputs" / "figures" / "diagnose"


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = F.mse_loss(a, b).item()
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(1.0 / mse))


def to_u8(x: torch.Tensor) -> np.ndarray:
    return (x.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)


def font(size: int = 14):
    try:
        return ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size
        )
    except OSError:
        return ImageFont.load_default()


def tile_row(images: list[np.ndarray], labels: list[str], scale: int = 4) -> Image.Image:
    """images: list of HxW uint8; labels under each."""
    h, w = images[0].shape
    cell = h * scale
    label_h = 22
    canvas = Image.new("RGB", (cell * len(images), cell + label_h), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    f = font(12)
    for i, (im, lab) in enumerate(zip(images, labels)):
        tile = Image.fromarray(im, mode="L").resize((cell, cell), Image.NEAREST)
        canvas.paste(tile.convert("RGB"), (i * cell, 0))
        draw.text((i * cell + 4, cell + 4), lab, fill=(220, 220, 220), font=f)
    return canvas


def stack_rows(rows: list[Image.Image], row_titles: list[str]) -> Image.Image:
    title_h = 24
    w = max(r.width for r in rows)
    h = sum(r.height + title_h for r in rows)
    canvas = Image.new("RGB", (w, h), (12, 12, 12))
    draw = ImageDraw.Draw(canvas)
    f = font(14)
    y = 0
    for title, row in zip(row_titles, rows):
        draw.text((6, y + 4), title, fill=(100, 220, 180), font=f)
        y += title_h
        canvas.paste(row, (0, y))
        y += row.height
    return canvas


@torch.no_grad()
def encode_windows(vae, frames: torch.Tensor) -> torch.Tensor:
    b, t, c, h, w = frames.shape
    z = vae.encode_mu(frames.reshape(b * t, c, h, w))
    return z.view(b, t, -1)


def overlay_row(recon: torch.Tensor, real: torch.Tensor, n: int, scale: int = 4) -> Image.Image:
    cell = real.shape[-1] * scale
    label_h = 22
    canvas = Image.new("RGB", (cell * n, cell + label_h), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    f = font(12)
    for i in range(n):
        ov = error_overlay(recon[i, 0].cpu().numpy(), real[i, 0].cpu().numpy())
        canvas.paste(Image.fromarray(ov, mode="RGB").resize((cell, cell), Image.NEAREST), (i * cell, 0))
        draw.text((i * cell + 4, cell + 4), f"fg #{i}", fill=(220, 220, 220), font=f)
    return canvas


def gate_a_vae(vae, frames: torch.Tensor, out_dir: Path, hud_mask: torch.Tensor | None) -> dict:
    """frames [B,1,H,W] single frames."""
    mu, logvar = vae.encode(frames)
    recon = vae.decode(mu)  # latent mean, as the dynamics model will use it
    metrics = fg_metrics(recon, frames, hud_mask)
    metrics.update(
        {
            "mu_abs_mean": float(mu.abs().mean()),
            "kl_mean": float((-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).mean()),
            "n_frames": int(frames.size(0)),
        }
    )
    n = min(8, frames.size(0))
    reals = [to_u8(frames[i, 0]) for i in range(n)]
    preds = [to_u8(recon[i, 0]) for i in range(n)]
    row_r = tile_row(reals, [f"real {i}" for i in range(n)])
    row_p = tile_row(preds, [f"recon {i}" for i in range(n)])
    row_o = overlay_row(recon, frames, n)
    grid = stack_rows(
        [row_r, row_p, row_o],
        [
            "GATE A — real frames",
            "GATE A — VAE reconstructions",
            "GATE A — foreground: green drawn, red missed, blue drawn but not real",
        ],
    )
    path = out_dir / "gate_a_vae_recon.png"
    grid.save(path)
    metrics["figure"] = str(path)
    return metrics


def gate_b_onestep(vae, dyn, batch: dict, device: torch.device, out_dir: Path) -> dict:
    frames = batch["frames"].to(device)  # [B,T,1,H,W]
    actions = batch["actions"].to(device)
    z = encode_windows(vae, frames)
    # one-step from t=0: use true z0 + a0 -> pred z1
    z1_pred, _ = dyn.step(z[:, 0], actions[:, 0], None)
    z1_true = z[:, 1]
    lat_mse = F.mse_loss(z1_pred, z1_true).item()

    img_true = frames[:, 1]
    img_from_true_z = vae.decode(z1_true)
    img_from_pred_z = vae.decode(z1_pred)

    metrics = {
        "latent_mse": lat_mse,
        "psnr_true_z_decode_vs_real": psnr(img_from_true_z, img_true),
        "psnr_pred_z_decode_vs_real": psnr(img_from_pred_z, img_true),
        "psnr_pred_vs_true_z_decode": psnr(img_from_pred_z, img_from_true_z),
    }

    n = min(6, frames.size(0))
    rows = []
    titles = []
    for name, tensor in [
        ("real frame t=1", img_true),
        ("decode(true z_1)  [VAE only]", img_from_true_z),
        ("decode(pred z_1)  [dynamics 1-step]", img_from_pred_z),
    ]:
        imgs = [to_u8(tensor[i, 0]) for i in range(n)]
        rows.append(tile_row(imgs, [f"#{i}" for i in range(n)]))
        titles.append(f"GATE B — {name}")
    grid = stack_rows(rows, titles)
    path = out_dir / "gate_b_onestep.png"
    grid.save(path)
    metrics["figure"] = str(path)
    return metrics


def gate_c_rollout(
    vae, dyn, batch: dict, device: torch.device, out_dir: Path, steps: int = 8
) -> dict:
    frames = batch["frames"].to(device)
    actions = batch["actions"].to(device)
    z = encode_windows(vae, frames)
    steps = min(steps, frames.size(1) - 1)
    pred_z = dyn.forward_rollout(z[:, 0], actions, steps=steps)  # [B,S,D]
    true_z = z[:, 1 : steps + 1]

    lat_mse_by_h = []
    psnr_by_h = []
    for h in range(steps):
        lat_mse_by_h.append(F.mse_loss(pred_z[:, h], true_z[:, h]).item())
        dec = vae.decode(pred_z[:, h])
        real = frames[:, h + 1]
        psnr_by_h.append(psnr(dec, real))

    metrics = {
        "steps": steps,
        "latent_mse_by_horizon": lat_mse_by_h,
        "psnr_by_horizon": psnr_by_h,
        "latent_mse_h1": lat_mse_by_h[0],
        "latent_mse_h8": lat_mse_by_h[min(7, steps - 1)],
        "psnr_h1": psnr_by_h[0],
        "psnr_h8": psnr_by_h[min(7, steps - 1)],
    }

    # One example sequence: real vs open-loop decode
    i = 0
    real_imgs = [to_u8(frames[i, h + 1, 0]) for h in range(steps)]
    pred_imgs = [
        to_u8(vae.decode(pred_z[i, h : h + 1])[0, 0]) for h in range(steps)
    ]
    row_r = tile_row(real_imgs, [f"real t+{h+1}" for h in range(steps)], scale=4)
    row_p = tile_row(pred_imgs, [f"ol t+{h+1}" for h in range(steps)], scale=4)
    grid = stack_rows(
        [row_r, row_p],
        [
            "GATE C — real future frames (action replay)",
            "GATE C — open-loop decode (pred latents, no real z after t=0)",
        ],
    )
    path = out_dir / "gate_c_rollout8.png"
    grid.save(path)
    metrics["figure"] = str(path)
    return metrics


def interpret(metrics: dict) -> list[str]:
    notes = []
    a = metrics["gate_a"]
    rec = a.get("play_recall", a["fg_recall"])
    which = "play_recall" if "play_recall" in a else "fg_recall"
    verdict = "PASS" if rec >= 0.7 else "FAIL"
    notes.append(
        f"GATE A: {verdict} — {which}={rec:.3f} (need >= 0.70), fg_recall={a['fg_recall']:.3f}, "
        f"fg_precision={a['fg_precision']:.3f}, fg_mse={a['fg_mse']:.4f}. "
        f"PSNR={a['psnr']:.2f} is reported but not used: black background inflates it. "
        "Confirm with the figure."
    )
    if verdict == "FAIL":
        notes.append("GATE A failed: Gates B and C decode through this VAE, so their numbers are not meaningful.")

    if "gate_b" not in metrics:
        return notes
    b = metrics["gate_b"]
    if b["psnr_pred_z_decode_vs_real"] >= b["psnr_true_z_decode_vs_real"] - 3:
        notes.append("GATE B: one-step dynamics decode is close to decoding the true next latent — good sign.")
    else:
        notes.append(
            "GATE B: one-step pred decode is much worse than true-z decode — dynamics one-step is the weak link."
        )

    c = metrics["gate_c"]
    drop = c["psnr_h1"] - c["psnr_h8"]
    notes.append(
        f"GATE C: PSNR h1={c['psnr_h1']:.2f} → h8={c['psnr_h8']:.2f} (drop {drop:.2f}). "
        "Large drop = open-loop drift (expected early; must improve before trusting play)."
    )
    if c["psnr_h8"] < 12:
        notes.append("GATE C: horizon-8 is poor — do NOT trust interactive play yet.")
    return notes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-batches", type=int, default=4, help="Val batches for averaged metrics")
    p.add_argument("--vae", type=Path, default=None, help="Override visual.checkpoint")
    p.add_argument("--dynamics", type=Path, default=None, help="Override dynamics.checkpoint")
    p.add_argument("--vae-only", action="store_true", help="Run Gate A only")
    p.add_argument("--out-dir", type=Path, default=OUT)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    device_s = args.device or cfg.get("device", "cuda:0")
    if device_s.startswith("cuda") and not torch.cuda.is_available():
        device_s = "cpu"
    device = torch.device(device_s)

    processed = Path(cfg["data"]["processed_dir"])
    if not processed.is_absolute():
        processed = ROOT / processed
    vae_ckpt = Path(args.vae or cfg["visual"]["checkpoint"])
    if not vae_ckpt.is_absolute():
        vae_ckpt = ROOT / vae_ckpt
    dyn_ckpt = Path(args.dynamics or cfg["dynamics"]["checkpoint"])
    if not dyn_ckpt.is_absolute():
        dyn_ckpt = ROOT / dyn_ckpt

    OUT = args.out_dir
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")
    print(f"VAE: {vae_ckpt}")
    if not args.vae_only:
        print(f"Dynamics: {dyn_ckpt}")
    print("No training — diagnostic only.\n")

    hud_path = processed / "hud_mask.npy"
    hud_mask = load_hud_mask(hud_path, device) if hud_path.is_file() else None
    if hud_mask is None:
        print(f"No {hud_path}; run scripts/check_data.py for play-area metrics.")

    vae = load_frozen_vae(vae_ckpt, device)
    dyn = None
    if not args.vae_only:
        dckpt = torch.load(dyn_ckpt, map_location=device, weights_only=False)
        dyn = DynamicsGRU(
            latent_dim=int(dckpt.get("latent_dim", 128)),
            n_actions=int(dckpt.get("n_actions", 6)),
            hidden_dim=int(dckpt.get("hidden_dim", 256)),
        ).to(device)
        dyn.load_state_dict(dckpt["model"])
        dyn.eval()

    val_ds = WindowDataset(processed / "val")
    loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(0),
    )

    # Collect a few batches
    batches = []
    for i, batch in enumerate(loader):
        batches.append(batch)
        if i + 1 >= args.num_batches:
            break
    # flatten some frames for gate A
    frame_list = []
    for batch in batches:
        # random t per window already not — take t=0 and t=8 if exists
        fr = batch["frames"]
        frame_list.append(fr[:, 0])
        if fr.size(1) > 8:
            frame_list.append(fr[:, 8])
    frames_a = torch.cat(frame_list, dim=0).to(device)

    print("=== GATE A: VAE reconstruction ===")
    gate_a = gate_a_vae(vae, frames_a, OUT, hud_mask)
    print(json.dumps({k: v for k, v in gate_a.items() if k != "figure"}, indent=2))
    print(f"figure: {gate_a['figure']}\n")

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "vae_checkpoint": str(vae_ckpt),
        "gate_a": gate_a,
    }
    if dyn is not None:
        print("=== GATE B: dynamics one-step ===")
        gate_b = gate_b_onestep(vae, dyn, batches[0], device, OUT)
        print(json.dumps({k: v for k, v in gate_b.items() if k != "figure"}, indent=2))
        print(f"figure: {gate_b['figure']}\n")

        print("=== GATE C: open-loop 8-step rollout ===")
        gate_c = gate_c_rollout(vae, dyn, batches[0], device, OUT, steps=8)
        print(json.dumps({k: v for k, v in gate_c.items() if k != "figure"}, indent=2))
        print(f"figure: {gate_c['figure']}\n")
        report.update({"dynamics_checkpoint": str(dyn_ckpt), "gate_b": gate_b, "gate_c": gate_c})
    notes = interpret(report)
    report["interpretation"] = notes

    report_path = OUT / "report.json"
    # make JSON safe
    def scrub(o):
        if isinstance(o, dict):
            return {k: scrub(v) for k, v in o.items()}
        if isinstance(o, list):
            return [scrub(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        return o

    report_path.write_text(json.dumps(scrub(report), indent=2) + "\n")

    readme = OUT / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Stage diagnostic (no training)",
                "",
                "Open the PNGs in order. Do not change play.py until these gates look honest.",
                "",
                "## Figures",
                f"- Gate A: `{Path(gate_a['figure']).name}` — ship/demons in both rows; third row mostly green, little red",
                *(
                    [
                        f"- Gate B: `{Path(report['gate_b']['figure']).name}` — row3 should resemble row1 if one-step dynamics works",
                        f"- Gate C: `{Path(report['gate_c']['figure']).name}` — bottom row drifts over t+1…t+8; watch how fast it dies",
                    ]
                    if "gate_b" in report
                    else []
                ),
                "",
                "## Interpretation",
                *[f"- {n}" for n in notes],
                "",
                f"Full metrics: `{report_path.name}`",
                "",
            ]
        )
    )

    print("=== Interpretation (read with the PNGs) ===")
    for n in notes:
        print(f"* {n}")
    print(f"\nWrote {report_path}")
    print(f"Wrote {readme}")
    print("STOP here — review figures before any more training or play wiring.")


if __name__ == "__main__":
    main()
