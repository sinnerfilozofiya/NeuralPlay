#!/usr/bin/env python3
"""Collect the figures used in docs/PROJECT_STORY.md into docs/story/figures/ (tracked by git).

outputs/ and runs/ are git-ignored, so the story keeps its own copies.
Also draws two summary charts from the run logs.

Example:
  .venv/bin/python scripts/make_story_figures.py
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "story" / "figures"

COPIES = {
    "vae_01_pilot_epoch15.png": "outputs/figures/vae/epoch_015_real_recon.png",
    "vae_02_pilot_overlay.png": "outputs/figures/diagnose/gate_a_vae_recon.png",
    "vae_03_data_frames_and_mask.png": "outputs/figures/check_data/frame_grid.png",
    "vae_04_pixel_histogram.png": "outputs/figures/check_data/pixel_histogram.png",
    "vae_05_hud_mask.png": "outputs/figures/check_data/hud_mask.png",
    "vae_06_overfit_mse.png": "runs/vae/stage2_overfit_mse/overfit_final.png",
    "vae_07_overfit_weighted.png": "runs/vae/stage2_overfit_weighted/overfit_final.png",
    "vae_08_collapse_weighted_default_init.png": "runs/vae/stage3b_full_weighted/grids/epoch_005.png",
    "vae_09_kaiming_mse.png": "runs/vae/stage3d_kaiming_mse/grids/epoch_005.png",
    "vae_10_kaiming_weighted.png": "runs/vae/stage3d_kaiming_weighted/grids/epoch_005.png",
    "vae_11_final_epoch14.png": "runs/vae/stage4_weighted_full/grids/epoch_014.png",
    "vae_12_final_gate_a_zoom.png": "outputs/figures/diagnose_stage4/gate_a_zoom.png",
    "vae_13_viewer_clip.gif": "outputs/figures/view_vae/val_300_150.gif",
    "data_01_actions_before_fix_channel0.png": "outputs/figures/check_actions_ch0_oldest/action_effects.png",
    "data_02_actions_after_fix_last_channel.png": "outputs/figures/check_actions/action_effects.png",
    "dyn_01_gru_rollout_grid.png": "runs/dynamics/d3_actions/grids/epoch_018.png",
    "dyn_02_gru_held_buttons.png": "outputs/figures/check_dynamics_actions/d3_actions/held_buttons.png",
    "dyn_03_gru_longplay_sheet.png": "outputs/figures/autoplay/d3_actions/sheet.png",
    "dyn_04_gru_longplay_health.png": "outputs/figures/autoplay/d3_actions/health.png",
    "dyn_05_long32_longplay_sheet.png": "outputs/figures/autoplay/d5_long32/sheet.png",
    "dyn_06_mdn_t0_longplay_sheet.png": "outputs/figures/autoplay/d6_mdn_t0/sheet.png",
    "dyn_07_mdn_t1_longplay_sheet.png": "outputs/figures/autoplay/d6_mdn_t1/sheet.png",
    "dyn_08_where_detail_is_lost.png": "outputs/figures/bottleneck/pipeline_detail.png",
    "dyn_09_diamond_reference_sheet.png": "outputs/figures/autoplay/diamond_reference/sheet.png",
    "dyn_10_diamond_reference_play.gif": "outputs/figures/autoplay/diamond_reference/play.gif",
    "diff_01_dream_grid_epoch01.png": "runs/diffusion/diff1/grids/epoch_001.png",
    "diff_02_dream_grid_best.png": "runs/diffusion/diff1/grids/epoch_049.png",
    "diff_03_held_buttons.png": "outputs/figures/check_dynamics_actions/diff1/held_buttons.png",
    "diff_04_longplay_sheet.png": "outputs/figures/autoplay/diff1/sheet.png",
    "diff_05_longplay_health.png": "outputs/figures/autoplay/diff1/health.png",
    "diff_06_longplay.gif": "outputs/figures/autoplay/diff1/play.gif",
}
# progress_*.{gif,png,mp4} are made by scripts/make_progress_media.py and play.py --record.


def read_log(path: Path) -> list[dict]:
    with path.open() as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def learning_curve() -> None:
    rows = read_log(ROOT / "runs/vae/stage4_weighted_full/log.csv")
    ep = [r["epoch"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(8, 4.2))
    ax1.plot(ep, [r["val_play_recall"] for r in rows], "o-", color="tab:green", label="val play_recall")
    ax1.plot(ep, [r["val_play_precision"] for r in rows], "s-", color="tab:blue", label="val play_precision")
    ax1.axhline(0.7, color="tab:green", ls=":", lw=1)
    ax1.text(ep[-1], 0.71, "Gate A (0.7)", ha="right", va="bottom", color="tab:green", fontsize=8)
    best = max(rows, key=lambda r: r["val_play_recall"])
    ax1.axvline(best["epoch"], color="k", ls="--", lw=0.8)
    ax1.text(best["epoch"] + 0.2, 0.05, f"best.pt (epoch {int(best['epoch'])})", fontsize=8)
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("score (0-1)")
    ax1.set_ylim(0, 1)
    ax2 = ax1.twinx()
    ax2.plot(ep, [r["val_psnr"] for r in rows], "^--", color="tab:gray", label="val PSNR (dB)")
    ax2.set_ylabel("PSNR (dB)")
    lines = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax1.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax1.legend(lines, labels, loc="lower right", fontsize=8)
    ax1.set_title("Final VAE training (stage4_weighted_full)")
    fig.tight_layout()
    fig.savefig(OUT / "vae_14_learning_curve.png", dpi=130)
    plt.close(fig)


def psnr_vs_play_recall() -> None:
    pilot = json.loads((ROOT / "outputs/figures/diagnose/report.json").read_text())["gate_a"]
    final = json.loads((ROOT / "outputs/figures/diagnose_stage4/report.json").read_text())["gate_a"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    names = ["pilot (rejected)", "final"]
    colors = ["tab:red", "tab:green"]
    axes[0].bar(names, [pilot["psnr"], final["psnr"]], color=colors)
    axes[0].set_title("PSNR (old score)")
    axes[0].set_ylabel("dB")
    axes[1].bar(names, [pilot["play_recall"], final["play_recall"]], color=colors)
    axes[1].set_title("play_recall (new score)")
    axes[1].set_ylim(0, 1)
    for ax, key in zip(axes, ("psnr", "play_recall")):
        for i, v in enumerate((pilot[key], final[key])):
            ax.text(i, v, f"{v:.2f}" if key == "psnr" else f"{v:.3f}", ha="center", va="bottom")
    fig.suptitle("Same PSNR, completely different models")
    fig.tight_layout()
    fig.savefig(OUT / "vae_15_psnr_vs_play_recall.png", dpi=130)
    plt.close(fig)


def diffusion_training_gif(run: str = "diff1", every: int = 4, scale: float = 0.6) -> None:
    """The val dream grid after each check, so you can watch the model learn."""
    from PIL import Image, ImageDraw

    paths = sorted((ROOT / "runs/diffusion" / run / "grids").glob("epoch_*.png"))
    if not paths:
        print(f"missing: runs/diffusion/{run}/grids")
        return
    keep = paths[:4] + paths[4::every]
    frames = []
    for p in keep:
        im = Image.open(p).convert("RGB")
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.NEAREST)
        canvas = Image.new("RGB", (im.width, im.height + 24), (18, 18, 18))
        canvas.paste(im, (0, 24))
        ep = int(p.stem.split("_")[1])
        ImageDraw.Draw(canvas).text((6, 5), f"after {ep * 2000:,} updates (check {ep})   rows: real | dream | overlay",
                                    fill=(255, 220, 120))
        frames.append(canvas)
    durations = [700] * (len(frames) - 1) + [2500]
    frames[0].save(OUT / "diff_07_training_progress.gif", save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=True)


def diffusion_learning_curve(run: str = "diff1") -> None:
    p = ROOT / "runs/diffusion" / run / "log.csv"
    if not p.is_file():
        print(f"missing: {p}")
        return
    rows = read_log(p)
    ep = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(ep, [r["val_loss"] for r in rows], "o-", ms=3, label="val denoising loss")
    axes[0].plot(ep, [r["train_loss"] for r in rows], "-", color="gray", alpha=0.6, label="train loss")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("check (2,000 updates each)")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Denoising loss")
    for h, c in ((1, "tab:green"), (8, "tab:orange"), (32, "tab:red")):
        axes[1].plot(ep, [r[f"val_play_recall_h{h}"] for r in rows], "-", color=c, label=f"recall, {h} step(s)")
        axes[1].plot(ep, [r[f"val_play_precision_h{h}"] for r in rows], "--", color=c, label=f"precision, {h} step(s)")
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("check (2,000 updates each)")
    axes[1].legend(fontsize=7, ncol=2)
    axes[1].set_title("Dreams along the recorded buttons (val)")
    fig.suptitle(f"Diffusion training run {run}")
    fig.tight_layout()
    fig.savefig(OUT / "diff_08_learning_curve.png", dpi=120)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for dst, src in COPIES.items():
        src_p = ROOT / src
        if src_p.is_file():
            shutil.copy2(src_p, OUT / dst)
        else:
            print(f"missing: {src}")
    learning_curve()
    psnr_vs_play_recall()
    diffusion_training_gif()
    diffusion_learning_curve()
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
