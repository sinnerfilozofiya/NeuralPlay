"""Foreground-aware reconstruction metrics for DemonAttack.

Frames are mostly black, so whole-frame MSE/PSNR reward a model that draws
nothing. These metrics only look at bright pixels. The "play" variants also
drop the HUD (score above, ground bar and lives below), which sits in every
frame and would otherwise dominate the foreground (see scripts/check_data.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

FG_THRESH = 0.1


def load_hud_mask(path: Path | str, device: torch.device | str = "cpu") -> torch.Tensor:
    """bool [H,W]; True on HUD rows outside the play area."""
    return torch.from_numpy(np.load(path)).to(device)


class FgCounter:
    """Accumulates pixel counts over batches; ratios are computed once at the end."""

    KEYS = (
        "tp", "real", "pred", "sqerr", "pixels", "all_sqerr",
        "play_recall_sum", "play_precision_sum", "play_frames", "play_pred_frames",
    )

    def __init__(self, hud_mask: torch.Tensor | None = None, thresh: float = FG_THRESH):
        self.hud_mask = hud_mask
        self.thresh = thresh
        self.c = {k: 0.0 for k in self.KEYS}

    @torch.no_grad()
    def update(self, recon: torch.Tensor, target: torch.Tensor) -> None:
        real = target > self.thresh
        pred = recon > self.thresh
        err = (recon - target) ** 2
        self.c["tp"] += float((real & pred).sum())
        self.c["real"] += float(real.sum())
        self.c["pred"] += float(pred.sum())
        self.c["sqerr"] += float(err[real].sum())
        self.c["pixels"] += float(target.numel())
        self.c["all_sqerr"] += float(err.sum())
        if self.hud_mask is not None:
            # Per-frame averages: pooling pixels lets rare full-screen flash frames dominate.
            play = ~self.hud_mask.to(target.device).expand_as(target)
            dims = tuple(range(1, target.dim()))
            tp = (real & pred & play).sum(dims).float()
            n_real = (real & play).sum(dims).float()
            n_pred = (pred & play).sum(dims).float()
            has_real = n_real > 0
            has_pred = n_pred > 0
            self.c["play_recall_sum"] += float((tp[has_real] / n_real[has_real]).sum())
            self.c["play_frames"] += float(has_real.sum())
            self.c["play_precision_sum"] += float((tp[has_pred] / n_pred[has_pred]).sum())
            self.c["play_pred_frames"] += float(has_pred.sum())

    def result(self) -> dict[str, float]:
        c = self.c
        mse = c["all_sqerr"] / max(c["pixels"], 1)
        out = {
            "fg_recall": c["tp"] / max(c["real"], 1),
            "fg_precision": c["tp"] / max(c["pred"], 1),
            "fg_mse": c["sqerr"] / max(c["real"], 1),
            "mse": mse,
            "psnr": float(10 * np.log10(1.0 / max(mse, 1e-12))),
        }
        if self.hud_mask is not None:
            out["play_recall"] = c["play_recall_sum"] / max(c["play_frames"], 1)
            out["play_precision"] = c["play_precision_sum"] / max(c["play_pred_frames"], 1)
        return out


def fg_metrics(
    recon: torch.Tensor,
    target: torch.Tensor,
    hud_mask: torch.Tensor | None = None,
    thresh: float = FG_THRESH,
) -> dict[str, float]:
    counter = FgCounter(hud_mask, thresh)
    counter.update(recon, target)
    return counter.result()


SHIP_ROWS = slice(53, 57)  # the player's ship sits just above the ground bar (rows 57-58)


def ship_x(frames_u8: np.ndarray, max_cols: int = 8) -> np.ndarray:
    """uint8 [..., 64, 64] -> column centroid of the player's ship [...]; NaN if not found cleanly.

    The ship is ~3-6 columns wide; wider means a flash, an explosion, bullets in the band,
    or (for model outputs) heavy blur.
    """
    band = frames_u8[..., SHIP_ROWS, :] > int(FG_THRESH * 255)
    cols = band.any(axis=-2)
    count = cols.sum(axis=-1)
    x = (cols * np.arange(frames_u8.shape[-1])).sum(axis=-1) / np.maximum(count, 1)
    return np.where((count >= 2) & (count <= max_cols), x, np.nan)


def psnr(recon: torch.Tensor, target: torch.Tensor) -> float:
    """Peak signal-to-noise ratio for frames in [0, 1]. Higher is closer to the real pixels."""
    mse = float(((recon - target) ** 2).mean())
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def ssim(recon: torch.Tensor, target: torch.Tensor) -> float:
    """Structural similarity for frames in [0, 1], shape [N,1,H,W] or [N,H,W]. Mean over the batch.

    Plain 7×7 average windows (no extra packages). 1 = identical structure; 0 = unrelated.
    """
    if recon.dim() == 3:
        recon, target = recon.unsqueeze(1), target.unsqueeze(1)
    c1, c2 = 0.01**2, 0.03**2
    w = torch.ones(1, 1, 7, 7, device=recon.device, dtype=recon.dtype) / 49
    pad = 3
    mu_x = torch.nn.functional.conv2d(recon, w, padding=pad)
    mu_y = torch.nn.functional.conv2d(target, w, padding=pad)
    sig_x = torch.nn.functional.conv2d(recon * recon, w, padding=pad) - mu_x * mu_x
    sig_y = torch.nn.functional.conv2d(target * target, w, padding=pad) - mu_y * mu_y
    sig_xy = torch.nn.functional.conv2d(recon * target, w, padding=pad) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)
    return float((num / den).mean())


def error_overlay(recon: np.ndarray, target: np.ndarray, thresh: float = FG_THRESH) -> np.ndarray:
    """RGB uint8 [H,W,3]: green = drawn correctly, red = missed, blue = drawn but not real."""
    real = target > thresh
    pred = recon > thresh
    out = np.zeros(target.shape + (3,), dtype=np.uint8)
    out[real & pred] = (60, 220, 60)
    out[real & ~pred] = (230, 50, 50)
    out[~real & pred] = (70, 110, 255)
    return out
