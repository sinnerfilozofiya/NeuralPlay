"""Diffusion world model: draw the next frame from noise, guided by the last frames and buttons.

Follows DIAMOND (Alonso et al., NeurIPS 2024) and the EDM recipe (Karras et al., NeurIPS 2022),
written from scratch for this project:

  - a U-Net looks at a noisy next frame, the last `n_context` real/imagined frames (as extra
    input channels), the noise level and the buttons, and predicts the clean next frame
  - training: take a real next frame, add a random amount of noise, ask for the clean frame back
  - imagination: start from pure noise and clean it in a few steps (3 is enough for Atari)
  - optional context noise (GameNGen): during training, also blur the remembered screens a little,
    so the model learns to keep drawing from slightly wrong memories (what happens in long play)

Frames are in [-1, 1], shape [B, C, H, W]; contexts are [B, n_context, C, H, W].
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DiffusionConfig:
    img_channels: int = 1
    img_size: int = 64
    n_context: int = 4
    n_actions: int = 6
    cond_dim: int = 256
    channels: list[int] = field(default_factory=lambda: [64, 64, 64, 64])
    blocks_per_level: int = 2
    sigma_data: float = 0.5
    sigma_offset_noise: float = 0.3
    # training noise levels: log-normal, as in DIAMOND
    train_sigma_loc: float = -0.4
    train_sigma_scale: float = 1.2
    train_sigma_min: float = 2e-3
    train_sigma_max: float = 20.0
    # GameNGen-style: std of Gaussian added to context frames during training (0 = off).
    # Frames live in [-1, 1]; 0.1 is a small but visible smudge — enough to practise on
    # imperfect memories without hiding the real content.
    context_noise: float = 0.0
    # sampling schedule
    sample_steps: int = 3
    sample_sigma_min: float = 2e-3
    sample_sigma_max: float = 5.0
    sample_rho: float = 7.0


class AdaGroupNorm(nn.Module):
    """GroupNorm whose scale and shift come from the conditioning vector (noise level + buttons)."""

    def __init__(self, channels: int, cond_dim: int, groups: int = 32):
        super().__init__()
        self.norm = nn.GroupNorm(min(groups, channels), channels, affine=False)
        self.proj = nn.Linear(cond_dim, 2 * channels)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.proj(cond)[:, :, None, None].chunk(2, dim=1)
        return self.norm(x) * (1 + scale) + shift


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, cond_dim: int):
        super().__init__()
        self.norm1 = AdaGroupNorm(c_in, cond_dim)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.norm2 = AdaGroupNorm(c_out, cond_dim)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x, cond)))
        h = self.conv2(F.silu(self.norm2(h, cond)))
        return self.skip(x) + h


class UNet(nn.Module):
    """Plain conv U-Net, 64 -> 32 -> 16 -> 8 and back, every block conditioned on noise + buttons."""

    def __init__(self, cfg: DiffusionConfig):
        super().__init__()
        ch, cd, nb = cfg.channels, cfg.cond_dim, cfg.blocks_per_level
        self.noise_emb = nn.Sequential(nn.Linear(cd, cd), nn.SiLU(), nn.Linear(cd, cd))
        self.act_emb = nn.Embedding(cfg.n_actions, cd // cfg.n_context)
        self.cond_mlp = nn.Sequential(nn.Linear(cd + (cd // cfg.n_context) * cfg.n_context, cd), nn.SiLU(),
                                      nn.Linear(cd, cd))
        self.cond_dim = cd
        self.conv_in = nn.Conv2d(cfg.img_channels * (cfg.n_context + 1), ch[0], 3, padding=1)

        self.down = nn.ModuleList()
        self.downsample = nn.ModuleList()
        skips, c = [], ch[0]
        for i, c_out in enumerate(ch):
            blocks = nn.ModuleList()
            for _ in range(nb):
                blocks.append(ResBlock(c, c_out, cd))
                c = c_out
                skips.append(c)
            self.down.append(blocks)
            self.downsample.append(nn.Conv2d(c, c, 3, stride=2, padding=1) if i < len(ch) - 1 else nn.Identity())
        self.mid = nn.ModuleList([ResBlock(c, c, cd), ResBlock(c, c, cd)])
        self.up = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for i, c_out in reversed(list(enumerate(ch))):
            blocks = nn.ModuleList()
            for _ in range(nb):
                blocks.append(ResBlock(c + skips.pop(), c_out, cd))
                c = c_out
            self.up.append(blocks)
            self.upsample.append(nn.Upsample(scale_factor=2, mode="nearest") if i > 0 else nn.Identity())
        self.norm_out = nn.GroupNorm(min(32, c), c)
        self.conv_out = nn.Conv2d(c, cfg.img_channels, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def _fourier(self, c_noise: torch.Tensor) -> torch.Tensor:
        half = self.cond_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=c_noise.device) / half)
        ang = c_noise[:, None] * freqs[None] * 1000
        return torch.cat([ang.cos(), ang.sin()], dim=1)

    def forward(self, x_noisy, c_noise, context, actions):
        """x_noisy [B,C,H,W], c_noise [B], context [B,T,C,H,W], actions [B,T] -> [B,C,H,W]."""
        cond = torch.cat([self.noise_emb(self._fourier(c_noise)), self.act_emb(actions).flatten(1)], dim=1)
        cond = self.cond_mlp(cond)
        h = self.conv_in(torch.cat([x_noisy, context.flatten(1, 2)], dim=1))
        skips = []
        for blocks, down in zip(self.down, self.downsample):
            for b in blocks:
                h = b(h, cond)
                skips.append(h)
            h = down(h)
        for b in self.mid:
            h = b(h, cond)
        for blocks, up in zip(self.up, self.upsample):
            for b in blocks:
                h = b(torch.cat([h, skips.pop()], dim=1), cond)
            h = up(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class DiffusionWorldModel(nn.Module):
    """EDM denoiser around the U-Net, plus training loss and the imagination sampler."""

    def __init__(self, cfg: DiffusionConfig):
        super().__init__()
        self.cfg = cfg
        self.net = UNet(cfg)

    def _scalings(self, sigma: torch.Tensor):
        """EDM scalings for the total noise: per-pixel sigma plus the whole-frame offset noise."""
        sd = self.cfg.sigma_data
        sigma = (sigma**2 + self.cfg.sigma_offset_noise**2).sqrt()
        c_skip = sd**2 / (sigma**2 + sd**2)
        c_out = sigma * c_skip.sqrt()
        c_in = 1 / (sigma**2 + sd**2).sqrt()
        c_noise = sigma.log() / 4
        return c_skip, c_out, c_in, c_noise

    def _predict(self, x_noisy, sigma, context, actions):
        c_skip, c_out, c_in, c_noise = (s.view(-1, 1, 1, 1) if i < 3 else s for i, s in enumerate(self._scalings(sigma)))
        out = self.net(c_in * x_noisy, c_noise, context / self.cfg.sigma_data, actions)
        return out, c_skip, c_out

    def denoise(self, x_noisy, sigma, context, actions) -> torch.Tensor:
        """Best guess of the clean next frame, snapped to the 256 grey levels. sigma: [B]."""
        out, c_skip, c_out = self._predict(x_noisy, sigma, context, actions)
        d = (c_skip * x_noisy + c_out * out).clamp(-1, 1)
        return d.add(1).mul(127.5).round().div(127.5).sub(1)

    def corrupt_context(self, context: torch.Tensor) -> torch.Tensor:
        """Blur the remembered screens a little (training only). Sampling leaves them alone."""
        if self.cfg.context_noise <= 0:
            return context
        return (context + self.cfg.context_noise * torch.randn_like(context)).clamp(-1, 1)

    def loss(self, target, context, actions) -> torch.Tensor:
        """Add random noise to the real next frame and score how well the network removes it."""
        cfg, b = self.cfg, target.size(0)
        sigma = (torch.randn(b, device=target.device) * cfg.train_sigma_scale + cfg.train_sigma_loc).exp()
        sigma = sigma.clamp(cfg.train_sigma_min, cfg.train_sigma_max)
        offset = cfg.sigma_offset_noise * torch.randn(b, target.size(1), 1, 1, device=target.device)
        x_noisy = target + offset + torch.randn_like(target) * sigma.view(-1, 1, 1, 1)
        pred, c_skip, c_out = self._predict(x_noisy, sigma, self.corrupt_context(context), actions)
        return F.mse_loss(pred, (target - c_skip * x_noisy) / c_out)

    def sigmas(self, device) -> torch.Tensor:
        cfg = self.cfg
        lo, hi, r = cfg.sample_sigma_min ** (1 / cfg.sample_rho), cfg.sample_sigma_max ** (1 / cfg.sample_rho), cfg.sample_rho
        ramp = torch.linspace(0, 1, cfg.sample_steps, device=device)
        s = (hi + ramp * (lo - hi)) ** r
        return torch.cat([s, s.new_zeros(1)])

    @torch.no_grad()
    def sample(self, context, actions, steps: int | None = None) -> torch.Tensor:
        """Imagine the next frame: start from unit noise (as DIAMOND), clean it with Euler steps. Returns [-1, 1]."""
        if steps is not None and steps != self.cfg.sample_steps:
            old, self.cfg.sample_steps = self.cfg.sample_steps, steps
            sig = self.sigmas(context.device)
            self.cfg.sample_steps = old
        else:
            sig = self.sigmas(context.device)
        b = context.size(0)
        x = torch.randn(b, *context.shape[2:], device=context.device)
        for s, s_next in zip(sig[:-1], sig[1:]):
            denoised = self.denoise(x, s.expand(b), context, actions)
            x = x + (x - denoised) / s * (s_next - s)
        return x.clamp(-1, 1)


class DiffusionImagination:
    """Same play interface as the latent models: start from real frames, then step with buttons."""

    def __init__(self, model: DiffusionWorldModel):
        self.model = model
        self.context: torch.Tensor | None = None
        self.actions: torch.Tensor | None = None

    def reset(self, frames_u8: torch.Tensor, actions: torch.Tensor) -> None:
        """frames_u8 [B, n_context, H, W] uint8 (grayscale), actions [B, n_context] (the last one is replaced)."""
        self.context = frames_u8.float().div(127.5).sub(1).unsqueeze(2)
        self.actions = actions.clone().long()

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> torch.Tensor:
        """Press `action` [B]; returns the imagined next frame as uint8 [B, H, W]."""
        self.actions[:, -1] = action
        nxt = self.model.sample(self.context, self.actions)
        self.context = torch.cat([self.context[:, 1:], nxt.unsqueeze(1)], dim=1)
        self.actions = torch.cat([self.actions[:, 1:], self.actions[:, -1:]], dim=1)
        return nxt[:, 0].add(1).mul(127.5).round().clamp(0, 255).byte()


def save_diffusion(path: Path, model: DiffusionWorldModel, **extra) -> None:
    torch.save({"model_type": "diffusion", "config": asdict(model.cfg), "model": model.state_dict(), **extra}, path)


def load_diffusion(path: Path | str, device: torch.device) -> DiffusionWorldModel:
    ck = torch.load(Path(path), map_location=device, weights_only=False)
    model = DiffusionWorldModel(DiffusionConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()
