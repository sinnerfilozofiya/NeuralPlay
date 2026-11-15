"""One play interface for every imagination we have built.

  world = load_world(checkpoint, device)
  world.reset(frames_u8 [B, 4, H, W], actions [B, 4])   # the last 4 real frames and their buttons
  frame_u8 = world.step(action [B])                      # press a button, get the next screen [B, H, W]

Latent models (chapter 3: VAE + GRU/MDN) only look at the newest real frame.
The diffusion model (chapter 3b) looks at all 4.
"""

from __future__ import annotations

from pathlib import Path

import torch

from src.diffusion import DiffusionImagination, load_diffusion
from src.models import load_dynamics, load_frozen_vae

N_START_FRAMES = 4


class LatentWorld:
    """VAE eyes + GRU/MDN imagination behind the shared interface."""

    def __init__(self, checkpoint: Path, device: torch.device, temperature: float | None = None):
        ck = torch.load(checkpoint, map_location=device, weights_only=False)
        self.vae = load_frozen_vae(Path(ck["vae_checkpoint"]), device)
        self.dyn = load_dynamics(checkpoint, device, temperature=temperature)
        self.z = self.hidden = None

    @torch.no_grad()
    def reset(self, frames_u8: torch.Tensor, actions: torch.Tensor) -> None:
        self.z = self.vae.encode_mu(frames_u8[:, -1:].float().div(255))
        self.hidden = None

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> torch.Tensor:
        self.z, self.hidden = self.dyn.step(self.z, action, self.hidden)
        return (self.vae.decode(self.z)[:, 0].clamp(0, 1) * 255).round().byte()


class DiffusionWorld(DiffusionImagination):
    def __init__(self, checkpoint: Path, device: torch.device):
        super().__init__(load_diffusion(checkpoint, device))


def load_world(checkpoint: Path | str, device: torch.device, temperature: float | None = None):
    checkpoint = Path(checkpoint)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if ck.get("model_type") == "diffusion":
        return DiffusionWorld(checkpoint, device)
    return LatentWorld(checkpoint, device, temperature)
