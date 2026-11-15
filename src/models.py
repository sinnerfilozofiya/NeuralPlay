"""Visual encoder/decoder and (later) action-conditioned recurrent dynamics.

World Models-style stack: convolutional VAE for frames, then GRU/LSTM dynamics.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvVAE(nn.Module):
    """Small conv VAE for 1x64x64 DemonAttack frames, latent_dim=128."""

    def __init__(self, latent_dim: int = 128, in_channels: int = 1):
        super().__init__()
        self.latent_dim = latent_dim
        self.in_channels = in_channels

        # 1x64x64 -> 32x32 -> 16x16 -> 8x8 -> 4x4
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, stride=2, padding=1),  # 32x32
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  # 16x16
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),  # 8x8
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),  # 4x4
            nn.ReLU(inplace=True),
        )
        self.flatten_dim = 256 * 4 * 4
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)
        # Start with posterior std ~0.05. With the default std ~1 the latent is pure noise at
        # init, the decoder learns to ignore it and draws the average frame (posterior collapse).
        nn.init.constant_(self.fc_logvar.bias, -6.0)

        self.fc_decode = nn.Linear(latent_dim, self.flatten_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # 8x8
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),  # 16x16
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),  # 32x32
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, in_channels, 4, stride=2, padding=1),  # 64x64
            nn.Sigmoid(),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        # PyTorch's default init shrinks the signal ~2x per ReLU layer. DemonAttack frames differ
        # only in a few sprite pixels, so by fc_mu the frames are indistinguishable (Stage 3 log).
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        for fc in (self.fc_mu, self.fc_decode):
            nn.init.kaiming_normal_(fc.weight, nonlinearity="linear")
            nn.init.zeros_(fc.bias)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        h = h.flatten(1)
        # Without a clamp, exp(logvar) can overflow when beta is ~0 and nothing restrains it.
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10.0, 10.0)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_decode(z).view(-1, 256, 4, 4)
        return self.decoder(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    def encode_mu(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic latent for evaluation / later dynamics."""
        mu, _ = self.encode(x)
        return mu


def vae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 0.001,
    loss_type: str = "mse",
    fg_weight: float = 10.0,
    fg_thresh: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Reconstruction + β-weighted KL to N(0,I).

    loss_type "mse": plain per-pixel MSE.
    loss_type "weighted": MSE where pixels bright in the target count fg_weight times more,
    so the few foreground pixels are not drowned out by the black background.
    """
    if loss_type == "mse":
        recon_loss = F.mse_loss(recon, target, reduction="mean")
    elif loss_type == "weighted":
        w = 1.0 + (fg_weight - 1.0) * (target > fg_thresh).float()
        recon_loss = (w * (recon - target) ** 2).sum() / w.sum()
    else:
        raise ValueError(f"unknown loss_type {loss_type!r}")
    # KL per batch element, then mean
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    loss = recon_loss + beta * kl
    stats = {
        "loss": float(loss.detach()),
        "recon": float(recon_loss.detach()),
        "kl": float(kl.detach()),
    }
    return loss, stats


class DynamicsGRU(nn.Module):
    """Action-conditioned GRU: (z_t, a_t, h_t) -> z_{t+1}."""

    def __init__(
        self,
        latent_dim: int = 128,
        n_actions: int = 6,
        action_emb_dim: int = 32,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.action_emb = nn.Embedding(n_actions, action_emb_dim)
        self.gru = nn.GRU(
            input_size=latent_dim + action_emb_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, latent_dim),
        )

    def step(
        self,
        z: torch.Tensor,
        action: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One transition. z: [B,D], action: [B] long, hidden: [1,B,H] or None."""
        a = self.action_emb(action)
        inp = torch.cat([z, a], dim=-1).unsqueeze(1)  # [B,1,D+A]
        out, hidden = self.gru(inp, hidden)
        z_next = self.head(out.squeeze(1))
        return z_next, hidden

    def forward_teacher_forcing(
        self,
        z_seq: torch.Tensor,
        a_seq: torch.Tensor,
    ) -> torch.Tensor:
        """
        z_seq: [B,T,D] true latents
        a_seq: [B,T] actions a_0..a_{T-1} (a_t takes z_t -> z_{t+1})
        returns pred z_1..z_{T-1} as [B,T-1,D]
        """
        b, t, d = z_seq.shape
        hidden = None
        preds = []
        for i in range(t - 1):
            z_next, hidden = self.step(z_seq[:, i], a_seq[:, i], hidden)
            preds.append(z_next)
        return torch.stack(preds, dim=1)

    def forward_rollout(
        self,
        z0: torch.Tensor,
        a_seq: torch.Tensor,
        steps: int,
    ) -> torch.Tensor:
        """
        Open-loop from z0 using actions a_seq[:, 0:steps].
        a_seq: [B, >=steps]
        returns predicted latents [B, steps, D] for z_1..z_steps
        """
        z = z0
        hidden = None
        preds = []
        for i in range(steps):
            z, hidden = self.step(z, a_seq[:, i], hidden)
            preds.append(z)
        return torch.stack(preds, dim=1)


class MDNDynamicsGRU(nn.Module):
    """World Models MDN-RNN: (z_t, a_t, h_t) -> a mixture of Gaussians over z_{t+1}.

    Each latent dim gets its own K-component mixture (weights, means, spreads). Imagination
    samples one future from it instead of predicting the average of all possible futures.
    temperature scales randomness: 0 = always the most likely component's mean.
    """

    LOGSIG_MIN, LOGSIG_MAX = -5.0, 2.0

    def __init__(
        self,
        latent_dim: int = 128,
        n_actions: int = 6,
        action_emb_dim: int = 32,
        hidden_dim: int = 256,
        n_mix: int = 5,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.n_mix = n_mix
        self.temperature = 1.0
        self.action_emb = nn.Embedding(n_actions, action_emb_dim)
        self.gru = nn.GRU(input_size=latent_dim + action_emb_dim, hidden_size=hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3 * latent_dim * n_mix),
        )

    def _params(self, out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """GRU output [..., H] -> log_pi, mu, log_sigma, each [..., D, K]."""
        p = self.head(out).view(*out.shape[:-1], self.latent_dim, 3, self.n_mix)
        log_pi = torch.log_softmax(p[..., 0, :], dim=-1)
        log_sig = p[..., 2, :].clamp(self.LOGSIG_MIN, self.LOGSIG_MAX)
        return log_pi, p[..., 1, :], log_sig

    def mixture_teacher_forcing(self, z_seq: torch.Tensor, a_seq: torch.Tensor):
        """Real z_0..z_{T-2} in; mixture parameters for z_1..z_{T-1}, each [B,T-1,D,K]."""
        inp = torch.cat([z_seq[:, :-1], self.action_emb(a_seq[:, :-1])], dim=-1)
        out, _ = self.gru(inp)
        return self._params(out)

    def free_running_nll(self, z_seq: torch.Tensor, a_seq: torch.Tensor, steps: int) -> torch.Tensor:
        """Imagine from z_0 feeding back its own samples; NLL of the real z_1..z_steps along the way.

        Teacher forcing alone never shows the model its own outputs, so long rollouts drift."""
        z, hidden, total = z_seq[:, 0], None, 0.0
        for i in range(steps):
            inp = torch.cat([z, self.action_emb(a_seq[:, i])], dim=-1).unsqueeze(1)
            out, hidden = self.gru(inp, hidden)
            params = self._params(out.squeeze(1))
            total = total + mdn_nll(*params, z_seq[:, i + 1])
            z = self.sample(*params, 1.0).detach()
        return total / steps

    def sample(self, log_pi, mu, log_sig, temperature: float) -> torch.Tensor:
        if temperature <= 0:
            k = log_pi.argmax(dim=-1, keepdim=True)
            return mu.gather(-1, k).squeeze(-1)
        k = torch.distributions.Categorical(logits=log_pi / temperature).sample().unsqueeze(-1)
        m, s = mu.gather(-1, k).squeeze(-1), log_sig.gather(-1, k).squeeze(-1).exp()
        return m + s * (temperature ** 0.5) * torch.randn_like(m)

    def step(self, z, action, hidden=None):
        """One imagined transition, sampled at self.temperature. Same interface as DynamicsGRU.step."""
        inp = torch.cat([z, self.action_emb(action)], dim=-1).unsqueeze(1)
        out, hidden = self.gru(inp, hidden)
        return self.sample(*self._params(out.squeeze(1)), self.temperature), hidden

    def forward_rollout(self, z0, a_seq, steps: int) -> torch.Tensor:
        z, hidden, preds = z0, None, []
        for i in range(steps):
            z, hidden = self.step(z, a_seq[:, i], hidden)
            preds.append(z)
        return torch.stack(preds, dim=1)


def mdn_nll(log_pi, mu, log_sig, target: torch.Tensor) -> torch.Tensor:
    """Mean negative log-likelihood per latent dim of target [..., D] under the mixtures [..., D, K]."""
    t = target.unsqueeze(-1)
    log_n = -0.5 * ((t - mu) / log_sig.exp()) ** 2 - log_sig - 0.5 * math.log(2 * math.pi)
    return -torch.logsumexp(log_pi + log_n, dim=-1).mean()


def load_dynamics(checkpoint: Path | str, device: torch.device, temperature: float | None = None) -> nn.Module:
    """Build the right dynamics model (plain GRU or MDN) from a checkpoint, in eval mode."""
    from pathlib import Path as _Path

    ck = torch.load(_Path(checkpoint), map_location=device, weights_only=False)
    kw = dict(latent_dim=int(ck.get("latent_dim", 128)), n_actions=int(ck.get("n_actions", 6)),
              hidden_dim=int(ck.get("hidden_dim", 256)))
    if ck.get("model_type", "gru") == "mdn":
        model = MDNDynamicsGRU(n_mix=int(ck["n_mix"]), **kw)
    else:
        model = DynamicsGRU(**kw)
    model.load_state_dict(ck["model"])
    if temperature is not None and isinstance(model, MDNDynamicsGRU):
        model.temperature = temperature
    return model.to(device).eval()


def load_frozen_vae(checkpoint: Path | str, device: torch.device) -> ConvVAE:
    """Load ConvVAE weights and freeze all parameters."""
    from pathlib import Path as _Path

    ckpt = torch.load(_Path(checkpoint), map_location=device, weights_only=False)
    latent_dim = int(ckpt.get("latent_dim", 128))
    in_channels = int(ckpt.get("in_channels", 1))
    model = ConvVAE(latent_dim=latent_dim, in_channels=in_channels).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
