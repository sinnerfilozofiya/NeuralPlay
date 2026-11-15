#!/usr/bin/env python3
"""Reference only: run DIAMOND's published DemonAttack world model through our long-play test.

DIAMOND (Alonso et al., NeurIPS 2024) is a diffusion world model: it draws the next 64x64 colour
frame from noise, conditioned on the last 4 frames and actions. This is NOT our model; it shows
what "sharp" looks like on this game, scored with the same scripted player and health metrics
as scripts/autoplay.py.

Needs the DIAMOND code in external/diamond (git clone https://github.com/eloialonso/diamond).
The start context comes from the real game (ALE): a short scripted warm-up so demons are on screen.

  .venv/bin/python scripts/diamond_reference.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "diamond" / "src"))

from scripts.autoplay import FPS, health, per_second, scripted_actions  # noqa: E402
from src.dataset import ACTION_HINTS  # noqa: E402


def to_gray_u8(x: torch.Tensor) -> np.ndarray:
    """DIAMOND frames [..., 3, H, W] in [-1, 1] -> grayscale uint8 [..., H, W] (same weights as PIL 'L')."""
    rgb = x.add(1).div(2).clamp(0, 1)
    gray = 0.299 * rgb[..., 0, :, :] + 0.587 * rgb[..., 1, :, :] + 0.114 * rgb[..., 2, :, :]
    return (gray * 255).round().byte().cpu().numpy()


def to_rgb_u8(x: torch.Tensor) -> np.ndarray:
    return (x.add(1).div(2).clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--games", type=int, default=16)
    p.add_argument("--warmup", type=int, default=60, help="Real-game steps before the dream starts")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import gymnasium
    from huggingface_hub import hf_hub_download
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    import types

    import ale_py

    sys.modules.setdefault("wandb", types.ModuleType("wandb"))  # only used by DIAMOND's training loop
    from agent import Agent
    from envs.atari_preprocessing import AtariPreprocessing
    from models.diffusion import DiffusionSampler, DiffusionSamplerConfig

    gymnasium.register_envs(ale_py)
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt = Path(hf_hub_download("eloialonso/diamond", "atari_100k/models/DemonAttack.pt"))
    cfg = OmegaConf.create({
        "agent": OmegaConf.load(hf_hub_download("eloialonso/diamond", "atari_100k/config/agent/default.yaml")),
        "env": OmegaConf.load(hf_hub_download("eloialonso/diamond", "atari_100k/config/env/atari.yaml")),
    })
    cfg.env.train.id = cfg.env.test.id = "DemonAttackNoFrameskip-v4"
    cfg_agent = cfg.agent
    size = int(cfg.env.train.size)

    def make_env():
        env = gymnasium.make("DemonAttackNoFrameskip-v4", full_action_space=False, frameskip=1,
                             render_mode="rgb_array")
        return AtariPreprocessing(env=env, noop_max=30, frame_skip=4, screen_size=size)

    env = make_env()
    meanings = env.unwrapped.get_action_meanings()
    assert meanings == [ACTION_HINTS[i] for i in range(6)], meanings

    agent = Agent(instantiate(cfg_agent, num_actions=len(meanings))).to(device).eval()
    agent.load(ckpt)
    n_cond = int(cfg_agent.denoiser.inner_model.num_steps_conditioning)
    sampler = DiffusionSampler(agent.denoiser, DiffusionSamplerConfig(num_steps_denoising=3))
    n_params = sum(p.numel() for p in agent.denoiser.parameters())
    print(f"DIAMOND DemonAttack denoiser: {n_params:,} params, {size}x{size} RGB, {n_cond} context frames")

    rng = np.random.default_rng(args.seed)
    n = args.seconds * FPS
    acts = np.stack([scripted_actions(rng, n) for _ in range(args.games)])

    ctx_obs, ctx_act, starts_rgb = [], [], []
    for g in range(args.games):
        obs, _ = env.reset(seed=args.seed + g)
        frames, actions = [obs], []
        warm = scripted_actions(rng, args.warmup)
        for a in warm:
            obs, _, term, trunc, _ = env.step(int(a))
            frames.append(obs)
            actions.append(int(a))
            if term or trunc:
                break
        o = torch.from_numpy(np.stack(frames[-n_cond:])).to(device).float().div(255).mul(2).sub(1)
        ctx_obs.append(o.permute(0, 3, 1, 2))
        ctx_act.append(torch.tensor(actions[-n_cond:], device=device))
        starts_rgb.append(frames[-1])
    obs_buf = torch.stack(ctx_obs)  # [G, n_cond, 3, H, W]
    act_buf = torch.stack(ctx_act)  # [G, n_cond]

    torch.manual_seed(args.seed)
    a_t = torch.from_numpy(acts).to(device)
    gray, rgb0 = [to_gray_u8(obs_buf[:, -1])], [to_rgb_u8(obs_buf[0, -1])]
    with torch.no_grad():
        for t in range(n):
            act_buf[:, -1] = a_t[:, t]
            nxt, _ = sampler.sample(obs_buf, act_buf)
            obs_buf = obs_buf.roll(-1, dims=1)
            act_buf = act_buf.roll(-1, dims=1)
            obs_buf[:, -1] = nxt
            gray.append(to_gray_u8(nxt))
            rgb0.append(to_rgb_u8(nxt[0]))
    frames = np.stack(gray, axis=1)  # [G, n+1, H, W]

    real = np.stack([to_gray_u8(torch.from_numpy(f).float().div(255).mul(2).sub(1).permute(2, 0, 1)) for f in starts_rgb])
    hr = health(real)
    refs = {"real_game_start_frames": {"enemy_px": float(hr["enemy_px"].mean()), "peak": float(hr["peak"].mean()),
                                       "ship_seen": float(np.isfinite(hr["ship_x"]).mean())}}
    h = health(frames.reshape(-1, size, size))
    enemy_px = h["enemy_px"].reshape(args.games, n + 1)[:, 1:]
    peak = h["peak"].reshape(args.games, n + 1)[:, 1:]
    xs = h["ship_x"].reshape(args.games, n + 1)
    dx = np.diff(xs, axis=1)
    want = np.where(np.isin(acts, (3, 5)), -1, np.where(np.isin(acts, (2, 4)), 1, 0))
    moved = np.isfinite(dx) & (np.abs(dx) > 0.25) & (want != 0)
    obeys = np.where(moved, np.sign(dx) == want, np.nan)
    ps = {
        "enemy_px": per_second(enemy_px, args.seconds),
        "peak": per_second(peak, args.seconds),
        "ship_seen": per_second(np.isfinite(xs[:, 1:]).astype(float), args.seconds),
        "ship_obeys": per_second(obeys, args.seconds),
    }
    print(f"DIAMOND DemonAttack ({args.games} games x {args.seconds} s, same scripted player)")
    print("  second       enemy px   peak  ship seen  ship obeys")
    r = refs["real_game_start_frames"]
    print(f"  real start   {r['enemy_px']:7.1f}  {r['peak']:5.0f}  {r['ship_seen']:9.0%}")
    for s in [0, 1, 2, 3, 5, 10, 20, args.seconds - 1]:
        if s < args.seconds:
            print(f"  {s + 1:>4d}s        {ps['enemy_px'][s]:7.1f}  {ps['peak'][s]:5.0f}  {ps['ship_seen'][s]:9.0%}  "
                  f"{ps['ship_obeys'][s]:10.0%}")

    out = ROOT / "outputs" / "figures" / "autoplay" / "diamond_reference"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps({"model": "DIAMOND atari_100k DemonAttack (reference)",
                                                 "games": args.games, "seconds": args.seconds,
                                                 "references": refs, "per_second": ps}, indent=2) + "\n")
    marks = [0, 1, 2, 5, 10, 20, args.seconds]
    cell = size * 3
    sheet = Image.new("RGB", (cell * len(marks), (cell + 16) * 4 + 16), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    for c, s in enumerate(marks):
        draw.text((c * cell + 4, 2), f"{s} s" if s else "real start", fill=(255, 255, 255))
    for r_ in range(min(4, args.games)):
        for c, s in enumerate(marks):
            im = Image.fromarray(frames[r_, min(s * FPS, n)]).resize((cell, cell), Image.NEAREST)
            sheet.paste(im.convert("RGB"), (c * cell, 16 + r_ * (cell + 16)))
    sheet.save(out / "sheet.png")
    gif = []
    for t, f in enumerate(rgb0):
        im = Image.fromarray(f).resize((256, 256), Image.NEAREST)
        ImageDraw.Draw(im).text((4, 4), f"{t / FPS:4.1f}s {ACTION_HINTS[int(acts[0, t - 1])] if t else 'start'}",
                                fill=(255, 220, 120))
        gif.append(im)
    gif[0].save(out / "play.gif", save_all=True, append_images=gif[1:], duration=1000 // FPS, loop=0)
    print(f"Wrote {out}/report.json, sheet.png, play.gif")


if __name__ == "__main__":
    main()
