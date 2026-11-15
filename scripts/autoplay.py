#!/usr/bin/env python3
"""Long-play test: a scripted player plays the imagined game, and we measure how it holds up.

The player holds buttons like a person: LEFT/RIGHT (mostly with FIRE) for 0.5-2 s at a time,
the same mix as the recorded games. One real start frame, then only the neural network, for
--seconds of play at 15 steps per second. Several start frames are played and averaged.
(The diffusion model starts from the last 4 real frames; latent models use only the newest.)

Health of the imagined world, per second of play. Two references: the real game, and the
VAE redraw of real frames (the sharpest the imagination can ever be with these eyes).
  enemy px   lit pixels above the ship row (demons, bullets). 0 means the world has emptied.
  peak       brightest pixel above the ship row (0-255). Real demons are bright; smudges are dim.
  ship seen  share of frames where a ship-sized blob is found on the ship row.
  ship obeys share of moving steps where the ship moved the way the held button says.

Writes outputs/figures/autoplay/<run>/{report.json, health.png, sheet.png, play.gif}.

  .venv/bin/python scripts/autoplay.py --dynamics runs/dynamics/d3_actions/best.pt
  .venv/bin/python scripts/autoplay.py --dynamics runs/diffusion/diff1/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import ACTION_HINTS  # noqa: E402
from src.metrics import ship_x  # noqa: E402
from src.models import load_frozen_vae  # noqa: E402
from src.world import N_START_FRAMES, load_world  # noqa: E402

FPS = 15
ENEMY_ROWS = slice(6, 51)  # play area above the ship row
LIT = 25  # uint8: "something is drawn here"


def scripted_actions(rng: np.random.Generator, n: int) -> np.ndarray:
    """Hold a direction for 0.5-2 s, mostly firing; roughly the recorded mix of LEFT/RIGHT(+FIRE)."""
    out, direction = [], int(rng.integers(2))
    while len(out) < n:
        hold = int(rng.integers(FPS // 2, 2 * FPS))
        fire = rng.random() < 0.75
        a = (5 if fire else 3) if direction == 0 else (4 if fire else 2)
        out += [a] * hold
        direction = 1 - direction
    return np.array(out[:n])


def health(frames: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame stats. frames: [T, 64, 64] uint8."""
    enemies = frames[:, ENEMY_ROWS]
    return {
        "enemy_px": (enemies > LIT).sum(axis=(1, 2)).astype(np.float64),
        "peak": enemies.max(axis=(1, 2)).astype(np.float64),
        "ship_x": ship_x(frames, max_cols=12),
    }


def per_second(x: np.ndarray, n_sec: int) -> list[float]:
    return [float(np.nanmean(x[..., s * FPS : (s + 1) * FPS])) for s in range(n_sec)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dynamics", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--games", type=int, default=16, help="How many start frames to play from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=None, help="MDN only: randomness (default: as trained)")
    p.add_argument("--tag", type=str, default="", help="Suffix for the output folder, e.g. _t0.5")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    device = torch.device(cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")
    vae_path = Path(cfg["visual"]["checkpoint"])
    vae = load_frozen_vae(vae_path if vae_path.is_absolute() else ROOT / vae_path, device)
    world = load_world(args.dynamics, device, temperature=args.temperature)
    torch.manual_seed(args.seed)

    val = np.load(ROOT / cfg["data"]["processed_dir"] / "val" / "frames.npy", mmap_mode="r")
    val_actions = np.load(ROOT / cfg["data"]["processed_dir"] / "val" / "actions.npy")
    rng = np.random.default_rng(args.seed)
    starts = np.linspace(0, len(val) - 1, args.games).astype(np.int64)
    n = args.seconds * FPS
    acts = np.stack([scripted_actions(rng, n) for _ in starts])

    real_frames = np.array(val[np.linspace(0, len(val) - 1, 256).astype(np.int64), 0])
    with torch.no_grad():
        xr = torch.from_numpy(real_frames).float().div(255).unsqueeze(1).to(device)
        vae_frames = (vae.decode(vae.encode_mu(xr))[:, 0].clamp(0, 1) * 255).byte().cpu().numpy()
    refs = {}
    for name, fr in (("real_game", real_frames), ("vae_redraw", vae_frames)):
        hh = health(fr)
        refs[name] = {"enemy_px": float(hh["enemy_px"].mean()), "peak": float(hh["peak"].mean()),
                      "ship_seen": float(np.isfinite(hh["ship_x"]).mean())}

    start_frames = np.asarray(val[starts, :N_START_FRAMES])
    world.reset(torch.from_numpy(start_frames).to(device),
                torch.from_numpy(val_actions[starts, :N_START_FRAMES]).to(device))
    frames = [start_frames[:, -1]]
    a_t = torch.from_numpy(acts).to(device)
    for t in range(n):
        frames.append(world.step(a_t[:, t]).cpu().numpy())
    frames = np.stack(frames, axis=1)  # [G, n+1, 64, 64]

    h = health(frames.reshape(-1, 64, 64))
    enemy_px = h["enemy_px"].reshape(len(starts), n + 1)[:, 1:]
    peak = h["peak"].reshape(len(starts), n + 1)[:, 1:]
    xs = h["ship_x"].reshape(len(starts), n + 1)
    dx = np.diff(xs, axis=1)
    want = np.where(np.isin(acts, (3, 5)), -1, np.where(np.isin(acts, (2, 4)), 1, 0))
    moved = np.isfinite(dx) & (np.abs(dx) > 0.25) & (want != 0)
    obeys = np.where(moved, np.sign(dx) == want, np.nan)

    report = {
        "dynamics": str(args.dynamics),
        "games": len(starts),
        "seconds": args.seconds,
        "references": refs,
        "per_second": {
            "enemy_px": per_second(enemy_px, args.seconds),
            "peak": per_second(peak, args.seconds),
            "ship_seen": per_second(np.isfinite(xs[:, 1:]).astype(float), args.seconds),
            "ship_obeys": per_second(obeys, args.seconds),
        },
    }
    ps = report["per_second"]
    print(f"Model: {args.dynamics}  ({len(starts)} games x {args.seconds} s, scripted player)")
    print("  second       enemy px   peak  ship seen  ship obeys")
    for name, r in refs.items():
        print(f"  {name:<11s}  {r['enemy_px']:7.1f}  {r['peak']:5.0f}  {r['ship_seen']:9.0%}")
    for s in [0, 1, 2, 3, 5, 10, 20, args.seconds - 1]:
        if s < args.seconds:
            print(f"  {s + 1:>4d}s        {ps['enemy_px'][s]:7.1f}  {ps['peak'][s]:5.0f}  {ps['ship_seen'][s]:9.0%}  "
                  f"{ps['ship_obeys'][s]:10.0%}")

    out = ROOT / "outputs" / "figures" / "autoplay" / (args.dynamics.parent.name + args.tag)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
    secs = np.arange(1, args.seconds + 1)
    for ax, key, title in (
        (axes[0], "enemy_px", "lit pixels above the ship (enemies)"),
        (axes[1], "peak", "brightest enemy-area pixel (sharpness)"),
        (axes[2], "ship_seen", "ship visible"),
        (axes[3], "ship_obeys", "ship moves as told"),
    ):
        ax.plot(secs, ps[key], "o-", label="imagined")
        ref = 1.0 if key == "ship_obeys" else refs["real_game"][key]
        ax.axhline(ref, color="green", ls="--", label="real game")
        if key != "ship_obeys":
            ax.axhline(refs["vae_redraw"][key], color="orange", ls=":", label="VAE redraw")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("seconds of play")
        ax.legend(fontsize=8)
    fig.suptitle(f"Long-play health: {args.dynamics.parent.name}")
    fig.tight_layout()
    fig.savefig(out / "health.png", dpi=100)

    marks = [0, 1, 2, 5, 10, 20, args.seconds]
    games = range(min(4, len(starts)))
    scale, cell = 3, 64 * 3
    sheet = Image.new("RGB", (cell * len(marks), (cell + 16) * len(games) + 16), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    for c, s in enumerate(marks):
        draw.text((c * cell + 4, 2), f"{s} s" if s else "real start", fill=(255, 255, 255))
    for r in games:
        for c, s in enumerate(marks):
            im = Image.fromarray(frames[r, min(s * FPS, n)]).resize((cell, cell), Image.NEAREST)
            sheet.paste(im.convert("RGB"), (c * cell, 16 + r * (cell + 16)))
    sheet.save(out / "sheet.png")

    gif = []
    for t in range(0, n + 1):
        im = Image.fromarray(frames[0, t]).resize((256, 256), Image.NEAREST).convert("RGB")
        d = ImageDraw.Draw(im)
        d.text((4, 4), f"{t / FPS:4.1f}s {ACTION_HINTS[int(acts[0, t - 1])] if t else 'start'}", fill=(255, 220, 120))
        gif.append(im)
    gif[0].save(out / "play.gif", save_all=True, append_images=gif[1:], duration=1000 // FPS, loop=0)
    print(f"Wrote {out}/report.json, health.png, sheet.png, play.gif")


if __name__ == "__main__":
    main()
