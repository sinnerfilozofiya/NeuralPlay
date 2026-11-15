#!/usr/bin/env python3
"""Stage D4: does the imagination listen to the buttons?

From the same real start frames, imagine 8 steps while holding one button the whole time
(LEFT, RIGHT, LEFTFIRE, RIGHTFIRE, NOOP). Then find the ship in each imagined frame.
If the model uses actions, holding RIGHT ends with the ship well to the right of holding LEFT.
The real game moves the ship about 1.2-1.3 px per step, so the ideal 8-step gap is ~20 px
(less when the ship is pushed against a wall).

Writes outputs/figures/check_dynamics_actions/<run>/{report.json, held_buttons.png}.

  .venv/bin/python scripts/check_dynamics_actions.py --dynamics runs/dynamics/d3_actions/best.pt
  .venv/bin/python scripts/check_dynamics_actions.py --dynamics runs/diffusion/diff1/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import ACTION_HINTS  # noqa: E402
from src.metrics import ship_x  # noqa: E402
from src.world import N_START_FRAMES, load_world  # noqa: E402

HELD = (3, 2, 5, 4, 0)  # LEFT, RIGHT, LEFTFIRE, RIGHTFIRE, NOOP
GATE_PX = 8.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dynamics", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    p.add_argument("--n-starts", type=int, default=512)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--temperature", type=float, default=None, help="MDN only: randomness (default: as trained)")
    p.add_argument("--grid-start", type=int, default=150, help="Val window used for the picture")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    device = torch.device(cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.dynamics, map_location="cpu", weights_only=False)
    if ck.get("no_actions"):
        print("This model was trained with the actions hidden, so it cannot react to buttons by design.")
        print("Run this check on the model trained with actions; the no-actions model is the comparison in D3.")
        return
    world = load_world(args.dynamics, device, temperature=args.temperature)

    processed = ROOT / cfg["data"]["processed_dir"] / "val"
    val = np.load(processed / "frames.npy", mmap_mode="r")
    idx = np.linspace(0, len(val) - 1, args.n_starts).astype(np.int64)
    start_frames = torch.from_numpy(np.asarray(val[idx, :N_START_FRAMES])).to(device)
    start_actions = torch.from_numpy(np.load(processed / "actions.npy")[idx, :N_START_FRAMES]).to(device)

    results, frames = {}, {}
    x_start = ship_x(start_frames[:, -1].cpu().numpy(), max_cols=12)
    for a in HELD:
        torch.manual_seed(0)
        world.reset(start_frames, start_actions)
        held = torch.full((len(idx),), a, dtype=torch.long, device=device)
        img = np.stack([world.step(held).cpu().numpy() for _ in range(args.steps)], axis=1)
        frames[a] = img
        xs = ship_x(img, max_cols=12)  # [N, steps]
        dx = xs - x_start[:, None]
        results[ACTION_HINTS[a]] = {
            "mean_dx_per_step": [float(np.nanmean(dx[:, s])) for s in range(args.steps)],
            "ship_found_share": float(np.isfinite(xs).mean()),
        }

    gap = {}
    for left, right, name in ((3, 2, "RIGHT_minus_LEFT"), (5, 4, "RIGHTFIRE_minus_LEFTFIRE")):
        d = ship_x(frames[right][:, -1], max_cols=12) - ship_x(frames[left][:, -1], max_cols=12)
        gap[name] = float(np.nanmean(d))
    passed = min(gap.values()) > GATE_PX

    print(f"Model: {args.dynamics}  ({len(idx)} val start frames, {args.steps} imagined steps)")
    print("Mean ship movement from the start frame (px, + is right):")
    print("  button      " + " ".join(f"t+{s + 1:<5d}" for s in range(args.steps)))
    for name, r in results.items():
        print(f"  {name:<11s} " + " ".join(f"{v:+6.2f}" for v in r["mean_dx_per_step"]))
    for k, v in gap.items():
        print(f"Gap after {args.steps} steps, {k}: {v:+.1f} px (real game ideal ~+20 px)")
    print(f"Stage D4 gate (both gaps > {GATE_PX:.0f} px): {'PASS' if passed else 'FAIL'}")

    out = ROOT / "outputs" / "figures" / "check_dynamics_actions" / args.dynamics.parent.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps({"dynamics": str(args.dynamics), "n_starts": len(idx), "steps": args.steps,
                    "per_button": results, "gap_px": gap, "gate_px": GATE_PX, "pass": passed}, indent=2) + "\n"
    )

    g = int(np.argmin(np.abs(idx - args.grid_start)))
    scale, label_w = 3, 110
    cell = 64 * scale
    canvas = Image.new("RGB", (label_w + cell * args.steps, len(HELD) * (cell + 4)), (30, 30, 30))
    draw = ImageDraw.Draw(canvas)
    for r, a in enumerate(HELD):
        y = r * (cell + 4)
        draw.text((8, y + cell // 2), f"hold\n{ACTION_HINTS[a]}", fill=(255, 255, 255))
        for s in range(args.steps):
            im = Image.fromarray(frames[a][g, s]).resize((cell, cell), Image.NEAREST).convert("RGB")
            canvas.paste(im, (label_w + s * cell, y))
    canvas.save(out / "held_buttons.png")
    print(f"Wrote {out / 'report.json'} and {out / 'held_buttons.png'}")


if __name__ == "__main__":
    main()
