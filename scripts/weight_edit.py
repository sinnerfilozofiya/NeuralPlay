#!/usr/bin/env python3
"""Edit the trained diffusion weights directly (no gradient training) and measure what changes.

The frozen model is never touched: it is copied to runs/diffusion/<run>/base.pt (hash-checked)
and every edit is applied to that copy in memory.

An edit is a small recipe, so every trial can be rebuilt from the log:
  move   base + c * (other checkpoint - base), per part of the network
         (other checkpoints: diff1/last, diff2/best, diff2/last; all descend from the same weights)
  gain   multiply the tensors whose name matches a pattern by a number
  shift  add a number to the tensors whose name matches a pattern (e.g. the output bias)
  noise  add a random direction of a given relative size (control: what does a blind edit do?)

Protocol:
  - search and selection use TRAIN games only (the edit is a kind of training)
  - the winner is then compared with the untouched copy on VAL, same starts, several sampling seeds
  - the test split is not read

Stages (each appends to runs/diffusion/<run>/trials.jsonl; nothing is overwritten):
  .venv/bin/python scripts/weight_edit.py copy
  .venv/bin/python scripts/weight_edit.py floor            # same weights, different sampling seeds
  .venv/bin/python scripts/weight_edit.py sweep            # one-knob edits
  .venv/bin/python scripts/weight_edit.py search           # gradient-free search over many knobs
  .venv/bin/python scripts/weight_edit.py rescore --edits '{"name": <recipe>}'   # hand-picked edits, train
  .venv/bin/python scripts/weight_edit.py confirm --edits '{"name": <recipe>}'   # val, paired with the copy
  .venv/bin/python scripts/weight_edit.py save --edit '<recipe>'                 # write best.pt in the run folder
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.autoplay import ENEMY_ROWS, FPS, LIT, health, scripted_actions  # noqa: E402
from scripts.train_diffusion import Evaluator, Frames, last_context_positions, load_split  # noqa: E402
from scripts.train_dynamics import git_commit  # noqa: E402
from src.diffusion import DiffusionConfig, DiffusionImagination, DiffusionWorldModel, save_diffusion  # noqa: E402
from src.metrics import load_hud_mask  # noqa: E402

FROZEN = ROOT / "runs" / "diffusion" / "diff1" / "best.pt"
OTHERS = {
    "d1last": ROOT / "runs" / "diffusion" / "diff1" / "last.pt",
    "d2best": ROOT / "runs" / "diffusion" / "diff2" / "best.pt",
    "d2last": ROOT / "runs" / "diffusion" / "diff2" / "last.pt",
}
# Parts of the U-Net, by parameter-name prefix. Every parameter belongs to exactly one part.
PARTS = {
    "cond": ("net.noise_emb", "net.act_emb", "net.cond_mlp"),
    "in": ("net.conv_in",),
    "down": ("net.down.", "net.downsample"),
    "mid": ("net.mid",),
    "up": ("net.up.", "net.upsample"),
    "out": ("net.norm_out", "net.conv_out"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def part_of(name: str) -> str:
    for part, prefixes in PARTS.items():
        if name.startswith(prefixes):
            return part
    raise KeyError(name)


class Editor:
    """Holds the copied weights and the directions to the sibling checkpoints; builds edited weights."""

    def __init__(self, base_path: Path, device: torch.device):
        ck = torch.load(base_path, map_location=device, weights_only=False)
        self.cfg = DiffusionConfig(**ck["config"])
        self.base = {k: v.float() for k, v in ck["model"].items()}
        self.part = {k: part_of(k) for k in self.base}
        self.dirs = {}
        for name, path in OTHERS.items():
            other = torch.load(path, map_location=device, weights_only=False)["model"]
            self.dirs[name] = {k: other[k].float() - self.base[k] for k in self.base}
        self.model = DiffusionWorldModel(self.cfg).to(device).eval()

    def build(self, edit: dict) -> dict:
        """edit = {"move": {dir: c or {part: c}}, "gain": {regex: g}, "noise": {"rel": r, "seed": s}}."""
        sd = {k: v.clone() for k, v in self.base.items()}
        for name, coef in edit.get("move", {}).items():
            for k in sd:
                c = coef.get(self.part[k], 0.0) if isinstance(coef, dict) else coef
                if c:
                    sd[k] += c * self.dirs[name][k]
        for pattern, g in edit.get("gain", {}).items():
            hit = [k for k in sd if re.search(pattern, k)]
            if not hit:
                raise KeyError(f"gain pattern {pattern!r} matches no parameter")
            for k in hit:
                sd[k] *= g
        for pattern, delta in edit.get("shift", {}).items():  # add a constant to the matched tensors
            hit = [k for k in sd if re.search(pattern, k)]
            if not hit:
                raise KeyError(f"shift pattern {pattern!r} matches no parameter")
            for k in hit:
                sd[k] += delta
        if "noise" in edit:
            gen = torch.Generator(device="cpu").manual_seed(int(edit["noise"]["seed"]))
            for k in sd:
                d = torch.randn(sd[k].shape, generator=gen).to(sd[k].device)
                sd[k] += edit["noise"]["rel"] * self.base[k].norm() * d / d.norm().clamp_min(1e-12)
        return sd

    def load(self, edit: dict) -> DiffusionWorldModel:
        self.model.load_state_dict(self.build(edit))
        return self.model


class Bench:
    """Everything measured for one set of weights on one split, with fixed starts and buttons."""

    def __init__(self, processed: Path, split: str, stride: int, device: torch.device,
                 n_dream: int = 256, n_games: int = 32, seconds: int = 20):
        f, a, lengths = load_split(processed, split, stride)
        self.data = Frames(f, a, 4, device)
        hud = load_hud_mask(processed / "hud_mask.npy", device)
        self.ev = Evaluator(self.data, lengths, hud, 4, seed=0, n_dream=n_dream)
        self.real_dream = self.ev.real_health
        self.n = seconds * FPS
        t_all = last_context_positions(lengths, 4, 1)
        self.starts = torch.from_numpy(t_all[np.linspace(0, len(t_all) - 1, n_games).astype(np.int64)]).to(device)
        rng = np.random.default_rng(0)
        self.acts = np.stack([scripted_actions(rng, self.n) for _ in range(n_games)])
        real = f[np.linspace(0, len(f) - 1, 2048).astype(np.int64)]
        hr = health(real)
        area = real[:, ENEMY_ROWS]
        self.real_play = {"enemy_px": float(hr["enemy_px"].mean()), "peak": float(hr["peak"].mean()),
                          "ship_seen": float(np.isfinite(hr["ship_x"]).mean()),
                          "haze": float(area[area <= LIT].mean())}

    @torch.no_grad()
    def long_play(self, model: DiffusionWorldModel, seed: int) -> dict:
        """Scripted player, real start then only the network (same measures as scripts/autoplay.py)."""
        dev = self.data.f.device
        imag = DiffusionImagination(model)
        pos = self.starts[:, None] + self.data.back
        a_t = torch.from_numpy(self.acts).to(dev)
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            torch.manual_seed(seed)
            imag.reset(self.data.f[pos], self.data.a[pos])
            frames = [self.data.f[self.starts]] + [imag.step(a_t[:, k]) for k in range(self.n)]
        frames = torch.stack(frames, dim=1).cpu().numpy()  # [G, n+1, 64, 64]
        g = frames.shape[0]
        h = health(frames.reshape(-1, 64, 64))
        enemy_px = h["enemy_px"].reshape(g, self.n + 1)[:, 1:]
        peak = h["peak"].reshape(g, self.n + 1)[:, 1:]
        xs = h["ship_x"].reshape(g, self.n + 1)
        dx = np.diff(xs, axis=1)
        want = np.where(np.isin(self.acts, (3, 5)), -1, np.where(np.isin(self.acts, (2, 4)), 1, 0))
        moved = np.isfinite(dx) & (np.abs(dx) > 0.25) & (want != 0)
        obeys = np.where(moved, np.sign(dx) == want, np.nan)
        end = slice(self.n - 5 * FPS, self.n)  # last 5 seconds
        self.last_frames = frames
        area = frames[:, 1:, ENEMY_ROWS]
        return {
            # grey level of the pixels that are NOT lit: the real game is pure black there (0)
            "play_haze": float(area[area <= LIT].mean()),
            "play_enemy_px": float(enemy_px.mean()), "play_enemy_px_end": float(enemy_px[:, end].mean()),
            "play_peak": float(peak.mean()), "play_peak_end": float(peak[:, end].mean()),
            "play_ship_seen": float(np.isfinite(xs[:, 1:]).mean()), "play_ship_obeys": float(np.nanmean(obeys)),
        }

    def measure(self, model: DiffusionWorldModel, seed: int, long: bool = True) -> dict:
        self.ev.seed = seed
        out = self.ev.run(model)
        out.pop("_pred")
        if long:
            out.update(self.long_play(model, seed))
        return out


def f1(m: dict, h: int) -> float:
    r, p = m[f"play_recall_h{h}"], m[f"play_precision_h{h}"]
    return 2 * r * p / max(r + p, 1e-9)


def score(m: dict, real_play: dict) -> float:
    """One number for the search (higher is better). Written before any edit was measured.

    The frozen model's known weakness is that enemies are too few and too dim and thin out in
    long play, so the score rewards a living world, but only if what is drawn is still right:
      + F1 of lit play-area pixels against the recorded future at 8 and 32 steps
      + how close long-play enemy pixels and peak brightness are to the real game (capped at 1,
        so drawing more than the real game is not rewarded)
      + ship visible and obeying in long play
      - background haze (added after the one-knob sweep, before the search and before any val run):
        shrinking output gains lifts the black background to grey, which pushes more pixels over
        the "lit" threshold without drawing a better world. Random weight noise does the same.
        Sweep rows in trials.jsonl were scored without this term.
    """
    life = min(m["play_enemy_px"] / real_play["enemy_px"], 1.0) + min(m["play_peak"] / real_play["peak"], 1.0)
    haze = min(abs(m["play_haze"] - real_play["haze"]) / 2.0, 1.0)  # 2 grey levels off = full penalty
    return (0.5 * (f1(m, 8) + f1(m, 32)) + 0.25 * life + 0.25 * (m["play_ship_seen"] + m["play_ship_obeys"])
            - 0.25 * haze)


def log_trial(run_dir: Path, row: dict) -> None:
    with (run_dir / "trials.jsonl").open("a") as fh:
        fh.write(json.dumps(row) + "\n")


def short(m: dict) -> str:
    return (f"loss {m['loss']:.5f}  F1 h8 {f1(m, 8):.3f} h32 {f1(m, 32):.3f}  ship h32 {m['ship_err_h32']:.2f}px  "
            f"dream peak {m['peak']:.0f} px {m['enemy_px']:.1f}"
            + (f"  | play px {m['play_enemy_px']:.1f} (end {m['play_enemy_px_end']:.1f}) peak {m['play_peak']:.0f} "
               f"seen {m['play_ship_seen']:.2f} obeys {m['play_ship_obeys']:.2f} haze {m['play_haze']:.2f}"
               if "play_peak" in m else ""))


def run_trials(ed: Editor, bench: Bench, run_dir: Path, stage: str, edits: list[tuple[str, dict]],
               seeds: tuple[int, ...]) -> list[dict]:
    rows = []
    for label, edit in edits:
        model = ed.load(edit)
        t0 = time.time()
        per_seed = [bench.measure(model, s) for s in seeds]
        mean = {k: float(np.mean([m[k] for m in per_seed])) for k in per_seed[0]}
        row = {"stage": stage, "label": label, "edit": edit, "seeds": list(seeds), "split": "train",
               "score": score(mean, bench.real_play), "metrics": mean, "per_seed": per_seed,
               "seconds": round(time.time() - t0, 1)}
        log_trial(run_dir, row)
        rows.append(row)
        print(f"{label:<34s} score {row['score']:.4f}  {short(mean)}", flush=True)
    return rows


def stage_sweep(ed: Editor, bench: Bench, run_dir: Path, seeds: tuple[int, ...]) -> None:
    edits: list[tuple[str, dict]] = [("base", {})]
    for name in OTHERS:  # walk towards (and past) each sibling checkpoint
        for c in (-0.5, -0.25, 0.25, 0.5, 0.75, 1.0, 1.25):
            edits.append((f"move {name} {c:+.2f}", {"move": {name: c}}))
    # plain averages of several checkpoints ("soups")
    edits.append(("soup base+d1last+d2best", {"move": {"d1last": 1 / 3, "d2best": 1 / 3}}))
    edits.append(("soup all four", {"move": {n: 0.25 for n in OTHERS}}))
    for pattern, tag in ((r"^net\.conv_out\.", "head"), (r"^net\.norm_out\.weight", "norm_out.w"),
                         (r"conv2\.(weight|bias)", "res branches"), (r"norm\d\.proj\.", "cond scale/shift"),
                         (r"^net\.act_emb\.", "button emb")):
        for g in (0.9, 0.95, 1.05, 1.1, 1.2):
            edits.append((f"gain {tag} x{g}", {"gain": {pattern: g}}))
    for rel in (0.01, 0.03, 0.1):  # blind edits, as a control
        for s in (0, 1):
            edits.append((f"noise rel {rel} #{s}", {"noise": {"rel": rel, "seed": s}}))
    run_trials(ed, bench, run_dir, "sweep", edits, seeds)


def knobs_to_edit(x: np.ndarray, names: list[tuple[str, str, str]]) -> dict:
    edit: dict = {"move": {}, "gain": {}}
    for v, (kind, a, b) in zip(x, names):
        if kind == "move":
            edit["move"].setdefault(a, {})[b] = float(v)
        else:
            edit["gain"][a] = float(1.0 + v)
    return edit


def stage_search(ed: Editor, bench: Bench, run_dir: Path, seeds: tuple[int, ...], iters: int, pop: int,
                 dirs: list[str], sigma0: float, rng_seed: int, start: dict) -> None:
    """(mu, lambda) evolution strategy over: one coefficient per (direction, part) and a few gains.

    Gain steps are small on purpose: the sweep showed the output head is fragile (x1.05 empties the world).
    """
    names = [("move", d, p) for d in dirs for p in PARTS]
    gains = ((r"^net\.conv_out\.", 0.008), (r"conv2\.(weight|bias)", 0.02), (r"norm\d\.proj\.", 0.03))
    names += [("gain", pattern, "") for pattern, _ in gains]
    step = np.array([sigma0] * (len(dirs) * len(PARTS)) + [s for _, s in gains])
    rng = np.random.default_rng(rng_seed)
    mean = np.array([float(start.get(a, 0.0)) if k == "move" else 0.0 for k, a, _ in names])
    mu = max(2, pop // 4)
    best = {"score": -np.inf}
    print(f"Search: {len(names)} knobs, {iters} generations x {pop} candidates, seeds {seeds}")
    for it in range(iters):
        xs = [mean] + [mean + step * rng.standard_normal(len(names)) for _ in range(pop - 1)]
        rows = run_trials(ed, bench, run_dir, f"search g{it:02d}",
                          [(f"g{it:02d} c{i:02d}", knobs_to_edit(x, names)) for i, x in enumerate(xs)], seeds)
        order = np.argsort([-r["score"] for r in rows])
        mean = np.mean([xs[i] for i in order[:mu]], axis=0)
        step *= 0.9
        if rows[order[0]]["score"] > best["score"]:
            best = rows[order[0]]
        print(f"--- generation {it}: best {rows[order[0]]['score']:.4f}, centre {rows[0]['score']:.4f}, "
              f"best so far {best['score']:.4f}", flush=True)
    (run_dir / "search_best.json").write_text(json.dumps(
        {"best": best, "final_mean_edit": knobs_to_edit(mean, names)}, indent=2) + "\n")
    print("Best edit:", json.dumps(best["edit"]))
    print("Final centre:", json.dumps(knobs_to_edit(mean, names)))


def stage_sheet(ed: Editor, bench: Bench, run_dir: Path, edits: dict[str, dict], seed: int, name: str,
                games: tuple[int, ...] = (3, 12, 20, 28), marks: tuple[int, ...] = (0, 1, 2, 5, 10, 20)) -> None:
    """Picture: for a few games, one row per edit, columns = seconds of scripted long play."""
    from PIL import Image, ImageDraw

    cell, label_w = 64 * 3, 190
    rows = []
    for label, edit in edits.items():
        m = bench.long_play(ed.load(edit), seed)
        rows.append((f"{label}\npx {m['play_enemy_px']:.0f} peak {m['play_peak']:.0f}\nhaze {m['play_haze']:.2f}",
                     bench.last_frames))
    marks = tuple(s for s in marks if s * FPS <= bench.n)
    sheet = Image.new("RGB", (label_w + cell * len(marks), 16 + len(games) * len(rows) * (cell + 4) + 12 * len(games)),
                      (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    for c, s in enumerate(marks):
        draw.text((label_w + c * cell + 4, 2), f"{s} s" if s else "real start", fill=(255, 255, 255))
    y = 16
    for g in games:
        for label, frames in rows:
            draw.text((6, y + 40), label, fill=(255, 220, 120))
            for c, s in enumerate(marks):
                im = Image.fromarray(frames[g, s * FPS]).resize((cell, cell), Image.NEAREST)
                sheet.paste(im.convert("RGB"), (label_w + c * cell, y))
            y += cell + 4
        y += 12
    out = run_dir / f"sheet_{name}.png"
    sheet.save(out)
    print(f"Wrote {out}")


def stage_confirm(ed: Editor, processed: Path, stride: int, device, run_dir: Path, edits: dict[str, dict],
                  seeds: tuple[int, ...], label: str) -> None:
    """Untouched copy vs each edit on val: same starts, same buttons, same sampling seeds."""
    bench = Bench(processed, "val", stride, device, n_dream=256, n_games=32, seconds=30)

    def measure(e: dict) -> list[dict]:
        model = ed.load(e)
        rows = [bench.measure(model, s) for s in seeds]
        for m in rows:
            m["score"] = score(m, bench.real_play)
            m["f1_h8"], m["f1_h32"] = f1(m, 8), f1(m, 32)
        return rows

    out = {"label": label, "split": "val", "seeds": list(seeds), "real_dream": bench.real_dream,
           "real_play": bench.real_play, "git_commit": git_commit(), "base": measure({}), "edits": {}}
    print(f"Val, {len(seeds)} sampling seeds, paired with the untouched copy. Real: dream peak "
          f"{bench.real_dream['peak']:.0f} px {bench.real_dream['enemy_px']:.1f}; play px "
          f"{bench.real_play['enemy_px']:.1f} peak {bench.real_play['peak']:.0f} haze {bench.real_play['haze']:.2f}")
    for name, edit in edits.items():
        rows = measure(edit)
        print(f"\n{name}: {json.dumps(edit)}")
        print(f"{'metric':<22s} {'base':>10s} {'edited':>10s} {'diff':>10s} {'sd(diff)':>10s} {'higher':>7s}")
        summary = {}
        for k in rows[0]:
            b = np.array([m[k] for m in out["base"]])
            e = np.array([m[k] for m in rows])
            d = e - b
            summary[k] = {"base": float(b.mean()), "edited": float(e.mean()), "diff": float(d.mean()),
                          "sd_diff": float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
                          "n_higher": int((d > 0).sum()), "n": len(d)}
            print(f"{k:<22s} {b.mean():10.4f} {e.mean():10.4f} {d.mean():+10.4f} {summary[k]['sd_diff']:10.4f} "
                  f"{int((d > 0).sum()):>4d}/{len(d)}")
        out["edits"][name] = {"edit": edit, "per_seed": rows, "summary": summary}
        log_trial(run_dir, {"stage": "confirm", "label": name, "edit": edit, "split": "val", "seeds": list(seeds),
                            "summary": summary})
    path = run_dir / f"confirm_{label}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("copy", "floor", "sweep", "search", "rescore", "confirm", "save", "sheet"))
    p.add_argument("--edits", type=str, default="{}", help="sheet / rescore / confirm: JSON {label: edit recipe}")
    p.add_argument("--split", choices=("train", "val"), default="train", help="sheet only")
    p.add_argument("--run-name", default="diff3_weight_edit")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--edit", type=str, default="{}", help="JSON edit recipe (save)")
    p.add_argument("--label", type=str, default="edit")
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--pop", type=int, default=12)
    p.add_argument("--dirs", nargs="+", default=["d1last", "d2best"])
    p.add_argument("--start", type=str, default="{}", help="search: JSON {direction: coefficient} for the first centre")
    p.add_argument("--sigma0", type=float, default=0.12)
    p.add_argument("--rng-seed", type=int, default=0)
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    device = torch.device(cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")
    processed = ROOT / cfg["data"]["processed_dir"]
    stride = int(cfg["data"]["stride"])
    run_dir = ROOT / "runs" / "diffusion" / args.run_name
    base = run_dir / "base.pt"
    seeds = tuple(args.seeds)

    if args.stage == "copy":
        run_dir.mkdir(parents=True, exist_ok=True)
        if not base.exists():
            shutil.copy2(FROZEN, base)
        h_src, h_dst = sha256(FROZEN), sha256(base)
        assert h_src == h_dst, "copy differs from the frozen checkpoint"
        (run_dir / "config.yaml").write_text(yaml.safe_dump({
            "run_name": args.run_name, "method": "direct weight edits, no gradient training",
            "copied_from": str(FROZEN.relative_to(ROOT)), "sha256": h_src,
            "directions": {k: str(v.relative_to(ROOT)) for k, v in OTHERS.items()},
            "search_split": "train", "confirm_split": "val", "git_commit": git_commit(),
            "torch": str(torch.__version__)}, sort_keys=False))
        print(f"Copied {FROZEN.relative_to(ROOT)} -> {base.relative_to(ROOT)}\nsha256 {h_src} (identical)")
        return

    assert sha256(base) == sha256(FROZEN), "base.pt no longer matches the frozen checkpoint"
    ed = Editor(base, device)
    edit = json.loads(args.edit)

    if args.stage == "confirm":
        stage_confirm(ed, processed, stride, device, run_dir, json.loads(args.edits), seeds, args.label)
        return
    if args.stage == "save":
        model = ed.load(edit)
        save_diffusion(run_dir / "best.pt", model, run_name=args.run_name, edit=edit,
                       edited_from=str(FROZEN.relative_to(ROOT)), base_sha256=sha256(base))
        print(f"Saved edited weights to {run_dir / 'best.pt'}")
        return

    if args.stage == "sheet":
        bench = Bench(processed, args.split, stride, device)
        stage_sheet(ed, bench, run_dir, json.loads(args.edits), seeds[0], f"{args.label}_{args.split}")
        return

    bench = Bench(processed, "train", stride, device)
    print(f"Train reference: dream peak {bench.real_dream['peak']:.1f} px {bench.real_dream['enemy_px']:.1f}; "
          f"real frames px {bench.real_play['enemy_px']:.1f} peak {bench.real_play['peak']:.1f}")
    if args.stage == "floor":
        rows = [run_trials(ed, bench, run_dir, "floor", [(f"base seed {s}", {})], (s,))[0] for s in seeds]
        sc = np.array([r["score"] for r in rows])
        print(f"\nSame weights, {len(seeds)} sampling seeds: score {sc.mean():.4f} +- {sc.std(ddof=1):.4f} (sd)")
        for k in ("play_recall_h8", "play_precision_h8", "play_recall_h32", "play_precision_h32", "ship_err_h32",
                  "peak", "enemy_px", "play_enemy_px", "play_enemy_px_end", "play_peak", "play_ship_seen",
                  "play_ship_obeys"):
            v = np.array([r["metrics"][k] for r in rows])
            print(f"  {k:<20s} {v.mean():8.3f} +- {v.std(ddof=1):.3f}")
    elif args.stage == "sweep":
        stage_sweep(ed, bench, run_dir, seeds)
    elif args.stage == "search":
        stage_search(ed, bench, run_dir, seeds, args.iters, args.pop, args.dirs, args.sigma0, args.rng_seed,
                     json.loads(args.start))
    elif args.stage == "rescore":  # a few named edits, several sampling seeds, still on train
        rows = run_trials(ed, bench, run_dir, "rescore", list(json.loads(args.edits).items()), seeds)
        for r in rows:
            sc = [score(m, bench.real_play) for m in r["per_seed"]]
            print(f"{r['label']:<28s} score per seed: " + " ".join(f"{s:.4f}" for s in sc)
                  + f"   mean {np.mean(sc):.4f} sd {np.std(sc, ddof=1):.4f}")


if __name__ == "__main__":
    main()
