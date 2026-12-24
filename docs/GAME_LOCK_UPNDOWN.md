# Second game: UpNDown

**Chosen:** UpNDown  
**Why not KungFuMaster:** 14 actions, shorter episodes, messier frames.  
**Why not Mario:** different file format, not Atari.  
**Why UpNDown:** same JAT parquet layout as DemonAttack, 6 discrete actions, ~486k frames, and it was the other proposal candidate.

DemonAttack stays frozen (`configs/default.yaml`, `runs/diffusion/diff1`). This game uses `configs/upndown.yaml`. Do not overwrite `runs/diffusion/diff1`.

## Actions (ALE minimal set)

JAT stores the **index in the game's minimal action set**, not the raw joystick ids. For UpNDown that set is **not** the generic 2 UP / 3 RIGHT / 4 LEFT / 5 DOWN list. Confirmed with `ale_py` (`ALE/UpNDown-v5`) and with the recordings (`scripts/check_upndown_actions.py`): UP and DOWN scroll the road in opposite directions; FIRE / UPFIRE / DOWNFIRE hop the bright car.

| ID | Action | Key in `play.py` |
| --- | --- | --- |
| 0 | NOOP | (nothing) |
| 1 | FIRE | Space |
| 2 | UP | W / Up |
| 3 | DOWN | S / Down |
| 4 | UPFIRE | W + Space |
| 5 | DOWNFIRE | S + Space |

LEFT and RIGHT are unused in this dump.

## Preprocessing

Same contract as DemonAttack: last JAT channel (verified: last frame at t equals channel 0 at t+3), 64×64 gray, windows of 16, stride 8, split by episode.

Processed: `data/processed/UpNDown/` — 22,490 train / 2,499 val / 1,998 test windows.

Play area rows **8–58** (score above, lives below). HUD mask: `data/processed/UpNDown/hud_mask.npy`.

Action check on 4,000 train windows: **PASS**. UP road shift +0.07 vs DOWN −0.18; FIRE family hop −0.65 vs NOOP +0.58.

## Train (about 3 hours)

Same recipe as DemonAttack `diff1`: 60 epochs max, early stop on val loss. Do **not** init from `diff1` (different game). Watch val loss and `runs/diffusion/upndown_diff1/grids/`. Ship/enemy numbers in the DemonAttack trainer do not apply here.

Memorisation gate already passed: 16 samples, drawn-from-noise error 0.7% of copy-last.

```bash
.venv/bin/python scripts/train_diffusion.py --config configs/upndown.yaml --run-name upndown_diff1 --epochs 60
```

After it finishes:

```bash
.venv/bin/python scripts/play.py --config configs/upndown.yaml --record upndown_play
```

Hold W/Up or S/Down, Space to jump.
