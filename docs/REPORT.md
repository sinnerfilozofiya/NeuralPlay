# NeuralPlay — short report

**Course:** AIE623 – Artificial Intelligence  
**Project:** Learning a playable game engine from pixels and actions  
**Frozen demo:** `runs/diffusion/diff1/best.pt`  
**Full story (failures, figures, GIFs):** [PROJECT_STORY.md](PROJECT_STORY.md)  
**Metric tables:** [eval/diff1_table.md](eval/diff1_table.md) (val), [eval/diff1_test_table.md](eval/diff1_test_table.md) (test), [eval/d3_actions_table.md](eval/d3_actions_table.md), [eval/d6_mdn_table.md](eval/d6_mdn_table.md), [eval/copy_last_table.md](eval/copy_last_table.md)

---

## 1. Problem

Can a small neural model replace the game loop for **one** Atari game (DemonAttack)?  
A person presses keys; the model draws the next screens; **no original engine** runs after the start.

## 2. What we built

| Piece | What it is |
| --- | --- |
| Data | DemonAttack from JAT (Hugging Face), 64×64 grayscale, 6 actions, episode splits |
| Version 1 (proposal method) | VAE “eyes” (128 numbers) + GRU / MDN imagination |
| Version 2 (improvement) | Our own diffusion world model (U-Net + EDM, 3.6M params), inspired by DIAMOND |
| Play | `scripts/play.py` — hold keys at 15 fps; `--record` saves video; `--latency-log` times input to display |
| Eval | `scripts/eval.py` — PSNR/SSIM/LPIPS at 1–128 steps, object consistency, control, 30 s play, FPS/VRAM; `--baseline copy_last` |

## 3. Changes from the proposal

The proposal was written before the data was inspected. Four things changed, each for a stated reason:

1. **Game: DemonAttack, a fixed-screen shooter, not a side-scroller.** After inspecting the candidates (`scripts/inspect_raw.py`, [GAME_LOCK.md](GAME_LOCK.md)), DemonAttack had the clearest link between buttons and motion. Its actions are LEFT, RIGHT and FIRE. There is no jump and no scrolling, so the proposal's "jump" and "screens of progress" become "move and fire" and "seconds of play". "One complete level" becomes one game, played from real start frames across the held-out episodes.
2. **Grayscale, not RGB.** The JAT recordings are the standard Atari 84×84 grayscale frames, which we resize to 64×64.
3. **Data source: JAT on Hugging Face, not the Google Cloud copy of the DQN Replay Dataset.** The bucket returns 403 without billing. JAT holds DQN-agent Atari trajectories of the same kind ([DATA.md](DATA.md)). No extra ALE recordings were needed: the recorded buttons were enough for control to work (section 4.3).
4. **A second model was added.** The proposal's VAE + GRU was built and measured (version 1). Its 128-number bottleneck turned every screen into fog, so a diffusion model was added (version 2). Both are reported side by side. The proposal named DIAMOND as related work only. Version 2 follows its recipe, written from scratch at a much smaller size.

The H200 session the proposal reserved was not needed; everything ran on the RX 7800 XT.

## 4. Main results (frozen `diff1`, val split unless stated)

Each start uses 4 real frames, then only the model runs, fed the recorded buttons. There are 256 starts, chosen so that 128 recorded future frames exist. That makes them slightly different from the earlier 32-step tables.

### 4.1 Image quality and stability over horizons

| Model | Horizon | PSNR ↑ | SSIM ↑ | LPIPS ↓ | play_recall ↑ | Ship err ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| **Diffusion `diff1`** | 1 | **39.8 dB** | **0.981** | **0.011** | **0.82** | **0.25 px** |
| | 8 | 32.7 | 0.910 | 0.056 | 0.43 | 0.81 |
| | 32 | 28.8 | 0.880 | 0.107 | 0.28 | 2.04 |
| | 64 | 28.5 | 0.872 | 0.131 | 0.21 | 2.72 |
| | 128 | 29.4 | 0.861 | 0.140 | 0.18 | 2.84 |
| VAE + GRU `d3` | 1 / 32 / 128 | 30.1 / 28.0 / 29.9 | 0.853 / 0.813 / 0.833 | 0.138 / 0.143 / 0.147 | 0.79 / 0.27 / 0.12 | 0.92 / 2.00 / 4.80 |
| VAE + MDN `d6` | 1 / 32 / 128 | 29.8 / 26.5 / 27.4 | 0.835 / 0.735 / 0.720 | 0.142 / 0.185 / 0.192 | 0.74 / 0.31 / 0.26 | 1.34 / 2.57 / 3.25 |
| Copy last frame (baseline) | 1 / 32 / 128 | 27.8 / 23.3 / 23.9 | 0.920 / 0.833 / 0.829 | 0.033 / 0.132 / 0.151 | 0.47 / 0.07 / 0.06 | 1.47 / 9.38 / 10.44 |

- **Error grows with the horizon, as expected.** LPIPS for the diffusion model goes from 0.011 at 1 step to 0.140 at 128 steps (8.5 s).
- **The diffusion model beats the copy-last baseline at every horizon on every measure.** The LPIPS margin shrinks to 0.011 at 128 steps.
- **The VAE models are worse than copying the last frame on one-step LPIPS** (0.14 vs 0.03). That is the fog, measured.
- **PSNR rises again at long horizons** because the screens are mostly black. An emptier dream matches more background pixels, so trust SSIM, LPIPS and play_recall more.
- **The MDN's higher recall at 128 steps is not a win.** It comes from drawing too much: 147 lit enemy pixels against 44 in the real game.

**Test split** (untouched episodes, frozen `diff1`): LPIPS 0.010 / 0.059 / 0.104 / 0.125 / 0.140 at 1 / 8 / 32 / 64 / 128 steps. SSIM is 0.984 / 0.908 / 0.882 / 0.874 / 0.859. Both match val closely ([eval/diff1_test_table.md](eval/diff1_test_table.md)).

### 4.2 Object consistency (30 s scripted play, 16 games, share of frames)

| Failure | Real game | Diffusion | VAE + GRU | VAE + MDN |
| --- | --- | --- | --- | --- |
| Ship missing (vanishes) | 1.5% | 5.9% | 1.7% | 2.3% |
| Extra blobs on the ship row (duplicates) | 18.4% | 9.9% | 14.7% | 30.8% |
| Ship past a wall (wall-clip) | 0.0% | 0.0% | 0.0% | 0.0% |
| No enemies drawn (world empties) | 0.3% | 2.1% | 39.3% | 2.1% |

- The wall positions (x = 11.0 and 55.5 px) come from the real game in ALE, by holding LEFT and RIGHT. They are not taken from the recordings, because the recorded agent almost never visits the left wall.
- "Extra blobs" includes the player's own bullets, so the real game is not 0%. The diffusion model draws fewer bullets than the real game, and the MDN draws smudges that look like duplicates.
- No model drove the ship through a wall.
- The diffusion ship vanishes about 4 times as often as in the real game, mostly in the first 20 s (8–9% of frames, then 1%).
- The GRU world empties in 39% of frames. That is the fog fading to black.

### 4.3 Control

Holding RIGHT vs LEFT for 8 steps separates the ship by **20.6 px** with the diffusion model; the real game gives about 20. The GRU gives 19.4 px and the MDN 18.1 px. All pass the 8 px gate. Over 30 s of scripted play, measured at seconds 1, 6 and 30, the diffusion ship moves the way the held button says **94–98%** of the time, the GRU 90–92% and the MDN 56–74%.

### 4.4 Playability (16 games × 30 s, scripted player)

| | Peak brightness | Lit enemy pixels | Ship obeys |
| --- | --- | --- | --- |
| Real game | 93 | 44 | — |
| Frozen diffusion | 62 → 58 | 25 → 16 | 94–98% |

The game stays controllable for the full 30 s. Enemies stay sharp but are too few and too dim compared with the real game.

**Human play:** two keyboard sessions, with no engine after the start, of **54.5 s** and **36.4 s** (`docs/story/figures/progress_06_human_play.mp4`, `progress_07_human_play_diff1.mp4`). The player moves, fires, and demons keep appearing. "Visible progress" in the proposal's sense is only partly shown: by about 15 s the score digits have broken up, so progress cannot be read off the score.

### 4.5 Efficiency (AMD RX 7800 XT, batch 1)

| Model | Params | Peak VRAM | Time / frame | FPS |
| --- | --- | --- | --- | --- |
| **Diffusion `diff1`** | 3.58M | 126 MB | 9.7 ms | **103** |
| VAE + GRU `d3` | 3.38M | 120 MB | 0.35 ms | 2,849 |
| VAE + MDN `d6` | 3.84M | 122 MB | 0.62 ms | 1,603 |

Play needs 15 fps.

**Input-to-display latency** was measured in the real play window (`play.py --latency-log`, 290 steps, X11). Reading the keys, running the model, drawing and showing the frame takes **13.1 ms** (95th percentile 13.9 ms). Keys are read once per 66.7 ms tick, so a key press reaches the screen in **46.5 ms on average and 80.6 ms at worst** ([eval/diff1_latency.json](eval/diff1_latency.json)).

## 5. Comparison: why we changed method

| Model | Look | Ship obeys (30 s) | Notes |
| --- | --- | --- | --- |
| VAE + GRU | Fog in 1–2 s | 90–92% | Averages futures; world empties in 39% of frames |
| VAE + MDN | Moving smudges | 56–74% | Samples, still limited by VAE |
| **Diffusion `diff1` (frozen)** | **Crisp** | **94–98%** | Enemies sparse |
| DIAMOND (their RGB data) | Crisp, fuller | 90–96% | Reference only |

Version 1 matched the proposal. Measuring it showed that the **128-number squeeze** caused the fog. Version 2 kept the same game, data budget and play tests.

## 6. Failures (honest)

1. **Wrong frame channel** in early data → rebuilt from the last stack frame.
2. **PSNR looked “good” while screens were blank** → switched to play_recall.
3. **World Models fog** did not go away with more training → method change.
4. **First diffusion math bug** → caught by the memorisation gate.
5. **Context-noise fine-tune (`diff2`)** made long-play enemies worse → kept `diff1`.
6. **Hand weight edits (`diff3_weight_edit`, no training).** Scaling the last layer by 0.99 gave more enemies in long play (18.4 → 22.2 px) but lower 32-step precision (0.356 → 0.327). Averaging with the run's last checkpoint did the opposite. Neither was a clean improvement, so `diff1` stays frozen.
7. **Our first wall-clip measurement was wrong.** Taking the walls from the recordings flagged 12% of frames as wall-clips. The real game in ALE showed the left wall is further left than the recorded agent ever goes, and the true rate is 0%.
8. **Remaining:** demons thin out; the ship vanishes about 6% of the time; score digits fade, so a human's progress is not measurable from the screen.

## 7. How to reproduce

```bash
.venv/bin/python scripts/play.py --dynamics-checkpoint runs/diffusion/diff1/best.pt
.venv/bin/python scripts/eval.py --checkpoint runs/diffusion/diff1/best.pt          # val
.venv/bin/python scripts/eval.py --checkpoint runs/diffusion/diff1/best.pt --split test
.venv/bin/python scripts/eval.py --baseline copy_last
.venv/bin/python scripts/play.py --autopilot 20 --latency-log outputs/eval/diff1/latency.json
```

LPIPS needs `pip install lpips`, which downloads the AlexNet weights on first use.  
Config pointer: `configs/default.yaml` → `imagination.checkpoint`. Freeze note: `runs/diffusion/diff1/FROZEN.md`.

## 8. Proposal claims, one by one

| Proposal claim | Status | Evidence |
| --- | --- | --- |
| One game, original engine removed at play time | Done | `play.py`: 4 real frames, then only the network |
| ~64×64 frames, windows inside episodes, split by episode | Done | `src/dataset.py`, [GAME_LOCK.md](GAME_LOCK.md) |
| VAE + action-conditioned GRU, teacher forcing + self-rollouts | Done | `runs/vae/stage4_weighted_full`, `runs/dynamics/d3_actions` |
| Real-time play on the RX 7800 XT, keyboard, no external APIs | Done | 103 fps against 15 needed; `play.py` |
| One-step PSNR, SSIM, LPIPS on held-out data | Done | Section 4.1 (val and test) |
| Error at 1, 8, 32 and longer horizons | Done | 64 and 128 steps, plus 30 s (450 steps) of play |
| Movement makes the expected motion | Done | 20.6 px gap; real ≈ 20. There is no jump in this game |
| Player / enemies consistent (vanish, duplicate, wall-clip) | Done, with limits | Section 4.2: no wall-clips; ship vanishes in 5.9% of frames |
| Seconds controllable | Done | 30 s scripted, 94–98% obeys; human sessions of 54.5 s and 36.4 s |
| A short human session makes visible progress | Partly | The player moves and fires; score is unreadable after about 15 s |
| FPS, input-to-display latency, peak VRAM, model size | Done | Section 4.5 |
| Baselines: copy-last and no-actions | Done | `copy_last` (section 4.1); `d3_no_actions` ([PROJECT_STORY.md](PROJECT_STORY.md)) |
| Side-scroller, RGB, "jump", DQN Replay from Google Cloud | Changed | Section 3 |

**Success bar from the proposal:** recognisable, controllable in real time, and measured clearly, even if it drifts. That bar is met by the frozen diffusion model. "Recognisable" is our own judgement from the videos; it has not been rated by other people.

**Not claimed:** a new architecture, a multi-game engine, or unlimited play matching the original.
