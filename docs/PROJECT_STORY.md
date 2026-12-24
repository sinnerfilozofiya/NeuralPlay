# NeuralPlay — the project story

This is the central record of the project. It covers what we built, what went wrong, how we found each problem, how we fixed it, and what comes next. It is written to be turned into:

- **a paper**: every claim has a number, a run folder, or a figure behind it
- **an educational video**: each chapter has plain-language explanations and a suggested sequence of shots
- **a record of growth**: failures stay in, because they are the most useful part

Figures live in `docs/story/figures/` and are rebuilt with `.venv/bin/python scripts/make_story_figures.py`. Detailed stage-by-stage logs are in [TRAINING_PLAN.md](TRAINING_PLAN.md).

---

## The project in one paragraph

NeuralPlay is a game engine with no game inside. A neural network watches recordings of the Atari game **DemonAttack** and learns to *imagine* it. You press a key, and instead of running the real game the network draws what the next screen should look like. We first built the **World Models** recipe (Ha & Schmidhuber, 2018), as proposed: one network compresses each screen into a short summary (the "eyes"), and a second network predicts how that summary changes when you press a key (the "imagination"). It worked but stayed foggy. We measured why, then built our own **diffusion** world model (inspired by DIAMOND, 2024). It draws each next screen directly from the last 4 screens and buttons, and it is sharp and controllable.

```mermaid
flowchart LR
    subgraph v1 [Version 1: World Models, chapters 2-3]
    A[Screen 64x64] -->|eyes: encoder| B[128 numbers]
    B -->|imagination + key| C[next 128 numbers]
    C -->|eyes: decoder| D[Imagined screen]
    end
    subgraph v2 [Version 2: Diffusion, chapter 3b]
    E[Last 4 screens + 4 keys] --> F[U-Net cleans static<br/>in 3 steps]
    F --> G[Imagined screen]
    G -.->|becomes the newest of the 4| E
    end
```

## Progress at a glance

The same 4 real starting screens, the same scripted player holding the same buttons, and three generations of our imagination. The real game is shown for reference; it follows its own recorded buttons.

![Real game vs our three imaginations, same start and same buttons](story/figures/progress_01_side_by_side.gif)

**The play window, recorded.** Left: only the neural network. Right: the real start screen. Both clips use the scripted player for 20 s from the same moment.

| Version 2 — diffusion (`diff1`) | Version 1 — VAE + MDN (`d6_mdn`, temperature 0.5) |
| --- | --- |
| ![](story/figures/progress_04_play_window_diffusion.gif) | ![](story/figures/progress_05_play_window_mdn.gif) |

Full-size videos for editing: `docs/story/figures/progress_04_play_window_diffusion.mp4` and `progress_05_play_window_mdn.mp4`.

**A human playing the diffusion model** (`diff1`). No game engine runs after the first 4 real screens:

| First session (54.5 s, one restart) | Second session (36.4 s) |
| --- | --- |
| ![](story/figures/progress_06_human_play.gif) | ![](story/figures/progress_07_human_play_diff1.gif) |

Full-size videos: `progress_06_human_play.mp4`, `progress_07_human_play_diff1.mp4` (also as `my_play.mp4`).

**Snapshots over 30 seconds** (4 games per model):

![Real game and each model at 0, 1, 2, 5, 10, 20, 30 s](story/figures/progress_02_strip.png)

**Measured over 30 seconds** (16 games each, `scripts/autoplay.py`):

![Sharpness, lit pixels and obedience over 30 s, all models](story/figures/progress_03_health.png)

| Milestone | What changed | What you see | Ship obeys | Button gap (ideal ≈ 20 px) |
| --- | --- | --- | --- | --- |
| VAE alone (ch. 2) | eyes can redraw a real screen | demons visible but smeared, 2.5× too big | — | — |
| VAE + GRU `d3` (ch. 3) | first imagination | blurs into fog within 1–2 s | 84–98% | 19.4 px |
| VAE + MDN `d6` (ch. 3) | samples one future instead of the average | moving smudges, never empty | 56–92% | — |
| **Diffusion `diff1` (ch. 3b)** | **no squeeze: draws pixels from static** | **crisp ship, bullets and demons; demons too few and dim** | **90–99%** | **20.6 px** |
| DIAMOND (reference) | same idea, its own RGB data, trained much longer | crisp and full for 30 s | 90–96% | — |

To rebuild these: `.venv/bin/python scripts/make_progress_media.py` (side-by-side GIF, strip, chart) and `scripts/play.py --autopilot 20 --record <path>` (window recordings).

## Chapters and status

| # | Chapter | Status |
| --- | --- | --- |
| 1 | Data: getting and preparing game recordings | ✅ done (summary plus one major bug fix below; to expand) |
| 2 | **The eyes (VAE)**: learning to see and redraw the screen | ✅ done, documented in full below |
| 3 | The imagination (dynamics): learning what happens next | ✅ World Models version done and measured |
| 3b | **The imagination, take two: our own diffusion model** | ✅ trained (`diff1`) and measured: sharp and controllable; 🔄 enemies too sparse, improving next |
| 4 | Play: pressing keys inside the imagined game | ✅ live play + human recordings (54.5 s, 36.4 s) |
| 5 | Evaluation and report: measuring how long the dream holds up | ✅ frozen `diff1`; eval table + [REPORT.md](REPORT.md) |

---

## Chapter 1 — Data (summary)

*To be expanded into a full chapter later.*

- **Source:** the Hugging Face `jat-project/jat-dataset` (DemonAttack: 20 recorded episodes played by a trained agent). The original plan used Google's DQN Replay dataset, but its storage bucket returned *403 Forbidden* without a billing account, so we switched.
- **Game choice:** we downloaded DemonAttack, UpNDown, KungFuMaster and a Super Mario set, inspected them, and **locked DemonAttack** ([GAME_LOCK.md](GAME_LOCK.md)).
- **Preparation** (`scripts/process_data.py`): grayscale, shrink to 64×64, cut into clips of 16 frames, and split **by episode**, so test games are never seen during training. That gives 22,490 train, 1,999 val and 1,998 test clips.
- **Earlier problems solved:** the Google bucket was blocked (403) and the first Mario repo needed a login (401), so we switched sources. The val split was starved because train took the whole frame budget, so we reserved a val budget. pygame wouldn't build, so we used OpenCV for the play window. Arrow-key codes clashed with letters, so we use letter keys only.

### 1.1 Data bug found later — every frame was 3 steps old, and the action labels were wrong

Found while preparing Chapter 3, after the eyes were already trained. It is a good example of a bug that hid for a long time because nothing *looked* wrong.

- **Symptom 1:** the action labels said ids 2 and 5 were UP and DOWN, but the DemonAttack ship only moves left and right.
- **Test** (`scripts/check_actions.py`, no training): find the ship in every frame and measure which way it moves after each action id. Repeat with delays of 0–6 frames, in case effects show up late.
- **Symptom 2:** the effect peaked at a delay of **exactly 3 frames**. Actions seemed to work 3 frames late.
- **Cause:** each stored JAT image packs **4 consecutive frames** into its 4 colour channels (RGBA), oldest first. We decoded channel 0, the oldest, so every "current" frame actually showed the screen from 3 steps earlier. Our code also called `.convert("RGB")`, which drops the 4th channel, the newest frame. Measured: channel *c* at step *t* is identical to channel 0 at step *t + c*, for all 4 channels.
- **Fix:** decode the **last** channel (`src/dataset.py`, `decode_frame_gray`) and rebuild the data. The old data is kept in `data/processed/DemonAttack_ch0_oldest/`. We checked that the new frames equal the old ones shifted by 3 steps, and that the actions are unchanged.
- **Result:** the effect now appears in the very next frame (delay 0), and the true labels are clear:

| id | Old label | Ship moves left / right | **True action** |
| --- | --- | --- | --- |
| 0 | NOOP | 13% / 17% | NOOP |
| 1 | FIRE | 13% / 28% | FIRE |
| 2 | UP ❌ | 2% / 85% | **RIGHT** |
| 3 | RIGHT ❌ | 91% / 7% | **LEFT** |
| 4 | LEFT ❌ | 7% / 86% | **RIGHT + FIRE** |
| 5 | DOWN ❌ | 92% / 6% | **LEFT + FIRE** |

| Before: wrong channel, effect peaks 3 frames late | After: correct channel, effect is immediate |
| --- | --- |
| ![](story/figures/data_01_actions_before_fix_channel0.png) | ![](story/figures/data_02_actions_after_fix_last_channel.png) |

- **Did it break the eyes?** No. The eyes never see actions, and the frames are the same pictures shifted in time. Gate A re-measured on the corrected data: play_recall 0.934, unchanged. No retraining needed.
- **Why it matters:** the imagination learns "screen + key → next screen". With a 3-step offset, it would have been asked to predict the *past*, and it could never have learned what a key does.
- **Also found:** the recordings come from an agent that fires almost constantly. NOOP, FIRE and RIGHT-without-fire together are under 1% of the data, so the imagination will see very few examples of them.
- **Lesson:** check the *time alignment* between observations and actions with a measurement, not by assumption. A plot of "effect vs delay" takes seconds and catches off-by-N bugs.

> **Video beat:** "The ship moved 3 frames after you pressed the key. Was the game laggy? No: we were reading the oldest of 4 stacked pictures."

---

## Chapter 2 — The eyes (VAE)

### 2.1 What the eyes do, in plain words

A game screen is 4,096 pixels, which is too much for the imagination to predict directly. The eyes are a **VAE** (variational autoencoder) with two halves:

- the **encoder** squeezes a screen into **128 numbers**, a summary
- the **decoder** redraws the screen from those 128 numbers

The VAE trains by redrawing thousands of screens, comparing each drawing with the real screen, and adjusting itself to make the next drawing closer. If the redraw looks like the real screen, the 128 numbers must hold everything that matters: where the ship is, where the demons are, where the bullets are.

**Model:** 4 convolution layers down (64→32→16→8→4), 128-number summary, 4 layers back up. About 3 million parameters. Small enough to train on one AMD RX 7800 XT in minutes.

### 2.2 Version 1 — the pilot that "worked"

**Setup:** plain MSE loss (average squared pixel error), beta = 0.001, 15 epochs, PyTorch default initialisation.

**What the numbers said:**

| Signal | Value | How it looked |
| --- | --- | --- |
| Val loss | 0.0008 | very low → "great" |
| PSNR | ≈ 31 dB | normally "good quality" |

The pilot was declared done and frozen, and the imagination (dynamics) was trained on top of it.

**What the picture showed:** top row real, bottom row the VAE's redraw.

![Pilot VAE: real (top) vs redraw (bottom)](story/figures/vae_01_pilot_epoch15.png)

The redraw is a **nearly empty black screen** with the ground bar. The ship, the demons and the bullets are gone. Every redraw looks the same.

**Consequence:** the dynamics model trained on this was also useless, because it learned to predict the summaries of blank screens. Both were later moved to `checkpoints/rejected/` with notes.

**The process failure:** we moved too fast. We trusted a number, did not look properly at the pictures, and built the next stage on top. The project owner caught it ("absolute disaster… each step should be run and tested and then combined together"). From then on, every step had to **run → be inspected → pass a gate** before the next one.

> **Video beat:** show the loss curve going down ("looks perfect!"), then cut to the black redraws. *"The computer said 98% correct. It drew nothing."*

### 2.3 Version 2 — rebuilding slowly, in stages

We rebuilt the eyes in five stages, each with a pass/fail gate:

| Stage | Question | Gate |
| --- | --- | --- |
| 0 | Is the data what we think it is? | Frames show ship and demons |
| 1 | Is our score honest? | The score fails the pilot, as the picture does |
| 2 | Can the network memorise just 64 screens? | Draws ≥ 90% of objects on those 64 |
| 3 | Which loss works: plain or weighted? | One clearly wins on unseen games |
| 4 | Full training | **Gate A:** draws ≥ 70% of objects on unseen games, and it looks right |

Each problem below was found by one of these stages.

### 2.4 Problems found and solved

Each problem is written as **symptom → how we found it → cause → fix → evidence → lesson**.

---

#### Problem 1 — The score lies on black screens

- **Symptom:** PSNR 31 dB and loss 0.0008, but blank redraws.
- **Found by:** looking at the picture (2.2).
- **Cause:** DemonAttack screens are about 94% black. A model that paints everything black is "94% correct" pixel by pixel. MSE and PSNR average over *all* pixels, so the few pixels that matter barely count.
- **Fix:** a new score that only looks at **bright pixels** (brighter than 0.1): **fg_recall**, the share of real bright pixels the model also draws bright.
- **Lesson:** pick a score that measures what you care about, then check that it agrees with your eyes.

![Pixel histogram: almost everything is at 0 (black)](story/figures/vae_04_pixel_histogram.png)

---

#### Problem 2 — The new score was fooled by the scoreboard

- **Symptom:** the blank pilot scored **fg_recall 0.80**, which would have *passed* our planned 0.7 gate.
- **Found by:** Stage 0's foreground mask. The bright pixels in every frame are mostly the **score at the top, the ground bar and the lives counter at the bottom**. They are on every screen and never move.
- **Measured:** about 75% of all bright pixels are HUD (heads-up display). The ship, demons and bullets are only **≈ 1.4%** of the screen.
- **Fix:** **play_recall**, which only counts rows 6–56, the play area between the score and the ground bar. The rows were chosen from a per-row brightness profile of the *train* split. The mask is saved as `data/processed/DemonAttack/hud_mask.npy`.
- **Lesson:** "foreground" is not the same as "what matters". Look at *which* pixels your metric counts.

![Real frames (top) and what counts as foreground (bottom): the bars are always there](story/figures/vae_03_data_frames_and_mask.png)

![HUD mask: white rows are excluded from play_recall](story/figures/vae_05_hud_mask.png)

---

#### Problem 3 — Two flash frames faked a partial success

- **Symptom:** the first play_recall said the pilot drew **35%** of objects. The picture showed almost 0%.
- **Found by:** splitting the score per frame. The median frame scored **0**. Two frames out of 256 scored 100%.
- **Cause:** when the ship is hit, the whole screen **flashes grey**. A flash frame has about 2,800 bright pixels, more than a hundred normal frames combined. Counting pixels across all frames let those two frames supply 99.9% of the "hits". Flashes are only 0.3–0.5% of frames.
- **Fix:** score **each frame separately, then average**, so every frame gets one vote.
- **Result:** the pilot's play_recall dropped from 0.35 to **0.008**, finally matching the picture.
- **Lesson:** when a number disagrees with the picture, the number has a bug. Rare extreme cases can dominate averages.

![Pilot overlay: green = drawn, red = missed. Every demon is red.](story/figures/vae_02_pilot_overlay.png)

---

#### Problem 4 — Plain MSE can't learn small objects, even when memorising

- **Symptom:** in Stage 2 we asked the network to memorise just **64 screens**, the easiest possible task. With plain MSE it failed: play_recall **0.000**, and **every redraw was identical**.
- **What we tried, one change at a time:**

| Try | Result |
| --- | --- |
| Plain MSE, lr 1e-3 | draws only the ground bar; play_recall 0.000 |
| Remove the KL term (beta 0) | crashed with NaN (Problem 5), then a dead all-black output |
| Lower learning rate (1e-4) | learns a generic score too, PSNR 31.2, play_recall still 0.000 |
| **Weighted loss** (bright pixels ×10) | **play_recall 0.972: memorised** |

- **Cause:** with 1.4% of pixels being objects, the cheapest way for MSE to lower its error is to draw one average screen and ignore the input.
- **Fix:** a **foreground-weighted loss**: errors on pixels that are bright in the real screen count 10× more.

```python
w = 1.0 + (fg_weight - 1.0) * (target > 0.1).float()
recon_loss = (w * (recon - target) ** 2).sum() / w.sum()
```

- **Lesson:** a model that can't even memorise a tiny set has a broken setup. Fix that before training on everything. Higher PSNR (31.2) still meant zero objects.

| Plain MSE: every redraw the same | Weighted: each screen memorised |
| --- | --- |
| ![](story/figures/vae_06_overfit_mse.png) | ![](story/figures/vae_07_overfit_weighted.png) |

---

#### Problem 5 — NaN crash when the KL term is off

- **Symptom:** with beta = 0, the loss became NaN (not a number) within 400 steps.
- **Cause:** the encoder outputs `logvar` (how uncertain each summary number is). Without the KL term, nothing holds it back, `exp(logvar)` overflows, and everything becomes NaN.
- **Fix:** clamp `logvar` to [−10, 10] in `ConvVAE.encode`. This has no effect in normal training.
- **Lesson:** test the edge cases of your settings. They expose fragile code.

---

#### Problem 6 — Evaluation used different frames every epoch

- **Symptom:** found while reading the code. Validation picked a random frame from each clip on every evaluation, so val scores moved between epochs even if the model didn't change.
- **Fix:** validation uses a fixed frame per clip. Training still samples randomly.
- **Lesson:** the measuring stick must not move between measurements.

---

#### Problem 7 — Posterior collapse: the encoder couldn't tell screens apart (the big one)

- **Symptom:** in Stage 3, on the full data, **both** losses drew the **same picture for every input**. The weighted loss scored play_recall 0.29, but the picture showed that came from a smeared band along the ship's row, not from real drawing. More training steps (1,755 instead of 390) didn't help.

![Weighted loss, default init: the same blurry average for every input](story/figures/vae_08_collapse_weighted_default_init.png)

- **Investigation, step by step:**
  1. **Measure the summary itself.** The 128 numbers barely changed between screens (spread 0.003), while the VAE's built-in random noise had size ≈ 0.8. The decoder was receiving **noise, not information**. This is called **posterior collapse**. The pilot shows the same thing: its KL value fell from 117 to 0.017, meaning the summary carried almost nothing.
  2. **First fix attempt: start with less noise** (`logvar` bias −6, noise ≈ 0.05). **Didn't work.** The noise crept back, and the encoder still didn't separate screens.
  3. **Look inside the untrained network.** The difference between screens **shrank about 2× at every layer**: 0.018 at the input, 0.0003 by the summary. PyTorch's default way of setting the starting weights isn't designed for ReLU layers. Screens that differ in only a few sprite pixels became identical before training even began.
  4. **Real fix: Kaiming (He) initialisation**, the standard starting weights for ReLU networks, designed to keep the signal size constant across layers. Measured at the start: **62× more signal** (signal-to-noise 0.34 instead of 0.005). No change to the architecture.
- **Result after the fix** (5 epochs, identical settings otherwise):

| Loss | val play_recall | Picture |
| --- | --- | --- |
| Plain MSE + Kaiming | 0.005 | still draws nothing in the play area |
| **Weighted + Kaiming** | **0.705**, still rising | ship and demons in the right places |

| MSE + Kaiming | Weighted + Kaiming |
| --- | --- |
| ![](story/figures/vae_09_kaiming_mse.png) | ![](story/figures/vae_10_kaiming_weighted.png) |

- **Lesson:** **both fixes were needed.** Kaiming init lets the encoder *see* the differences; the weighted loss makes drawing small things *worth it*. Also: when training is stuck, measure the inside of the network instead of guessing.

> **Video beat:** this is the detective story. *"We gave it more data: nothing. More time: nothing. So we opened it up and measured the signal layer by layer, and watched it fade away to nothing."*

---

#### Problem 8 — The diagnostic and the trainer measured differently

- **Symptom:** the Gate A diagnostic gave 0.873, while training evaluation gave 0.934 on similar frames.
- **Cause:** the diagnostic redrew from a *sampled* summary (with random noise). Training evaluation, and the future imagination model, use the *mean* summary.
- **Fix:** the diagnostic now uses the mean. Result: 0.936.
- **Lesson:** measure the model the way it will actually be used.

---

#### Open issue A — Choosing by recall alone rewards blur

- play_recall asks "did you draw the real objects?" but not "did you draw extra stuff?". The final model draws objects slightly too big and soft, so **play_precision is 0.39**: about 60% of the bright pixels it draws are blur halos around real objects.
- Epoch 22 had the same recall with better precision (0.48), but we kept epoch 14 because "best val play_recall" was the selection rule **fixed before the run**. Choosing afterwards would be cherry-picking.
- **Possible fix, only if the blur hurts later stages:** select on F1, which combines recall and precision, or try a lower fg_weight such as 5.

#### Issue B (solved) — The action labels were wrong

- Spotted in Stage 0: the labels said ids 2 and 5 were UP and DOWN, but the ship only moves left and right.
- Investigating it uncovered a bigger bug: every frame was 3 steps old. See **Chapter 1.1** for the full story and fix. The labels are now verified as NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE.

### 2.5 Final result

**Training run** `runs/vae/stage4_weighted_full/`: weighted loss, Kaiming init, beta 0.001 with a 5-epoch warmup, lr 1e-3, batch 64, seed 0. It early-stopped at epoch 22, and the best checkpoint is epoch 14. Each epoch took about 7 seconds on the RX 7800 XT.

![Learning curve: play_recall passes the gate at epoch 5 and settles around 0.93](story/figures/vae_14_learning_curve.png)

**Gate A**, measured independently on 512 val frames:

![Same PSNR, completely different models](story/figures/vae_15_psnr_vs_play_recall.png)

| | Pilot (v1, rejected) | Final (v2) |
| --- | --- | --- |
| PSNR | 30.9 dB | 31.4 dB |
| fg_recall (whole screen) | 0.81 | 0.99 |
| **play_recall** (objects only) | **0.008** | **0.936** |
| play_precision | 1.00 (draws almost nothing) | 0.39 (draws extra blur) |

**What it looks like:** left real, middle redraw, right overlay (green drawn, red missed, blue extra).

![Final VAE on unseen games](story/figures/vae_12_final_gate_a_zoom.png)

![Viewer clip: real game, VAE redraw, overlay](story/figures/vae_13_viewer_clip.gif)

**Strengths:** the ship and every demon are drawn **in the right place**, and almost nothing is missed.
**Limits:** blurry. Demons are soft blobs, lasers are wide streaks, the score shows generic digits, and some one-pixel bullets are missed.

### 2.6 Version 1 vs version 2 at a glance

| | v1 pilot | v2 final |
| --- | --- | --- |
| Loss | plain MSE | foreground-weighted MSE (×10) |
| Initialisation | PyTorch default | Kaiming (ReLU-aware), `logvar` bias −6 |
| KL schedule | fixed beta | beta warmup over 5 epochs |
| `logvar` | unbounded | clamped to [−10, 10] |
| Main metric | val loss / PSNR | play_recall (objects only, per frame) |
| Validation frames | random each epoch | fixed |
| Checkpoint choice | lowest val loss | highest val play_recall, rule fixed in advance |
| Stopping | fixed 15 epochs | early stopping, patience 8 |
| Record-keeping | one checkpoint folder | run folder: config, CSV log, grids every epoch |
| Process | train → trust the number | 5 stages, each run, inspected, gated |
| **Result** | **draws nothing** | **draws ship and demons in place** |

### 2.7 Lessons (for the paper's discussion and the video's ending)

1. **Look at the pictures.** Every major bug here was caught by a picture contradicting a number.
2. **Averages hide small things.** Black background, the scoreboard and flash frames each fooled a different average.
3. **Overfit a tiny batch first.** It separates "broken setup" from "needs more training" in under a minute.
4. **Change one thing at a time.** That is how we could say *which* fix mattered (init and weighted loss together), rather than just "it works now".
5. **Measure inside the network when stuck.** Guessing (more steps, less noise) failed; measuring the signal layer by layer found the cause.
6. **Fix the selection rule before the run, and keep the failures.** The 13 earlier runs are kept in `runs/vae/` as evidence.

### 2.8 Reproduce chapter 2

```bash
.venv/bin/python scripts/check_data.py                                   # Stage 0: data check, HUD mask
.venv/bin/python scripts/diagnose_stage.py --vae-only \
    --vae checkpoints/rejected/vae_pilot/best.pt                         # Stage 1: score the pilot
.venv/bin/python scripts/train_vae.py --overfit-batch 64 --loss weighted # Stage 2: memorise 64 frames
.venv/bin/python scripts/train_vae.py --run-name s3_mse --loss mse --epochs 5        # Stage 3
.venv/bin/python scripts/train_vae.py --run-name s3_weighted --loss weighted --epochs 5
.venv/bin/python scripts/train_vae.py --run-name s4 --loss weighted --epochs 50      # Stage 4
.venv/bin/python scripts/diagnose_stage.py --vae-only --vae runs/vae/s4/best.pt \
    --out-dir outputs/figures/diagnose_s4                                # Gate A
.venv/bin/python scripts/view_vae.py                                     # watch it live
```

### 2.9 Notes for the paper

- **Methods:** VAE architecture and loss (weighted MSE + β·KL, β = 0.001, linear warmup), Kaiming init, the play-area foreground metric with per-frame averaging, and the episode-level split.
- **Results:** the Gate A table; the learning curve; the MSE vs weighted ablation (Problem 4 table and the Stage 3d table); and the init ablation (default 0.263 vs Kaiming 0.705, weighted loss, 5 epochs).
- **Discussion:** metric failure modes on sparse frames (Problems 1–3), posterior collapse from weight initialisation (Problem 7), and the blur vs precision trade-off (Open issue A).

### 2.10 Video outline for chapter 2

1. **Hook:** "Our AI scored 98%… and drew a black screen."
2. **What the eyes do:** squeeze a screen into 128 numbers and redraw it (animate the encoder → summary → decoder).
3. **The trap:** the pixel histogram; "94% of the screen is black."
4. **Fixing the score, three times:** black background → scoreboard → flash frames. Show the score dropping 0.80 → 0.35 → 0.008 while the picture stays blank.
5. **Can it memorise 64 screens?** MSE fails (identical redraws), weighted loss succeeds.
6. **The detective story:** posterior collapse; measure the signal fading layer by layer; Kaiming init brings it back.
7. **The payoff:** the learning curve crossing the gate, then the side-by-side viewer clip.
8. **Lessons:** the six points from 2.7.

---

## Chapter 3 — The imagination (dynamics)

**Goal:** given the 128-number summary of the current screen and the key pressed, predict the summary of the next screen. Then repeat, so the game runs with no real game behind it.

**Short version:** we built the World Models imagination step by step and it passed every short-term check. It learned motion and it obeys the buttons. But in long play the world turned to fog. Measuring where detail is lost showed that the real limit is the design of the eyes, not the amount of training. A published diffusion world model (DIAMOND), with the same image size and a network of similar size, stays sharp for 30 seconds on this exact game. That comparison changed the plan for the rest of the project.

### 3.1 Setup

- **Summaries cached once:** `scripts/encode_latents.py` runs the frozen eyes over all train/val frames, giving `data/latents/stage4_weighted_full/`. The imagination trains on these 128-number summaries, not on pixels.
- **Model:** a GRU (memory cell, 256 units) that takes the summary plus an embedding of the button and outputs the next summary. It has about 420k parameters.
- **Training signal:** "teacher forcing" (real summary in at every step) plus an "open-loop rollout" (start from one real summary and feed back its own predictions for 8 steps).
- **Script:** `scripts/train_dynamics.py`, with run folders in `runs/dynamics/<run>/`.

### 3.2 Gates passed (stages D0–D4)

| Stage | Check | Result |
| --- | --- | --- |
| D1 | "Copy the last frame" baseline (the lazy guess to beat) | 8-step error 0.647, ship off by 5.4 px |
| D2 | Memorise 32 clips | 8-step error fell to ~0% of the lazy guess: **pass** |
| D3 | Full training (`d3_actions`) | 8-step error 0.285 (**44% of the lazy guess**), ship off by 1.5 px |
| D3 | Same model with the buttons hidden (`d3_no_actions`) | 8-step error 0.326, ship off by 3.9 px. **The buttons help.** |
| D4 | Hold LEFT vs hold RIGHT for 8 steps (`scripts/check_dynamics_actions.py`) | Ships end 19.4 px apart (real game ≈ 20): **pass** |

![Real future vs imagined future vs overlay](story/figures/dyn_01_gru_rollout_grid.png)
![Holding one button for 8 imagined steps](story/figures/dyn_02_gru_held_buttons.png)

### 3.3 Problem 1: the play loop was turn-based

The first `play.py` advanced one frame per key press, and nothing happened without a press. A real game runs on a clock. **Fix:** a pygame loop at 15 steps per second (the data's rate: Atari 60 Hz with every 4th frame kept). It reads the keys held *right now*: A/D or arrows to move, Space to fire, with combinations allowed. With nothing held it does NOOP.

### 3.4 Problem 2: the world dies in long play

The short-term gates only look 8 steps (half a second) ahead. **New test:** `scripts/autoplay.py`. A scripted player holds LEFT/RIGHT (mostly with FIRE) for 0.5–2 s at a time, in 16 games of 30 s each. It measures, every second: lit pixels above the ship ("enemy px"), the brightest pixel there ("peak", our sharpness measure), whether the ship is visible, and whether it moves the way the button says.

A measurement bug along the way: my first sharpness test said "a dim pixel = blur". It scored the *real* game as 99% blurry, because shrinking to 64×64 already blends sprite edges into gray. I replaced it with the brightest-pixel measure.

| Model | Peak after 1 s | after 6 s | after 30 s | Ship obeys |
| --- | --- | --- | --- | --- |
| Real game | 93 | 93 | 93 | — |
| Eyes redrawing real frames (the ceiling) | 76 | 76 | 76 | — |
| `d3_actions` (8-step GRU) | 55 | 30 | 40 | 84–95% |

![Long play with d3_actions: real start, then 1–30 s](story/figures/dyn_03_gru_longplay_sheet.png)

**Why:** the GRU is graded by distance to the true next summary. When a demon could go left or right, the safest answer is "half a demon in both places". That is fog, and fog fed back into the model becomes more fog.

### 3.5 Attempt 1: train on longer dreams (`d5_long32`)

The 16-frame windows overlap by 8 frames inside each recorded game, so we stitched them back into the 7 continuous training games (180k frames). Then we trained on 33-frame clips with 32-step rollouts. The old settings still reproduce `d3_actions` exactly.

**Result:** the ship obeyed slightly better (93–98%), but the enemies got *emptier*: the peak was 27 after 6 s and after 30 s. **Lesson:** practising longer doesn't fix a model that averages.

![Long play with d5_long32](story/figures/dyn_05_long32_longplay_sheet.png)

### 3.6 Attempt 2: "pick one future" (MDN, `d6_mdn`)

This is the World Models answer. For each next summary the model outputs a *mixture* of possibilities (5 per number), and during play we sample one. `--temperature` sets the randomness: 0 is the most likely future, 1 is fully random.

- **Problem found:** trained the World Models way (teacher forcing only), the MDN *failed* the memorisation gate: its 32-step error was 72% of the lazy guess. Each step was fine on its own, but it had never practised building on its own guesses, so errors snowballed.
- **Fix:** add a "free-running" score. The model imagines from its own samples, and we score how likely it found the real frames along the way. The gate then passed (6%).

| `d6_mdn` (60 epochs) | Peak after 1 s | after 6 s | after 30 s | Ship obeys |
| --- | --- | --- | --- | --- |
| temperature 0 | 65 | 61 | 44 | 88–92% |
| temperature 0.5 | 57 | 54 | 54 | 66–83% |
| temperature 1 | 61 | 61 | 61 | 56–74% |

The world stays alive now, but it is made of smeared streaks, not crisp sprites. When the user played it: *"it is reacting to my inputs but it is not playable at all, it's foggy and all over the place."*

![MDN at temperature 0](story/figures/dyn_06_mdn_t0_longplay_sheet.png)

### 3.7 Finding the real bottleneck

One moment of the game, followed through every step of the pipeline:

![Where detail is lost: raw 84×84, our 64×64 input, the eyes' redraw, the imagination after 2 s](story/figures/dyn_08_where_detail_is_lost.png)

1. **Raw 84×84 to our 64×64:** small loss. Demons, laser and score are still readable.
2. **64×64 to the eyes' redraw:** **the big loss.** Demons become blobs, the score becomes "00000", the laser smears.
3. **Eyes to imagination:** about the same as the eyes. The MDN reaches a peak of 65 against the eyes' ceiling of 76.

**Conclusion:** neither more training nor bigger layers would help much. The bottleneck is the *design*: one 128-number summary per frame, graded by pixel distance. That always produces blobs. A second, smaller limit is the dataset: JAT stores only 84×84 grayscale, while the real screen is 210×160 colour.

### 3.8 The reference: DIAMOND (diffusion world model)

[DIAMOND](https://arxiv.org/abs/2405.12399) (Alonso et al., NeurIPS 2024) predicts **pixels directly**. It draws the next 64×64 colour frame from noise in 3 denoising steps, guided by the last 4 frames and the button. Its authors published a world model for DemonAttack. We ran it through the *same* 30-second test with `scripts/diamond_reference.py`, as a reference only (their model, not ours):

| | Peak after 1 s | after 6 s | after 30 s | Ship seen | Ship obeys |
| --- | --- | --- | --- | --- | --- |
| DIAMOND (real start frames: 123*) | 119 | 116 | 90 | 85–100% | 86–96% |

\* DIAMOND shrinks the original 210×160 screen straight to 64×64, so its real frames are brighter than ours (which pass through 84×84 first). Compare each model with its own real reference: DIAMOND keeps 73% of real brightness after 30 s, our MDN 47%. More importantly, look at the shapes.

![DIAMOND, same scripted player: crisp demons, lasers and score for 30 s](story/figures/dyn_09_diamond_reference_sheet.png)

Its denoiser has **4.4M parameters** (ours: 0.9M), works at the **same 64×64**, and was trained on only **100k game steps**, less data than we have. So the sharpness comes from the *method*, not from size or data.

### 3.9 What the field did (for the paper's related work)

| Work | Idea | Relevance |
| --- | --- | --- |
| Oh et al. 2015, action-conditional video prediction | Predict pixels with a deterministic CNN | Sharp for a short time, then drifts |
| World Models, Ha & Schmidhuber 2018 | VAE + MDN-RNN in a 32-number summary | **What we reproduced in chapters 2–3.** Its dreams were blurry too |
| SimPLe 2019, DreamerV2/V3 2020–23 | Compact (often discrete) summaries | Built for training game-playing agents, not for human play |
| IRIS 2023 | Frames as tokens, predicted by a transformer | Sharper, but tends to lose small objects |
| **DIAMOND 2024** | **Diffusion in pixel space, 4-frame context** | **Playable sharp Atari at 64×64; DemonAttack model published** |
| GameNGen 2024 (Doom), Oasis, Genie | Large diffusion/transformer models; noise added to past frames against drift | Playable, but need huge data and compute |

### 3.10 Lessons

1. **Short-term gates can all pass while long play fails.** Always test the way the product will be used (30 s of play), not only 8 steps.
2. **Measure where detail is lost before tuning.** One picture through the pipeline saved us from training bigger versions of the wrong design.
3. **A model graded by distance predicts the average, and the average of many futures is fog.** Sampling helps (the MDN keeps the world alive), but only as far as the eyes allow.
4. **The MDN needs to practise on its own samples.** Teacher forcing alone failed the memorisation gate.
5. **Compare against the state of the art on your own test.** The DIAMOND reference turned "is it the game? the data? the layers?" into a measured answer.

### 3.11 Next

Build our own diffusion world model, inspired by DIAMOND, step by step with the same gates and tests. Train it first on our current 64×64 data, so the comparison with chapters 2–3 is fair. Later, possibly, record our own full-resolution colour data from the real game (ALE now works on this machine).

### 3.12 Reproduce chapter 3

```bash
.venv/bin/python scripts/encode_latents.py
.venv/bin/python scripts/train_dynamics.py --baseline-only
.venv/bin/python scripts/train_dynamics.py --overfit-batch 32
.venv/bin/python scripts/train_dynamics.py --run-name d3_actions
.venv/bin/python scripts/train_dynamics.py --run-name d3_no_actions --no-actions
.venv/bin/python scripts/check_dynamics_actions.py --dynamics runs/dynamics/d3_actions/best.pt
.venv/bin/python scripts/train_dynamics.py --run-name d5_long32 --seq-len 33 --rollout-steps 32
.venv/bin/python scripts/train_dynamics.py --run-name d6_mdn --model mdn --seq-len 33 --rollout-steps 32
.venv/bin/python scripts/autoplay.py --dynamics runs/dynamics/d6_mdn/best.pt --temperature 0 --tag _t0
.venv/bin/python scripts/diamond_reference.py   # needs external/diamond (git clone)
.venv/bin/python scripts/play.py --dynamics-checkpoint runs/dynamics/d6_mdn/best.pt --temperature 0.5
```

## Chapter 3b — The imagination, take two: our own diffusion model

### 3b.1 The idea in plain words

Chapters 2–3 squeezed every screen into 128 numbers and predicted the next 128 numbers. The fog came from that squeeze. The diffusion model skips the squeeze. It looks at the last 4 real or imagined screens and the last 4 buttons, and *draws the next screen from static*. It starts from pure noise and cleans it in 3 small steps, each guided by what it saw and what was pressed. This is how DIAMOND works. We wrote it ourselves in `src/diffusion.py`, a small U-Net of 3.6 million numbers, about the size of DIAMOND's.

Speed on our RX 7800 XT: it draws about 98 screens per second (the game needs 15). Training does about 11 updates per second at batch 32; larger batches or half precision did not help on this card (one AMD convolution kernel dominates).

### 3b.2 The memorisation gate caught a real bug

Same rule as chapters 2–3: before real training, the model must memorise 16 fixed examples and draw them from noise.

| Try | What was different | Drawn-from-noise error vs "copy the last screen" | Gate |
| --- | --- | --- | --- |
| 1 | our first version | 182% (worse than copying) | ❌ |
| 2 | fixed to match DIAMOND (below) | **3.3%** | ✅ |

The bug: besides per-pixel noise, training also adds a random brightness shift to the whole screen ("offset noise", strength 0.3). The formulas that scale the network's input and output must use the *total* noise. Ours used only the per-pixel part. At low noise levels the training target exploded to about 0.3 ÷ σ, which explains the first loss of 9.5 and a target the network could never hit. Reading DIAMOND's source code showed three more small differences, now copied too: context screens divided by 0.5, sampling starting from plain unit noise, and each cleaned guess snapped to the 256 grey levels. Gradients are also clipped at 1.0.

**Lesson:** "inspired by a paper" is not enough; the details live in the code. The memorisation gate found the bug in 2 minutes, before hours of training were wasted.

### 3b.3 Training run `diff1`

`scripts/train_diffusion.py` trains on all 179,948 samples of the 7 stitched train games. Every 2,000 updates it checks the val games: denoising loss on fixed noise (picks `best.pt`), plus 1-, 8- and 32-step dreams that follow the recorded buttons. Only the first 4 screens of each dream are real.

The run stopped early after 57 checks (114,000 updates, about 3 h 10 min). The best was check 49, with val loss 0.0018; the loss was already almost flat by check 30. Along the recorded buttons, the ship is off by 0.2 px after 1 step, 0.7 px after 8 and 2.0 px after 32. Enemy shapes are hard to match pixel-for-pixel after 8+ steps: about 0.44 recall and 0.49 precision at 8 steps. That is expected, because a sampler picks *a* future, not *the* recorded one.

![Learning curves of diff1](story/figures/diff_08_learning_curve.png)

Watching it learn: the val dream grid after each check. In each block, the rows are the real future, the dream and the overlay (green = both, red = missed, blue = invented), at steps 1–32.

![The dream grid improving during training](story/figures/diff_07_training_progress.gif)

| After 2,000 updates | Best checkpoint (98,000 updates) |
| --- | --- |
| ![](story/figures/diff_01_dream_grid_epoch01.png) | ![](story/figures/diff_02_dream_grid_best.png) |

### 3b.4 Same tests as chapter 3

All three tools (`autoplay.py`, `check_dynamics_actions.py`, `play.py`) now load any model through `src/world.py`. The diffusion model starts from the last 4 real screens; the latent models start from the newest one.

**Buttons (held for 8 steps):** RIGHT vs LEFT ends **20.6 px** apart, against about 20 px in the real game (GRU `d3`: 19.4 px). The ship moves 1.2–1.5 px per step, like the real game. With FIRE held, a bullet leaves the ship and climbs.

![Holding one button for 8 imagined steps (diffusion)](story/figures/diff_03_held_buttons.png)

**30-second scripted play (16 games):**

| Model | Enemy px 1 s / 6 s / 30 s | Peak 1 s / 6 s / 30 s | Ship seen | Ship obeys |
| --- | --- | --- | --- | --- |
| Real game | 44 | 93 | 97% | — |
| MDN t0 (chapter 3) | 125 / 79 / 52 (blobs) | 65 / 61 / 44 | 90–97% | 88–92% |
| MDN t1 (chapter 3) | 143 / 157 / 154 (fog) | 61 / 61 / 61 | 78–88% | 56–74% |
| **Diffusion `diff1`** | **25 / 15 / 16** | **62 / 55 / 58** | **85–97%** | **90–99%** |
| DIAMOND (its own data, RGB) | 38 / 29 / 15 | 119 / 116 / 90 | 96–100% | 90–96% |

![diff1 30-second play: real start, then 1–30 s](story/figures/diff_04_longplay_sheet.png)

![diff1 30-second play, game 1](story/figures/diff_06_longplay.gif)

What it means in plain words:
- **The fog is gone.** Objects are small and crisp, like the real game. The MDN's high "enemy px" was smudge area, not enemies.
- **The ship is now right.** It is always there, moves the right amount and obeys about 95% of the time, for the whole 30 seconds.
- **The weak point is enemies.** About 1–2 demons are drawn where the real game has 3, and they are dimmer (peak about 56 vs 93). Doing more cleaning steps per frame (5 or 10 instead of 3) did not help, and 1 step lost the ship. So the problem is in the model or the data, not the drawing.

### 3b.5 Lessons

1. **Removing the squeeze removed the fog.** The same data and the same GPU gave crisp objects as soon as the model drew pixels instead of 128 numbers.
2. **Copy the details from the code, not the paper.** One missing line (total noise in the scalings) made the first version worse than copying the last frame.
3. **The ship is easy, the demons are hard.** The ship is controlled by the buttons and always in the same row. Demons move on their own and are 1–2 px thin at 64×64, so they are the first thing a small model drops.

### 3b.6 `diff2` with context noise — did not help

`diff1` was trained on perfect remembered screens. In long play the memories are its own drawings, which are a little wrong, and enemies fade. GameNGen's fix: during training, add a small blur (Gaussian std 0.1) to the 4 remembered frames. We started from `diff1` and trained 38 checks (best = check 30, val loss 0.0020).

**30-second scripted play (same player, same starts):**

| Model | Peak 1 s / 6 s / 30 s | Enemy px 1 s / 6 s / 30 s | Ship obeys | Button gap |
| --- | --- | --- | --- | --- |
| Real game | 93 | 44 | — | ~20 px |
| **`diff1` (keep)** | **62 / 55 / 58** | **25 / 15 / 16** | **94–98%** | **20.6 px** |
| `diff2` (context noise 0.1) | 57 / 42 / 38 | 19 / 8 / 4 | 96–98% | 21.2 px |

Ship control stayed excellent. Enemies got **worse**, not better: by 30 s the world is almost empty. Short val dreams during training looked similar to `diff1`, so the selection metric (denoising loss) did not warn us. The long-play test did.

**Lesson:** random blur on the remembered screens is not the same as the model's own mistakes. Keep `diff1` as the playable checkpoint. Next candidates: DIAMOND-style training that feeds the model's own drawings back for 1 extra step; a wider model; or stop improving quality and write the evaluation table for the paper.

```bash
.venv/bin/python scripts/train_diffusion.py --run-name diff2 --context-noise 0.1 \
  --init runs/diffusion/diff1/best.pt --epochs 40
.venv/bin/python scripts/autoplay.py --dynamics runs/diffusion/diff2/best.pt
```

### 3b.7 Reproduce chapter 3b

```bash
.venv/bin/python scripts/train_diffusion.py --overfit-batch 16 --overfit-steps 1500   # memorisation gate
.venv/bin/python scripts/train_diffusion.py --run-name diff1 --epochs 60              # ~3 h on RX 7800 XT
.venv/bin/python scripts/check_dynamics_actions.py --dynamics runs/diffusion/diff1/best.pt
.venv/bin/python scripts/autoplay.py --dynamics runs/diffusion/diff1/best.pt
.venv/bin/python scripts/make_progress_media.py
.venv/bin/python scripts/make_story_figures.py
.venv/bin/python scripts/play.py --dynamics-checkpoint runs/diffusion/diff1/best.pt                 # play it
.venv/bin/python scripts/play.py --dynamics-checkpoint runs/diffusion/diff1/best.pt --record my_run # record yourself
```

## Chapter 4 — Play — in progress

`scripts/play.py` runs any of our models live at 15 steps per second. It starts from the last 4 real screens, then only the network runs, with no game engine. Hold A/D or the arrows to move and Space to fire; P pauses, R restarts from a new real moment, and Q quits. `--record <path>` saves the window as an MP4 (for the video) and a half-size GIF (for the docs). `--autopilot <seconds>` lets the scripted player hold the buttons, which is how the clips in "Progress at a glance" were made.

### 4.1 Human sessions (diffusion `diff1`)

Two keyboard sessions with no game engine after the start:

| Clip | Command / path | Length |
| --- | --- | --- |
| 1 | `progress_06_human_play` | 817 frames, 54.5 s, one restart |
| 2 | `my_play` → also copied to `progress_07_human_play_diff1` | 546 frames, 36.4 s |

What a person sees:

- **The ship follows the keys right away**, with no visible delay at 15 steps per second. Space launches a bullet from the ship.
- **Demons stay sharp, move and attack.** The model draws their twin lasers coming down, a behaviour it learned from the recordings.
- **The score fades.** After about 10 s the 4-digit score at the top breaks into 1–2 blurry digits. The model never learned to count points; it only copies what the score area looked like.
- **Demons thin out**, as the 30-second test measured: often 1–2 on screen instead of 3.

| 0.1 s after a restart | 16.5 s later |
| --- | --- |
| ![](story/figures/progress_06_human_play_t0.png) | ![](story/figures/progress_06_human_play_t1.png) |

Still to do: measure frames per second, input delay and memory while playing.

## Chapter 5 — Evaluation and report

### 5.1 Freeze

The demo checkpoint is **`runs/diffusion/diff1/best.pt`**. See `runs/diffusion/diff1/FROZEN.md`. Config pointer: `imagination.checkpoint` in `configs/default.yaml`. Do not overwrite this run; new ideas get a new folder.

### 5.2 Metric table (val, 256 starts, recorded actions)

Produced by `scripts/eval.py`. Tracked copy: [eval/diff1_table.md](eval/diff1_table.md). Short write-up: [REPORT.md](REPORT.md).

| Horizon | PSNR ↑ | SSIM ↑ | play_recall ↑ | Ship err ↓ |
| --- | --- | --- | --- | --- |
| 1 | 40.1 dB | 0.983 | 0.83 | 0.22 px |
| 8 | 25.0 dB | 0.906 | 0.42 | 0.69 px |
| 32 | 31.3 dB | 0.881 | 0.27 | 2.05 px |

Control: RIGHT−LEFT **20.6 px** (PASS). Efficiency: **3.58M params, 124 MB, 102 fps** on RX 7800 XT (need 15). Playability: ship obeys 94–98% for 30 s; enemies thin out (peak 62→58 vs real 93).

**Note on PSNR:** at 32 steps PSNR can look “better” than at 8 while play_recall is worse, because an emptier (blacker) dream matches the dark background. Prefer play_recall, ship error, and looking at the pictures.

LPIPS was not measured (optional package; checklist allows dropping it). Numbers above are on **val**. After freeze, the **test** split was run once: SSIM 0.979 / 0.911 / 0.879 and play_recall 0.81 / 0.41 / 0.27 at 1 / 8 / 32 steps (close to val). One-step PSNR on test is lower (26 dB) because those games are busier; SSIM is the more stable score. Tables: [eval/diff1_test_table.md](eval/diff1_test_table.md).

### 5.3 Video materials

| Clip | Path |
| --- | --- |
| Side-by-side progress GIF | `docs/story/figures/progress_01_side_by_side.gif` |
| Human play 54.5 s | `docs/story/figures/progress_06_human_play.mp4` |
| Human play 36.4 s | `docs/story/figures/progress_07_human_play_diff1.mp4` |
| Scripted 30 s sheet | `docs/story/figures/diff_04_longplay_sheet.png` |

### 5.4 Reproduce eval

```bash
.venv/bin/python scripts/eval.py --checkpoint runs/diffusion/diff1/best.pt
```

---

## Chapter 6 — A second game: UpNDown

DemonAttack is frozen. The other downloaded Atari dumps were still sitting in `data/raw/`. KungFuMaster has 14 actions and short, messy episodes. Mario is a different file format. **UpNDown** uses the same JAT parquet layout as DemonAttack, 6 buttons, and long episodes, and it was the other proposal candidate.

We reused the DemonAttack preprocessor (`--game UpNDown`): last JAT channel, 64×64 gray, windows of 16. The pictures are the road, the cars, and the flags. One trap: the generic Atari button list says 3 RIGHT and 4 LEFT. ALE's real UpNDown set is **NOOP, FIRE, UP, DOWN, UPFIRE, DOWNFIRE**. We checked that in `ale_py` and in the recordings (UP and DOWN scroll the road opposite ways; FIRE hops the bright car). Details: [GAME_LOCK_UPNDOWN.md](GAME_LOCK_UPNDOWN.md).

The diffusion memorisation gate passed on this data (16 samples, 0.7% of copy-last). Next is the long train, about 3 hours, in a new folder `runs/diffusion/upndown_diff1`. DemonAttack `diff1` stays untouched.

```bash
.venv/bin/python scripts/train_diffusion.py --config configs/upndown.yaml --run-name upndown_diff1 --epochs 60
```

---

## Appendix A — Plain-language glossary

| Term | Meaning |
| --- | --- |
| **VAE** | "Eyes": squeezes a picture into a few numbers and redraws it |
| **Encoder / decoder** | The squeezing half / the redrawing half |
| **Latent / summary** | The 128 numbers that describe one screen |
| **Dynamics model** | "Imagination": predicts the next summary from the current one plus a key |
| **Training** | Show examples, compare the output with the truth, adjust, repeat |
| **Epoch** | One pass through all the training clips |
| **Loss** | The training error the network tries to lower |
| **MSE / PSNR** | Average pixel error / the same idea on a "quality" scale. Misleading on black screens |
| **play_recall** | Share of the real objects (ship, demons, bullets) that the model draws |
| **play_precision** | Share of what the model draws that is really there |
| **HUD** | Score, ground bar and lives: always on screen, not gameplay |
| **Overfitting a batch** | Asking the model to memorise a few examples, as a sanity check |
| **Posterior collapse** | The summary carries no information, so the decoder draws one average picture |
| **Initialisation** | The random starting values of the network's weights |
| **Gate** | A pass/fail check before moving to the next step |
| **Train / val / test** | Data to learn from / to choose settings / to report at the very end |
| **Diffusion model** | Draws a picture by starting from static and cleaning it step by step |
| **Context** | The last 4 screens and buttons the diffusion model looks at |
| **Denoising step** | One cleaning pass; we use 3 per imagined screen |
| **Dream / rollout** | Letting the model feed on its own drawings, step after step |

## Appendix B — Where things are

| What | Where |
| --- | --- |
| Stage-by-stage training log | [TRAINING_PLAN.md](TRAINING_PLAN.md) |
| Roadmap checklist | [CHECKLIST.md](CHECKLIST.md) |
| Game lock and action labels | [GAME_LOCK.md](GAME_LOCK.md) |
| Second game (UpNDown) | [GAME_LOCK_UPNDOWN.md](GAME_LOCK_UPNDOWN.md) |
| Final eyes (frozen) | `runs/vae/stage4_weighted_full/best.pt` (see `FROZEN.md` there) |
| All VAE runs, including failures | `runs/vae/` (14 runs) |
| Rejected pilots | `checkpoints/rejected/` |
| Imagination runs (World Models) | `runs/dynamics/` (`d3_actions`, `d5_long32`, `d6_mdn`, ...) |
| Diffusion model and runs | `src/diffusion.py`, `scripts/train_diffusion.py`, `runs/diffusion/diff1/` |
| One play interface for all models | `src/world.py` |
| Story figures | `docs/story/figures/`, rebuilt by `scripts/make_story_figures.py` |
| Progress GIFs, strip, chart, recordings | `docs/story/figures/progress_*`, made by `scripts/make_progress_media.py` and `play.py --record` |
| Frozen demo checkpoint | `runs/diffusion/diff1/best.pt` (+ `FROZEN.md`) |
| Eval table | `docs/eval/diff1_table.md` / `scripts/eval.py` |
| Short report | [REPORT.md](REPORT.md) |
| Live viewer | `scripts/view_vae.py` |
