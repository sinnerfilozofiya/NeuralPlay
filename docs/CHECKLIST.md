# NeuralPlay — roadmap

Work top to bottom. One game only. Do not start a second game or a multi-game experiment.

A diffusion model was added after the World Models version was finished and measured (section 4b). The proposal's method is still fully built and reported.

Done means: a person presses keys, the model draws the next frames, and no game executable is running. Drift is fine if it is measured.

## 0. Research protocol

- [x] Read the cited work and record what this project adopts (see [REPORT.md](REPORT.md) sections 3 and 5):
  - **World Models:** encoder/decoder plus action-conditioned recurrent latent dynamics
  - **DQN Replay Dataset:** source gameplay trajectories (taken from the JAT copy on Hugging Face; see [DATA.md](DATA.md))
  - **Dreamer, DIAMOND, GameNGen:** related-work context only, not implementations to reproduce. Version 2 follows the DIAMOND recipe, written from scratch at a small size; context noise follows GameNGen.
- [x] Write the exact research question and success criteria before choosing results ([PROPOSAL.md](PROPOSAL.md), [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md)).
- [x] Fix the data-selection rules, episode-level split, preprocessing, action mapping, and held-out test episodes before training ([GAME_LOCK.md](GAME_LOCK.md), `src/dataset.py`).
- [x] Define simple baselines: copy the last frame (`scripts/eval.py --baseline copy_last`, `docs/eval/copy_last_table.md`) and predict dynamics without actions (`d3_no_actions`).
- [x] Fix metric definitions for reconstruction, one-step prediction, open-loop horizons, control, playability, and efficiency (`src/metrics.py`, `scripts/eval.py`).
- [x] Make experiments reproducible: every run folder has `config.yaml` (seed, torch version, Git commit, command), `log.csv` and checkpoints; packages in `requirements.txt`.
- [x] Change one experimental factor at a time and preserve failed results (`checkpoints/rejected/`, `runs/diffusion/diff2`, `runs/diffusion/diff3_weight_edit`).
- [x] Keep the test set untouched until model choices are complete. Final `diff1` test numbers: `docs/eval/diff1_test_table.md`.

## 1. Machine and empty loop

- [x] ROCm 10.1 is installed. PyTorch 2.13.0+rocm10.1.0 is in `.venv` (system Python 3.14, Ubuntu 26.04), built for the RX 7800 XT (`gfx1101`).
- [x] GPU check: `torch.cuda.is_available()` is true, device 0 is `AMD Radeon RX 7800 XT`. Device 1 is the Ryzen integrated graphics; leave it unused.
- [x] Scaffold the repo: `data/`, `src/`, `scripts/`, `configs/`, `checkpoints/`, `runs/`, `outputs/`, `requirements.txt`.
- [x] Fake `scripts/play.py`: shows a processed DemonAttack frame; keys print action ids 0–5 (OpenCV window). Keys are now A/D/Space/Z/C/S for the verified actions.
- [x] ~~Confirm EVREN H200 credits exist.~~ Not needed: all training ran on the RX 7800 XT.

## 2. Data and game choice

- [x] Raw data via Hugging Face (GCS DQN Replay bucket is 403 without billing). See [DATA.md](DATA.md).
  - Present under `data/raw/`: DemonAttack, UpNDown, KungFuMaster (Atari/JAT), SuperMarioBros (NES world-model set).
  - Still lock **one** game before training; Mario is for inspection/comparison only unless the project scope is formally changed.
- [x] Inspected raw dumps via `scripts/inspect_raw.py` + control panel; DemonAttack shows usable motion.
- [x] **Locked game: DemonAttack** — see [GAME_LOCK.md](GAME_LOCK.md). Do not switch.
- [x] Wrote `src/dataset.py` + `scripts/process_data.py` (64×64 grayscale, windows of 16, stride 8, episode splits).
- [x] Built pilot processed set under `data/processed/DemonAttack/` (~180k train source frames → 22.5k windows; val/test held out by episode).
- [x] ~~Extra human or random ALE recordings~~ Not needed: control works on the public recordings (20.6 px gap). ALE is used only to measure the real ship's walls for the consistency check.

## 3. Visual model

Pilot VAE rejected: PSNR ≈ 30 but reconstructions were nearly blank (see `checkpoints/rejected/vae_pilot/REJECTED.md`). Redo in stages, following [TRAINING_PLAN.md](TRAINING_PLAN.md).

- [x] Stage 0: data sanity (`scripts/check_data.py`), with frame stats and a grid. Found that the HUD dominates foreground and that the action labels are suspect.
- [x] Stage 1: foreground metrics (fg_recall, fg_precision, fg_mse, play_recall) in `src/metrics.py` and `scripts/diagnose_stage.py`. Pilot play_recall = 0.008.
- [x] Stage 2: overfit one batch of 64 frames (play_recall 0.98, weighted loss; MSE fails).
- [x] Stage 3: plain MSE vs foreground-weighted loss, 5 epochs each, same seed. Also found and fixed posterior collapse from the default init (Kaiming init).
- [x] Stage 4: full VAE run `runs/vae/stage4_weighted_full/`, early stop at epoch 22, best epoch 14.
- [x] Gate A: val play_recall 0.936; ship and demons drawn in the right places, blurry. Frozen; `visual.checkpoint` points to it.
- [x] Stayed at 64×64; no architecture jump (only init changed).
- [x] Before dynamics: confirmed the DemonAttack action labels (`scripts/check_actions.py`). Found and fixed a 3-frame offset: frames were decoded from the oldest channel of the JAT 4-frame stack. Data rebuilt; the VAE is still valid (play_recall 0.934).

## 4. Dynamics and first playable

Pilot dynamics rejected because they were trained on the blank VAE (see `checkpoints/rejected/dynamics_pilot/REJECTED.md`). Retrained after Gate A.

- [x] Train GRU dynamics: `(z_t, a_t, h_t) → z_{t+1}` (`runs/dynamics/d3_actions`), plus the no-actions baseline (`d3_no_actions`).
- [x] Teacher forcing + **8-step** self-rollouts; a 32-step variant (`d5_long32`) and an MDN (`d6_mdn`).
- [x] Checkpoints under `runs/dynamics/<run_name>/`. EVREN H200 still unused.
- [x] `scripts/play.py`: continuous play with held keys (pygame), no ALE after the start.
- [x] Held-button control test (`scripts/check_dynamics_actions.py`) and 30-second scripted play (`scripts/autoplay.py`).
- [x] Diagnosis: the VAE's 128-number squeeze is the limit (fog). DIAMOND reference measured on the same test.

## 4b. Diffusion world model (improvement)

- [x] `src/diffusion.py`: U-Net + EDM, 4 context frames + 4 actions, 3 sampling steps (3.6M params, about 98 fps).
- [x] Memorisation gate passed (3.3% of copy-last) after fixing the offset-noise scaling bug.
- [x] Full run `runs/diffusion/diff1` (best check 49, val loss 0.0018).
- [x] Control test: 20.6 px RIGHT-vs-LEFT gap (real ≈ 20). 30-second play: crisp, ship obeys 90–99%.
- [x] All tools load any model through `src/world.py`.
- [x] Progress media: side-by-side GIF, strip, health chart, play-window recordings (`scripts/make_progress_media.py`, `play.py --record`).
- [x] Tried context-noise run `diff2` (`--context-noise 0.1 --init diff1`): ship still good, enemies **worse** on 30 s play. Keep `diff1`.
- [x] Optional further quality deferred: froze `diff1` for the report (`diff2` context-noise made enemies worse).
- [x] Record about 20–60 seconds of human play: `progress_06_human_play` (54.5 s) and `progress_07_human_play_diff1` / `my_play` (36.4 s).

## 5. Stay playable longer

- [x] Measure one-step / multi-horizon PSNR, SSIM and LPIPS (`scripts/eval.py`; LPIPS via the `lpips` package).
- [x] Error at horizons 1, 8, 32, 64 and 128 (recorded actions from a real start), plus 30 s scripted play.
- [x] FPS, peak VRAM, parameter count on the 7800 XT (103 fps, 126 MB, 3.58M). Input-to-display measured: 13 ms from key read to screen, 47 ms mean / 81 ms worst from key press at 15 fps (`play.py --latency-log`).
- [x] Control: LEFT/RIGHT(/FIRE) — 20.6 px gap; ship obeys 94–98% over 30 s. (No jump in DemonAttack.)
- [x] Controllable for the measured 30 s; enemies thin out (honest limit). Object consistency: no wall-clips (walls measured in ALE); ship vanishes in 5.9% of frames (`scripts/eval.py`).
- [x] Foggy World Models path left as comparison; playability kept via diffusion.
- [x] Extra ALE data not required for control (buttons already work).

## 6. Report and freeze

- [x] Freeze one checkpoint: `runs/diffusion/diff1/best.pt` (+ `FROZEN.md`).
- [x] Collect about 1 minute of play video (54.5 s + 36.4 s human sessions).
- [x] Collect real vs predicted rollouts (story figures + autoplay sheets).
- [x] Write the metric table: `docs/eval/diff1_table.md`, `outputs/eval/diff1/`.
- [x] Write the failures honestly (story + report).
- [x] Short report: [REPORT.md](REPORT.md) (from proposal structure).
- [x] Scripts runnable: `train_vae.py`, `train_dynamics.py`, `train_diffusion.py`, `play.py`, `eval.py`.

## If you have to cut

Drop in this order. Stop as soon as the rest still fits.

1. Extra ALE data
2. Horizons longer than 32
3. LPIPS (keep PSNR and SSIM)
4. Step 5 polish — ship the step 4 playable build plus honest numbers

Never drop: the one chosen game, the VAE, the dynamics model, or the play loop without the original engine.

## 7. Second game (after DemonAttack freeze)

DemonAttack stays frozen. This is an extra experiment, not a replacement.

- [x] Pick UpNDown (same JAT format, 6 actions). See [GAME_LOCK_UPNDOWN.md](GAME_LOCK_UPNDOWN.md).
- [x] Process windows, HUD mask, action check. ALE minimal set is NOOP/FIRE/UP/DOWN/UPFIRE/DOWNFIRE.
- [x] Memorisation gate PASS (0.7% of copy-last). Next: diffusion train `upndown_diff1` (~3 h). Command in the game-lock note.
- [ ] Play with W/S/Space; then UpNDown-specific eval (car, not ship_x).
