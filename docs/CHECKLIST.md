# NeuralPlay — roadmap

Work top to bottom. One game only. Do not start a second game, a diffusion model, or a multi-game experiment.

Done means: a person presses keys, the model draws the next frames, and no game executable is running. Drift is fine if it is measured.

## 0. Research protocol

- [ ] Read the cited work and record what this project adopts:
  - **World Models:** encoder/decoder plus action-conditioned recurrent latent dynamics
  - **DQN Replay Dataset:** source gameplay trajectories
  - **Dreamer, DIAMOND, GameNGen:** related-work context only, not implementations to reproduce
- [ ] Write the exact research question and success criteria before choosing results.
- [ ] Fix the data-selection rules, episode-level split, preprocessing, action mapping, and held-out test episodes before training.
- [ ] Define simple baselines: copy the last frame and predict dynamics without actions.
- [ ] Fix metric definitions for reconstruction, one-step prediction, open-loop horizons, control, playability, and efficiency.
- [ ] Make experiments reproducible: saved configuration, random seed, package versions, Git commit, logs, and checkpoints.
- [ ] Change one experimental factor at a time and preserve failed results.
- [ ] Keep the test set untouched until model choices are complete.

## 1. Machine and empty loop

- [x] ROCm 10.1 is installed. PyTorch 2.13.0+rocm10.1.0 is in `.venv` (system Python 3.14, Ubuntu 26.04), built for the RX 7800 XT (`gfx1101`).
- [x] GPU check: `torch.cuda.is_available()` is true, device 0 is `AMD Radeon RX 7800 XT`. Device 1 is the Ryzen integrated graphics; leave it unused.
- [x] Scaffold the repo: `data/`, `src/`, `scripts/`, `configs/`, `checkpoints/`, `runs/`, `outputs/`, `requirements.txt`.
- [x] Fake `scripts/play.py`: shows a processed DemonAttack frame; keys print action ids 0–5 (OpenCV window). Keys are now A/D/Space/Z/C/S for the verified actions.
- [ ] Confirm EVREN H200 credits exist. Do not spend them until the dynamics step.

## 2. Data and game choice

- [x] Raw data via Hugging Face (GCS DQN Replay bucket is 403 without billing). See [DATA.md](DATA.md).
  - Present under `data/raw/`: DemonAttack, UpNDown, KungFuMaster (Atari/JAT), SuperMarioBros (NES world-model set).
  - Still lock **one** game before training; Mario is for inspection/comparison only unless the project scope is formally changed.
- [x] Inspected raw dumps via `scripts/inspect_raw.py` + control panel; DemonAttack shows usable motion.
- [x] **Locked game: DemonAttack** — see [GAME_LOCK.md](GAME_LOCK.md). Do not switch.
- [x] Wrote `src/dataset.py` + `scripts/process_data.py` (64×64 grayscale, windows of 16, stride 8, episode splits).
- [x] Built pilot processed set under `data/processed/DemonAttack/` (~180k train source frames → 22.5k windows; val/test held out by episode).
- [ ] Extra human or random ALE recordings only after the public set loads.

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

Pilot dynamics rejected because they were trained on the blank VAE (see `checkpoints/rejected/dynamics_pilot/REJECTED.md`). Code exists; retrain after Gate A.

- [ ] Train GRU dynamics: `(z_t, a_t, h_t) → z_{t+1}` (`src/models.py` DynamicsGRU).
- [ ] Teacher forcing + **8-step** self-rollouts (`scripts/train_dynamics.py`).
- [ ] Checkpoint under `runs/dynamics/<run_name>/`. EVREN H200 still unused.
- [ ] `scripts/play.py --mode model`: encode start frame → key updates latent → decode → show (no ALE after start).
- [ ] Record about 20 seconds of play, even if it is messy.

## 5. Stay playable longer

- [ ] Measure one-step PSNR, SSIM, and LPIPS.
- [ ] Measure error at horizons 1, 8, and 32 (replay recorded actions from a real start frame).
- [ ] Measure FPS, input-to-display latency, peak VRAM, and parameter count on the 7800 XT.
- [ ] Check control: left, right, and jump move the player as expected. Player, obstacles, and enemies should not vanish, duplicate, or clip through walls.
- [ ] Note how many seconds the level stays controllable.
- [ ] If play dies in about 2 seconds, change **one** thing: more rollout training, a slightly larger GRU, or more diverse actions.
- [ ] If it is blurry but controllable, leave it. Playability beats sharpness.
- [ ] Extra ALE human play only if the model ignores left, right, or jump.

## 6. Report and freeze

- [ ] Freeze one checkpoint.
- [ ] Collect about 1 minute of play video.
- [ ] Collect real vs predicted rollouts.
- [ ] Write the metric table from step 5.
- [ ] Write the failures honestly: drift, ghost enemies, wall clips.
- [ ] Write the short report from the proposal structure (`docs/PROPOSAL.md`).
- [ ] Leave these four scripts runnable: `train_vae.py`, `train_dynamics.py`, `play.py`, `eval.py`.

## If you have to cut

Drop in this order. Stop as soon as the rest still fits.

1. Extra ALE data
2. Horizons longer than 32
3. LPIPS (keep PSNR and SSIM)
4. Step 5 polish — ship the step 4 playable build plus honest numbers

Never drop: the one chosen game, the VAE, the dynamics model, or the play loop without the original engine.
