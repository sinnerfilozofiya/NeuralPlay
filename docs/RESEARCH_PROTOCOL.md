# NeuralPlay — research protocol

This document defines how NeuralPlay will be conducted as a reproducible implementation study. Decisions are recorded before final experiments so results are not selected after seeing the test set.

## Relationship to prior work

- **Ha and Schmidhuber (2018), World Models:** primary design precedent. NeuralPlay adopts a visual encoder/decoder and action-conditioned recurrent latent dynamics. It does not reproduce their controller-training experiment or claim an exact replication.
- **Agarwal et al. (2020), DQN Replay Dataset:** primary public data source.
- **Dreamer (2020, 2023):** related latent world-model research, but its policy-learning system is outside this project's scope.
- **DIAMOND (2024) and GameNGen (2025):** evidence that learned interactive game simulators are possible. Their diffusion-based scale and architectures are outside this project's scope.

The proposed method was implemented first: one Atari game, convolutional VAE, GRU/MDN dynamics, human play after the engine is removed. After that version was measured and found foggy, a compact diffusion world model was added as a measured improvement. Both are reported. Data source: Hugging Face JAT Atari dump (DQN Replay Google bucket returned 403 without billing). Frames are 64×64 grayscale.

## Research question

Can a compact model learned from frames and discrete actions remain recognisable, controllable, and interactive for a measurable period on one side-scrolling Atari stage after the original engine is removed?

## Reproducibility rules

Every experiment must save:

- configuration and random seed
- dataset version and split identifier
- source-code Git commit
- Python and package versions
- model parameter count
- training and validation curves
- checkpoint and evaluation output
- notes about failures or interruptions

Use deterministic episode lists for train, validation, and test splits. Never move episodes between splits to improve a result.

## Data protocol

1. Define the game-selection criteria before inspecting model results: clear action effect, manageable visual complexity, and sufficiently long episodes.
2. Record the dataset source, run/shard identifiers, download date, and checksums.
3. Preserve raw data unchanged.
4. Derive processed data with a versioned script.
5. Keep windows contiguous and within one episode.
6. Fit preprocessing using training data only.
7. Use validation episodes for model choices. Use held-out test episodes only for final reporting.
8. Record the exact discrete action mapping used by both training and play.

## Baselines

Evaluate these before claiming the learned dynamics are useful:

1. **Last-frame baseline:** predict that the next frame is unchanged.
2. **Action-agnostic baseline:** use the same dynamics model without the action input.
3. **Proposed model:** action-conditioned latent dynamics with short self-rollout training.

These baselines test whether the model predicts meaningful change and whether it actually uses player input.

## Evaluation protocol

- **Reconstruction:** evaluate the frozen visual model on held-out frames.
- **One-step prediction:** PSNR, SSIM, and LPIPS on held-out transitions.
- **Open-loop stability:** begin from one real frame, replay recorded actions, and report horizons 1, 8, and 32 without injecting later real frames.
- **Control:** compare action-conditioned behavior against the action-agnostic baseline and inspect expected movement.
- **Playability:** report controllable duration or progress under a documented human-play procedure.
- **Efficiency:** FPS, input-to-display latency, peak VRAM, and parameter count on the RX 7800 XT.

Report the number of evaluated episodes or sequences and summarize variation, not only the best example. Keep representative successes and failures.

## Experiment discipline

1. Run a small end-to-end pilot before expensive training.
2. Choose model settings using validation results.
3. Change one factor at a time.
4. Do not silently discard failed runs.
5. Freeze code, configuration, checkpoint, and test split before final evaluation.
6. Report limitations and deviations from this protocol.

