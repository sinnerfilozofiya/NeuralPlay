# NeuralPlay

**Learning a playable game engine from pixels and actions** — AIE623 (Artificial Intelligence) course project.

At play time the original engine is gone. A compact neural model reads player actions and draws the next frames of the Atari game **DemonAttack**.

![Real game vs our three imaginations, same start and same buttons](docs/story/figures/progress_01_side_by_side.gif)

*Left to right: the real game (recorded), then version 1 (VAE + GRU, fog), version 1b (VAE + MDN, smudges) and version 2 (our diffusion model, crisp). All three models get the same 4 real start screens and the same buttons. The full progress record is in [docs/PROJECT_STORY.md](docs/PROJECT_STORY.md#progress-at-a-glance).*

## Goal

Build a complete prototype: data → visual model → action-conditioned dynamics → real-time play loop → measured evaluation.

Success means a person can sit at the machine, press keys, and the learned model draws the next frames with **no game executable running**. Drift after a few seconds is acceptable if it is measured honestly.

This is **not** a multi-game model or a commercial replacement. Scope stays at one game.

## Approach (short)

1. **Data** — DemonAttack trajectories from the public JAT Atari dataset (Hugging Face), 64×64 grayscale, 6 actions.
2. **Version 1, World Models (proposed method)** — a convolutional VAE turns each screen into 128 numbers. A GRU (or a mixture-density GRU) predicts the next 128 numbers from the button. It is controllable but foggy; we measured that the 128-number squeeze is the limit.
3. **Version 2, diffusion (improvement)** — our own small U-Net (3.6M parameters, inspired by DIAMOND). It looks at the last 4 screens and buttons and draws the next screen from static in 3 cleaning steps. It is sharp, the ship obeys about 95% of the time, and it runs at about 98 frames/s on an RX 7800 XT.
4. **Play** — start from 4 real screens, then only the model runs; hold keys to play at 15 steps per second (`scripts/play.py`, with `--record` to capture video).
5. **Eval** — multi-horizon dreams, held-button control test, 30-second scripted-play health (sharpness, enemies, ship obeys), FPS / latency / VRAM.

## Try it

```bash
.venv/bin/python scripts/play.py                                          # frozen diff1 from config
.venv/bin/python scripts/eval.py                                          # metric table
.venv/bin/python scripts/play.py --dynamics-checkpoint runs/diffusion/diff1/best.pt
```

Hold A/D or the arrow keys to move and Space to fire. P pauses, R restarts from a new real moment, and Q quits. Add `--record my_session` to save `my_session.mp4` and `my_session.gif`.

A human playing the diffusion model (`diff1`):

| 54.5 s | 36.4 s |
| --- | --- |
| ![](docs/story/figures/progress_06_human_play.gif) | ![](docs/story/figures/progress_07_human_play_diff1.gif) |

Scripted player, same start for both versions:

| Diffusion (version 2) | VAE + MDN (version 1) |
| --- | --- |
| ![](docs/story/figures/progress_04_play_window_diffusion.gif) | ![](docs/story/figures/progress_05_play_window_mdn.gif) |

## Docs

| Doc | What it is |
| --- | --- |
| [docs/PROPOSAL.md](docs/PROPOSAL.md) | Problem, method, evaluation, contribution (from the AIE623 proposal) |
| [docs/REPORT.md](docs/REPORT.md) | **Short course report** + frozen checkpoint results |
| [docs/eval/diff1_table.md](docs/eval/diff1_table.md) | Frozen `diff1` metrics on val; also `diff1_test_table.md`, GRU, MDN |
| [docs/PLAN.md](docs/PLAN.md) | Week-by-week starting plan through the December deadline |
| [docs/PROJECT_STORY.md](docs/PROJECT_STORY.md) | **Central record**: what we built, what broke, how we fixed it (source for the paper and video) |
| [docs/TRAINING_PLAN.md](docs/TRAINING_PLAN.md) | Stage-by-stage training settings and results log |
| [docs/CHECKLIST.md](docs/CHECKLIST.md) | Ordered roadmap to tick off, with no dates |
| [docs/RESEARCH_PROTOCOL.md](docs/RESEARCH_PROTOCOL.md) | Reproducibility, data, baselines, and evaluation rules |
| [docs/DATA.md](docs/DATA.md) | How to download raw data (Hugging Face, no GCS billing) |
| [docs/GAME_LOCK.md](docs/GAME_LOCK.md) | Locked game (DemonAttack) and preprocessing contract |
| [outputs/figures/inspect/index.html](outputs/figures/inspect/index.html) | Raw-data control panel (serve with `./scripts/serve_inspect_panel.sh`) |

## Layout

```text
NeuralPlay/
  data/raw/                 # dataset downloads (gitignored)
  data/processed/           # 64x64 episode windows (gitignored)
  src/models.py             # version 1: VAE, GRU and MDN dynamics
  src/diffusion.py          # version 2: diffusion world model (U-Net + EDM sampler)
  src/world.py              # one play interface for every model
  src/metrics.py src/dataset.py
  scripts/train_vae.py scripts/train_dynamics.py scripts/train_diffusion.py
  scripts/check_dynamics_actions.py   # held-button control test
  scripts/autoplay.py                 # 30-second scripted-play test
  scripts/play.py                     # live play + recording
  scripts/make_progress_media.py scripts/make_story_figures.py
  docs/story/figures/       # figures, GIFs and recordings used in the docs
  configs/default.yaml
  checkpoints/ runs/ outputs/
  requirements.txt
```

## Definition of done

Demo video + metric table + short report. Freeze one checkpoint. Keep `train_vae.py`, `train_dynamics.py`, `train_diffusion.py` and `play.py` runnable.

## Sources used for this documentation

Local drafts under `~/Desktop/hacettepe-studies/AI/`:

- `AIE623_proposal_neuralplay.md` — course proposal
- `NEURALPLAY_PLAN.md` — week plan (due December 2026)
- supporting scripts: `download_atari_data.sh`, `make_neuralplay_proposal.py`
