# Training plan — what goes into a training run

This doc explains each part of training the visual model (the VAE), the choice we made for it, and why. The results log at the bottom records what each stage actually produced.

Rule: one stage at a time. Run it, look at the output, write the result here, then move on. A stage does not feed into the next until its gate passes.

## Why we started over

The first VAE scored PSNR ≈ 30, which normally sounds good, but its reconstructions were nearly blank. DemonAttack frames are mostly black. A model that paints everything black gets a small average pixel error, because the ship and demons are only a few percent of the pixels. Average-error scores like MSE and PSNR cannot tell that model apart from a good one on this game.

So every stage below is judged on **foreground metrics** and the picture grids, not on PSNR.

## 1. Data — what the model sees

- **One sample** = one grayscale frame, 1×64×64, values in [0, 1]. The VAE learns frames one at a time; time and actions only matter later, for the dynamics model.
- **Source:** the processed windows in `data/processed/DemonAttack/{train,val,test}/` (16 frames each). The VAE trainer picks one random frame per window per epoch.
- **Splits are by episode**, so validation frames come from games the model never trained on. We pick settings using **val**. The **test** split stays untouched until the very end.
- **Class imbalance:** most pixels are black background; the ship, demons and bullets are a small foreground share. Stage 0 measures how small.

## 2. Model — the shape of the network

- `ConvVAE` in `src/models.py`: four stride-2 convolutions shrink 64×64 to 4×4, then a 128-number latent vector, then four transposed convolutions grow it back to 64×64. About 3 million parameters.
- The **latent** is the compressed description of a frame. The dynamics model will later predict the next latent instead of the next 4,096 pixels.
- We keep this architecture unless Stage 2 shows it cannot even memorise 64 frames.
- **Initialisation matters here** (found in Stage 3). The layers use Kaiming (ReLU-aware) init and the posterior starts nearly deterministic (`logvar` bias −6). With PyTorch's default init, the tiny differences between frames vanish inside the encoder and the VAE collapses to drawing one average frame.

## 3. Objective — what the loss rewards

The VAE loss has two terms:

- **Reconstruction:** how far the decoded frame is from the real frame.
- **KL term × beta:** keeps the latent close to a standard normal distribution, so nearby latents decode to similar frames. That smoothness helps the dynamics model later. Too much beta blurs detail away, so we keep beta small (0.001).

The change we test: **foreground-weighted reconstruction**. Pixels that are bright in the real frame (above 0.1) count `fg_weight` times more (default 10):

```python
w = 1.0 + (fg_weight - 1.0) * (target > 0.1).float()
recon_loss = (w * (recon - target) ** 2).sum() / w.sum()
```

Without this, the cheapest way to lower the loss is to draw black everywhere.

**Beta warmup:** beta ramps from 0 to its full value over the first epochs, so the KL term does not squash detail before the decoder has learned to draw anything.

## 4. Optimisation — how the weights are updated

- Adam optimiser, learning rate 1e-3, batch size 64, seed 0.
- One **epoch** = one pass over the training windows.
- **Early stopping:** stop when val fg_recall has not improved for 8 epochs, and keep the best checkpoint. "Converged" means the val curve has flattened, not that the train loss is still falling.

## 5. Evaluation — how we decide a model is good

Foreground pixels = real pixels brighter than 0.1.

| Metric | Meaning | Good |
| --- | --- | --- |
| **fg_recall** | Of the real bright pixels, the fraction the reconstruction also draws bright | high (≥ 0.7 to pass) |
| **fg_precision** | Of the pixels the reconstruction draws bright, the fraction that are really bright | high |
| **fg_mse** | Squared error measured only on foreground pixels | low |
| **play_recall** | Per frame: of the real bright pixels **inside the play area** (rows 6–56, HUD excluded), the fraction the reconstruction draws bright. Averaged over frames | high (≥ 0.7 to pass Gate A) |
| **play_precision** | Per frame: of the pixels drawn bright in the play area, the fraction that are really bright. Averaged over frames | high |
| PSNR / MSE | Average error over all pixels | reported, but not trusted on its own |

Why play_recall exists, and why it is averaged per frame:

1. **The HUD dominates foreground.** About 75% of bright pixels are the score (rows 1–5), the ground bar (rows 57–58) and the lives counter (row 59). They appear in every frame, and the pilot VAE scored fg_recall 0.80 just by drawing them. `data/processed/DemonAttack/hud_mask.npy` marks those rows; the play area is rows 6–56. These row bounds come from the train-split per-row foreground profile in `outputs/figures/check_data/report.json`.
2. **Flash frames dominate pooled counts.** When the ship is hit, the screen flashes grey, which makes almost every pixel "foreground". Only about 0.3–0.5% of frames are flashes, but a single one has more bright pixels than a hundred normal frames. Counted pixel by pixel across frames, the pilot got 0.35 recall almost entirely from two flash frames. Averaging per frame gives each frame one vote.

Plus the **picture grids**: real frames, reconstructions, and a colour overlay (green drawn, red missed, blue drawn but not real). If the numbers and the picture disagree, the picture wins and we find out why. That rule caught both problems above.

## 6. Record-keeping — so results can be reproduced

Each run gets its own folder `runs/vae/<run_name>/` with:

- `config.yaml` — every setting used
- `log.csv` — one row per epoch: losses and foreground metrics on train and val
- `grids/` — the real-vs-reconstruction picture per epoch
- `best.pt` — the checkpoint with the best val play_recall

Failed runs are kept, not deleted (see `docs/RESEARCH_PROTOCOL.md`).

## The stages

| Stage | What it does | Gate to pass |
| --- | --- | --- |
| 0 | Data sanity: pixel statistics and a frame grid (no training) | Frames visibly show ship and demons; foreground share > 0 |
| 1 | Add foreground metrics; measure the rejected pilot VAE (no training) | Metrics confirm the pilot failure the pictures show |
| 2 | Overfit one batch of 64 frames | play_recall > 0.9 on that batch |
| 3 | Plain MSE vs weighted loss, 5 epochs each, same seed | Weighted loss clearly beats MSE on val play_recall |
| 4 | Full VAE run with early stopping on val play_recall | Gate A: grids show ship, demons, bullets; val play_recall ≥ 0.7 |

The original plan gated on fg_recall. Stages 0 and 1 showed that fg_recall passes a model that draws only the HUD, so every gate now uses play_recall. fg_recall is still logged.

## Results log

Filled in as each stage runs.

### Stage 0 — data sanity (`scripts/check_data.py`)

Outputs: `outputs/figures/check_data/{frame_grid.png, pixel_histogram.png, hud_mask.png, report.json}`.

| Split | Windows | Pixel range | Foreground share | Play-area foreground share | Flash frames |
| --- | --- | --- | --- | --- | --- |
| train | 22,490 | 0.00–0.93 | 5.81% | 1.38% | 0.30% |
| val | 1,999 | 0.00–0.93 | 5.77% | 1.56% | 0.54% |
| test | 1,998 | 0.00–0.93 | 5.62% | 1.37% | 0.29% |

- The frames look right in every split: score at the top, demons, bullets, and the ship on the ground bar. The three splits have the same pixel histogram.
- No frame is empty, and almost no consecutive frames are identical (0.01–0.02%), so the windows carry motion.
- **Finding:** the things the game is about cover only about 1.4% of the pixels. Most of the "foreground" is HUD. The gates now use play_recall.
- **Finding (affects dynamics and play, not the VAE):** the action shares are NOOP 0.2%, FIRE 0.2%, id 2 0.3%, id 3 27%, id 4 52% and id 5 20%. The ship in DemonAttack cannot move up or down, so labelling ids 2 and 5 UP and DOWN is unlikely to be right. ALE's minimal DemonAttack action set is NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE. See `docs/GAME_LOCK.md`. **Resolved later:** labels verified, and a 3-frame offset was fixed by decoding the newest channel. Data rebuilt; the VAE re-measured on it at play_recall 0.934. See `docs/PROJECT_STORY.md`, Chapter 1.1.
- Gate: **pass**.

### Stage 1 — honest metrics on the rejected pilot VAE (`scripts/diagnose_stage.py --vae-only`)

Measured on 512 val frames. Outputs: `outputs/figures/diagnose/{gate_a_vae_recon.png, report.json}`.

| Metric | Pilot VAE | What it suggests |
| --- | --- | --- |
| PSNR | 30.9 dB | "good" (misleading) |
| fg_recall | 0.80 | "would pass 0.7" (misleading: HUD) |
| play_recall, pooled over pixels | 0.35 | "partial" (misleading: two flash frames) |
| **play_recall, per frame** | **0.008** | **draws nothing that matters** — matches the picture |
| play_precision, per frame | 0.50 | it rarely draws anything in the play area |

- The overlay shows every demon, bullet and the ship in red (missed). Only the score and ground bar are green.
- Gate: **pass**. The metric now agrees with the picture, and it fails the pilot, as it should.

### Stage 2 — overfit one batch (`train_vae.py --overfit-batch 64`)

Same 64 fixed train frames, seed 0, 2,000 steps, batch metrics from the latent mean. One factor changed per run. Folders are under `runs/vae/`.

| Run | Loss | lr | beta | play_recall | fg_recall | PSNR | What happened |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `stage2_overfit_mse` | MSE | 1e-3 | 0.001 | 0.000 | 0.62 | 28.6 | Draws only the ground bar; every reconstruction identical |
| `stage2_overfit_mse_beta0` | MSE | 1e-3 | 0 | 0.000 | 0.00 | 23.1 | First NaN (logvar overflow, now clamped), then a dead all-black output |
| `stage2_overfit_mse_lr1e-4` | MSE | 1e-4 | 0.001 | 0.000 | 0.75 | 31.2 | Draws bar plus a generic "average score"; every reconstruction identical |
| `stage2_overfit_weighted` | weighted ×10 | 1e-3 | 0.001 | **0.972** | 0.99 | 41.3 | Ship, demons and bullets drawn per frame — **memorised** |

- **Finding:** with plain MSE the network cannot memorise even 64 frames. It settles on one average frame and ignores its input, because the objects that matter are about 1.4% of the pixels. Higher PSNR did not mean better reconstructions: the lr 1e-4 run reached 31.2 dB while drawing nothing in the play area.
- **Finding:** the foreground-weighted loss gets out of that minimum and passes in about 1,200 steps. So the architecture has enough capacity, and the loss was the problem.
- **Fix kept:** `logvar` is clamped to [-10, 10] in `ConvVAE.encode`. It only matters when beta ≈ 0.
- Gate: **pass** (with the weighted loss). Stage 3 now checks whether this carries over to unseen val frames.

### Stage 3 — plain MSE vs weighted loss (`train_vae.py --loss {mse,weighted} --epochs 5`)

Every pair uses seed 0, lr 1e-3, beta 0.001 with a 5-epoch linear warmup, and identical data. Only the loss differs within a pair. Metrics are on all 1,999 val windows, with a fixed frame per window. Run folders are under `runs/vae/`.

| Round | Change | Train data | MSE val play_recall | Weighted val play_recall | Picture |
| --- | --- | --- | --- | --- | --- |
| `stage3_*` | — (as planned) | 5k windows, 390 steps | 0.005 | 0.293 | both draw one average frame; weighted adds a smeared band on the ship row |
| `stage3b_full_*` | more steps | 22.5k windows, 1,755 steps | 0.005 | 0.263 | same: identical reconstructions for every frame |
| `stage3c_logvarinit_*` | start posterior std at 0.05 | 22.5k | 0.005 | 0.292 | same |
| `stage3d_kaiming_*` | Kaiming (ReLU-aware) init | 22.5k | 0.005 | **0.705** (still rising) | weighted: blobs for the ship and demons in the right places, blurry; MSE: nothing in the play area |

What went wrong, and how we found it:

1. Both losses first produced **the same reconstruction for every frame**. The overlay showed it, even while the weighted run's play_recall looked like 0.29.
2. Measuring the encoder showed **posterior collapse**: the latent mean barely changed between frames (std 0.003), while the sampling noise had std ≈ 0.8. The decoder was receiving noise, so drawing the average frame was its best option.
3. Lowering the noise at init (round 3c) did not help. The encoder itself was not separating frames.
4. Measuring the untrained network showed why. **PyTorch's default init shrinks the signal about 2× per ReLU layer.** Frames differ in only a few sprite pixels, so after 4 conv layers that difference had shrunk from 0.018 to 0.0003. Kaiming init (`ConvVAE._init_weights`) keeps it 62× larger at the start (signal-to-noise 0.34 instead of 0.005).
5. After the fix, the latent varies by 0.54 across frames in the weighted run (noise 0.70), so it carries real information.

- **Finding:** two fixes were needed together. Kaiming init lets the encoder tell frames apart, and the foreground-weighted loss makes drawing the small objects worth it. With the init fix alone, MSE still settles on HUD only (fg_recall 0.79, PSNR 30.0, play_recall 0.005).
- **Kept:** weighted loss (fg_weight 10), Kaiming init, `logvar` bias −6 at init (harmless, slightly faster start), and beta warmup over 5 epochs.
- Gate: **pass** — weighted beats MSE on val play_recall (0.705 vs 0.005) and in the picture.
- Re-check: Stage 2 still passes with the new init (`stage2_overfit_weighted_kaiming`: play_recall 0.980, play_precision 0.943 after 2,000 steps).

### Stage 4 — full run and Gate A (`runs/vae/stage4_weighted_full/`)

Weighted loss, Kaiming init, up to 50 epochs, early stopping with patience 8 on val play_recall. Epochs 1–5 match `stage3d_kaiming_weighted` exactly, so runs are reproducible with the same seed.

| Epoch | val play_recall | val play_precision | val fg_recall | val PSNR |
| --- | --- | --- | --- | --- |
| 1 | 0.336 | 0.231 | 0.850 | 27.5 |
| 5 | 0.705 | 0.315 | 0.929 | 30.1 |
| 10 | 0.901 | 0.370 | 0.975 | 31.1 |
| **14 (best.pt)** | **0.934** | 0.381 | 0.985 | 31.4 |
| 22 (stopped) | 0.928 | 0.476 | 0.981 | 33.8 |

Gate A, re-measured with `diagnose_stage.py` on a different set of 512 val frames using the latent mean:

| Metric | Rejected pilot | Stage 4 VAE |
| --- | --- | --- |
| PSNR | 30.9 | 31.4 |
| fg_recall | 0.81 | 0.99 |
| **play_recall** | **0.008** | **0.936** |
| play_precision | 1.00 (draws almost nothing) | 0.39 |

- **Takeaway:** PSNR is nearly the same for a blank model and a working one. Only the foreground metrics and the picture tell them apart.
- **Picture** (`outputs/figures/diagnose_stage4/gate_a_vae_recon.png`, `gate_a_zoom.png`): the ship and every demon are drawn in the right place, with almost nothing missed. The reconstructions are blurry: demons are soft blobs without wing detail, lasers are wide streaks, the score is generic digits, and a few single-pixel bullets are missed.
- **Precision caveat:** about 60% of the bright pixels drawn in the play area are blur halos around real objects (blue in the overlay). Choosing by recall alone slightly favours this. Epoch 22 has the same recall with higher precision (0.48 vs 0.38). We kept epoch 14 because that was the selection rule fixed before the run.
- Gate A: **pass** (play_recall 0.936 ≥ 0.7, and the objects are in the right places). Frozen in `runs/vae/stage4_weighted_full/FROZEN.md`; `configs/default.yaml` `visual.checkpoint` points to it.

Options for later, one factor at a time, only if dynamics or play shows the blur matters: select on F1 (recall and precision together), or try a lower fg_weight (e.g. 5) to reduce halos.
