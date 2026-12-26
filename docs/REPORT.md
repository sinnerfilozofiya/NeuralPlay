# NeuralPlay: Learning a Playable Game Engine from Pixels and Actions

**Sina Bagherzadeh Khiavi** · N26120261 · AIE623 Artificial Intelligence · Individual project

In the Atari game *DemonAttack*, you steer a spaceship along the bottom of the screen and fire at enemies above it. When you press Left, the game’s code normally moves the ship and draws the next screen. **Could a neural network learn to do that just by watching recorded games and seeing which buttons were pressed?**

I built NeuralPlay to test that question. It starts with four recorded images, called frames. After that, you choose the actions. The network draws each new frame from your input and the last four images, without running the original game. Unlike a video, it can respond to a different choice each time.

**The ship stayed controllable, but the game lost detail.** In 30-second trials, the ship still responded to steering at the end. Enemies grew sparse and the score became unreadable. The project demonstrates real-time control, but it does not establish that shots, scoring or level completion work as in the original.

![Five moments from a recording and three models. The recurrent outputs blur within a second; diffusion retains a distinct ship at 30 seconds.](report/rollouts.png)

**Figure 1. Follow the ship along the bottom of each row.** The top row is a real recording. The next two models compress each image before predicting movement. The final model, called diffusion, draws pixels directly and keeps the ship distinct. All three models receive the same commands; the recording follows its own. Images are brightened only for print.

### Why this game?

The proposal called for a scrolling level. I chose a fixed screen so I could measure steering without camera movement. The test was how long the player could stay in control, rather than how far the player could travel.

## 1. How the model learned to draw the next screen

### Matching button presses to the right images

Google Cloud’s DQN Replay archive required billing, so I used Hugging Face’s JAT Atari recordings [1]. Each image file stored four successive grayscale frames in what normally would be color and transparency channels. My first reader discarded the newest frame and selected the oldest. That made actions appear three frames late.

I selected the newest frame, resized it from 84 × 84 to 64 × 64 pixels and corrected the button labels by tracking movement and shots. The ship then responded in the next frame. Both versions trained on grayscale.

![Four recorded frames initialize a rolling context. Each keyboard action conditions three denoising steps. The predicted frame goes to the display and back into the next context.](report/loop.png)

**Figure 2. Why errors accumulate.** Each new prediction replaces the oldest frame. After four updates the model sees only its own drawings, so a missing enemy can stay missing.

### Version 1: the ship moved, but the enemies blurred

I first compressed each screen into 128 numbers using a variational autoencoder (VAE) [2]. Because 94% of the screen was black, the first version could get a good overall score while missing almost every moving object. I excluded the scoreboard and measured each frame separately so bright flashes could not dominate the result.

Changing the starting weights and giving bright pixels ten times more weight raised the share of real foreground pixels recovered from 0.8% to 93.6%. But only 39% of the bright pixels it drew were in the right place. The rest often appeared as blur.

![A raw frame, resized input, VAE reconstruction and two-second MDN prediction show increasingly blurred enemies and ship details.](report/detail.png)

**Figure 3. Where the detail disappeared.** Individual enemies remain visible after resizing. Even without predicting any movement, the VAE already blurs them when it redraws the image.

A recurrent network (GRU) learned to predict the next 128 numbers using both recorded states (teacher forcing) and its own predictions (self-rollouts). Giving it button presses reduced ship error after eight frames from 3.9 pixels (`d3_no_actions`) to 1.5 (`d3_actions`). Longer practice sequences (`d5_long32`) dimmed enemies. A mixture density network (MDN, `d6_mdn`) picked one of several possible futures instead of averaging them. Neither approach restored the lost detail.

### Version 2: predicting pixels directly

Instead of compressing each screen, I trained a diffusion network (U-Net) [3, 4] to turn random noise into the next image using recent frames and actions. I corrected a bug that ignored changes in brightness across the whole image. The final model, `diff1`, has 3.58 million learned weights. It refines each image three times: one pass lost the ship, while five or ten did not bring back missing enemies.

## 2. Can the player steer, and does the scene match?

### Does the model respond to the keyboard?

I started from the same screen twice, holding Left in one run and Right in the other. I repeated this for 512 starting screens, keeping the random choices the same in each pair. After eight frames, the two ship positions differed by **20.6 pixels on average**, close to the original game’s 20 pixels. The GRU and MDN reached 19.4 and 18.1 pixels.

![Lower portions of generated screens at steps 1, 3, 6 and 8. The ship moves toward opposite sides under sustained LEFT and RIGHT commands.](report/control.png)

**Figure 4. Opposite commands move the ship apart in half a second.** Steering also worked while firing. This test does not tell us whether a shot hit the correct enemy.

### How long do the pictures match the recording?

I used separate games to choose a model (validation) and to check it afterward (test). From 256 starting points in each set, I replayed the recorded buttons but withheld future images. I compared each prediction with the actual frame. A simple comparison, “Copy last,” keeps the starting picture still.

![Validation LPIPS across five horizons. Diffusion starts at 0.011 and reaches 0.140 at step 128, just below copy-last at 0.151 and the GRU at 0.147.](report/lpips.png)

**Figure 5. Lower means a closer visual match.** LPIPS [5] measures how different the images look. Diffusion was closest at all five times on validation, but its lead narrowed. For this metric alone, I repeated each grayscale image across three channels for AlexNet. This added no color.

### Diffusion results on recorded games

| Frames ahead | Time | PSNR (dB) | SSIM | LPIPS | Recall | Ship error | Test LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.07 s | 39.77 | 0.981 | 0.011 | 82.4% | 0.25 px | 0.010 |
| 8 | 0.53 s | 32.68 | 0.910 | 0.056 | 42.5% | 0.81 px | 0.059 |
| 32 | 2.13 s | 28.79 | 0.880 | 0.107 | 27.9% | 2.04 px | 0.104 |
| 64 | 4.27 s | 28.49 | 0.872 | 0.131 | 21.4% | 2.72 px | 0.125 |
| 128 | 8.53 s | 29.44 | 0.861 | 0.140 | 18.3% | 2.84 px | 0.140 |

Only the last column uses test games. Higher PSNR and SSIM mean closer pixel values and more similar shapes, respectively. Ship error is the horizontal distance from the recorded ship when both ships are visible.

**The ship and the rest of the scene tell different stories.** After 8.5 seconds, the ship was still within three pixels of its recorded position on average. Yet only 18.3% of the recording’s bright play-area pixels were bright in the prediction. That percentage is recall.

## 3. What remained playable?

### Thirty seconds of continuous control

In 16 trials, a script held the controls for 30 seconds while the model drew 15 frames per second. In the final second, **96% of measurable movements followed the command**. That counts only left or right commands when the ship was visible and moved more than a quarter pixel. It does not mean 96% of all commands succeeded.

I also checked how often objects disappeared. The percentages below describe validation frames, not counts of lives lost or enemies destroyed.

| Source | No ship | Extra shapes | Past wall | Empty field |
| --- | ---: | ---: | ---: | ---: |
| Recording | 1.5% | 18.4% | 0.0% | 0.3% |
| VAE + GRU | 1.7% | 14.7% | 0.0% | 39.3% |
| VAE + MDN | 2.3% | 30.8% | 0.0% | 2.1% |
| Diffusion | 5.9% | 9.9% | 0.0% | 2.1% |

The GRU left the area above the ship empty in 39.3% of frames, versus 2.1% for diffusion. But diffusion lost sight of the ship more often. Bullets near the ship can register as extra shapes. I measured wall positions in the original game because the recorded player rarely reached the left edge.

![At video times 12.1 and 24.3 seconds, each generated frame is paired with its own starting score and a magnified crop of the generated score. Several digits disappear.](report/scores.png)

**Figure 6. The score breaks up during human play.** I recorded two keyboard sessions (54.5 and 36.4 seconds) with restarts. Both rows come from the second session. A restart separates them, so compare each predicted score with the starting score in its own row.

### Why I kept the original diffusion model

**Noisy inputs (`diff2`).** I added noise to the four recent frames during training to imitate mistakes. Steering held up, but at 30 seconds the model drew only 4 bright pixels above the ship, down from 16. The recordings averaged 44.

**Hand edits (`diff3_weight_edit`).** I reduced the final layer’s weights by 1% on a copy without retraining. Across four paired runs, the model drew more bright pixels, but fewer landed in the right places: precision at 32 frames fell from 35.6% to 32.7%. Averaging two saved models did the opposite.

### Is it fast enough for live play?

On an AMD Radeon RX 7800 XT, the model generated **103 frames per second** (9.68 ms per frame) and used 126 MiB of peak GPU memory. Play runs at 15 frames per second to match the recordings. Reading input and updating the window took 13.1 ms on average over 290 updates. Including the wait until the next input check gives an estimated 46.5 ms from keypress to window update.

## 4. How to try NeuralPlay and repeat the tests

### Play the demo without training

Extract `NeuralPlay_source.zip` and open a terminal in `NeuralPlay/`. The trained model and 500 short clips are included. I used Linux, Python 3.14 and PyTorch 2.13 with ROCm 10.1 on an AMD Radeon RX 7800 XT. On other hardware, replace the `requirements.txt` command with the appropriate [PyTorch and torchvision installation](https://pytorch.org/get-started/locally/).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install numpy pillow pyarrow pyyaml opencv-python \
  matplotlib pygame-ce huggingface_hub datasets lpips gymnasium ale-py
python scripts/play.py --smoke
python scripts/play.py
```

The first check should print `Smoke OK. 30 steps`, as it did with the extracted ZIP. The last command opens the game. **Watch the left panel** while holding A or D to steer. Press Space to fire, P to pause, R to restart and Q to quit. The right panel shows the starting frame for comparison.

### Rebuild the full dataset and evaluate

The demo clips alone cannot reproduce the tables. Use a separate copy because these commands replace the sample and download data. I split whole games before making 16-frame clips, starting a new clip every eight frames. With seed 0 this gave 22,490 training, 1,999 validation and 1,998 test clips.

```bash
python scripts/download_hf_raw.py demonattack
python scripts/process_data.py --max-frames 200000 --preview
python scripts/eval.py --skip-autoplay
python scripts/eval.py --split test --skip-autoplay
python scripts/eval.py --baseline copy_last
python scripts/play.py --autopilot 20 --latency-log outputs/eval/diff1/latency.json
```

The ZIP omits the VAE needed by the 30-second autoplay comparison. `--skip-autoplay` skips that comparison; other results go to `outputs/eval/`. Steering and autoplay use validation games only.

### Optional: rebuild the models

The earlier models refer to the VAE on the original computer. Rebuild them locally as shown below. After training the VAE, run `python scripts/eval.py` for the full evaluation of `diff1`. The last command trains a separate diffusion model.

```bash
python scripts/train_vae.py --run-name stage4_weighted_full \
  --loss weighted --epochs 50 --patience 8
python scripts/encode_latents.py
python scripts/train_dynamics.py --run-name gru_repeat
python scripts/train_dynamics.py --run-name no_actions_repeat --no-actions
python scripts/train_dynamics.py --run-name mdn_repeat --model mdn \
  --seq-len 33 --rollout-steps 32
python scripts/train_diffusion.py --run-name diffusion_repeat --epochs 60
```

### References

1. JAT Project. [JAT dataset, Atari DemonAttack trajectories](https://huggingface.co/datasets/jat-project/jat-dataset).
2. Ha & Schmidhuber (2018). [Recurrent World Models Facilitate Policy Evolution](https://worldmodels.github.io/). NeurIPS.
3. Alonso et al. (2024). [Diffusion for World Modeling: Visual Details Matter in Atari](https://arxiv.org/abs/2405.12399). NeurIPS.
4. Karras et al. (2022). [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364). NeurIPS.
5. Zhang et al. (2018). [The Unreasonable Effectiveness of Deep Features as a Perceptual Metric](https://arxiv.org/abs/1801.03924). CVPR.
