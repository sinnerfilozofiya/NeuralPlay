# Evaluation: `runs/diffusion/diff1/best.pt`

Split: **val** · starts: 256 · seed: 0 · 2026-12-20T12:51:49.724380+00:00

## Image quality (recorded actions, open-loop)

| Horizon | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | play_recall ↑ | play_precision ↑ | ship err (px) ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 39.77 | 0.981 | 0.011 | 0.824 | 0.858 | 0.25 |
| 8 | 32.68 | 0.910 | 0.056 | 0.425 | 0.476 | 0.81 |
| 32 | 28.79 | 0.880 | 0.107 | 0.279 | 0.365 | 2.04 |
| 64 | 28.49 | 0.872 | 0.131 | 0.214 | 0.351 | 2.72 |
| 128 | 29.44 | 0.861 | 0.140 | 0.183 | 0.296 | 2.84 |

LPIPS: AlexNet v0.1 (`lpips` package), grey frames repeated to 3 channels.

## Object consistency (30 s scripted play, 16 games; share of frames)

| Failure | Real game | Imagined, 0–10 s | 10–20 s | 20–30 s | Imagined, all |
| --- | --- | --- | --- | --- | --- |
| ship missing | 1.5% | 7.8% | 9.0% | 1.0% | 5.9% |
| extra blobs on ship row (duplicates) | 18.4% | 9.8% | 9.6% | 10.3% | 9.9% |
| ship past a wall (wall-clip) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| no enemies drawn | 0.3% | 0.7% | 3.1% | 2.6% | 2.1% |

Walls: x = 11.0–55.5 px, measured in the real game (ALE) by holding LEFT/RIGHT; ±1 px allowed. Extra blobs include the player's own bullets, so the real game is not 0%.

## Control (val, from scripts/check_dynamics_actions.py)

- RIGHT − LEFT after 8 steps: **20.6 px** (real ≈ 20)
- RIGHTFIRE − LEFTFIRE: **20.4 px**
- Gate (> 8 px both): **PASS**

## Playability (val, 30 s scripted, 16 games, from scripts/autoplay.py)

| Second | Peak | Enemy px | Ship seen | Ship obeys |
| --- | --- | --- | --- | --- |
| 1 | 62 | 25.1 | 92% | 94% |
| 6 | 55 | 14.9 | 88% | 98% |
| 30 | 58 | 16.4 | 96% | 96% |
- Real-game reference: peak 93, enemy px 44.3
- Controllable for the full 30 s (ship obeys stays high); enemies thin out.

## Efficiency (RX 7800 XT play path, batch 1)

| Params | Peak VRAM | ms / frame | FPS | Need |
| --- | --- | --- | --- | --- |
| 3,581,313 | 126 MB | 9.68 | 103 | 15 |

Device: AMD Radeon RX 7800 XT (`cuda:0`).

