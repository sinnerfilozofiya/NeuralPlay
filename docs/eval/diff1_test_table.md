# Evaluation: `runs/diffusion/diff1/best.pt`

Split: **test** · starts: 256 · seed: 0 · 2026-12-20T12:53:55.878880+00:00

## Image quality (recorded actions, open-loop)

| Horizon | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | play_recall ↑ | play_precision ↑ | ship err (px) ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 40.07 | 0.984 | 0.010 | 0.818 | 0.861 | 0.19 |
| 8 | 26.19 | 0.908 | 0.059 | 0.430 | 0.481 | 0.67 |
| 32 | 31.55 | 0.882 | 0.104 | 0.268 | 0.359 | 1.70 |
| 64 | 30.68 | 0.874 | 0.125 | 0.226 | 0.341 | 2.52 |
| 128 | 29.40 | 0.859 | 0.140 | 0.188 | 0.291 | 2.95 |

LPIPS: AlexNet v0.1 (`lpips` package), grey frames repeated to 3 channels.

## Object consistency (30 s scripted play, 16 games; share of frames)

| Failure | Real game | Imagined, 0–10 s | 10–20 s | 20–30 s | Imagined, all |
| --- | --- | --- | --- | --- | --- |
| ship missing | 0.9% | 0.4% | 2.4% | 4.7% | 2.5% |
| extra blobs on ship row (duplicates) | 17.6% | 10.7% | 9.6% | 9.2% | 9.8% |
| ship past a wall (wall-clip) | 0.0% | 0.1% | 0.0% | 0.0% | 0.0% |
| no enemies drawn | 0.4% | 1.5% | 1.5% | 3.4% | 2.1% |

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
| 3,581,313 | 126 MB | 9.61 | 104 | 15 |

Device: AMD Radeon RX 7800 XT (`cuda:0`).

