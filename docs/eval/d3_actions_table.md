# Evaluation: `runs/dynamics/d3_actions/best.pt`

Split: **val** · starts: 256 · seed: 0 · 2026-12-20T12:51:53.327547+00:00

## Image quality (recorded actions, open-loop)

| Horizon | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | play_recall ↑ | play_precision ↑ | ship err (px) ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 30.12 | 0.853 | 0.138 | 0.793 | 0.323 | 0.92 |
| 8 | 29.83 | 0.812 | 0.144 | 0.418 | 0.255 | 1.31 |
| 32 | 28.01 | 0.813 | 0.143 | 0.270 | 0.300 | 2.00 |
| 64 | 28.04 | 0.813 | 0.150 | 0.192 | 0.264 | 3.23 |
| 128 | 29.91 | 0.833 | 0.147 | 0.124 | 0.198 | 4.80 |

LPIPS: AlexNet v0.1 (`lpips` package), grey frames repeated to 3 channels.

## Object consistency (30 s scripted play, 16 games; share of frames)

| Failure | Real game | Imagined, 0–10 s | 10–20 s | 20–30 s | Imagined, all |
| --- | --- | --- | --- | --- | --- |
| ship missing | 1.5% | 0.7% | 2.2% | 2.1% | 1.7% |
| extra blobs on ship row (duplicates) | 18.4% | 14.3% | 15.6% | 14.0% | 14.7% |
| ship past a wall (wall-clip) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| no enemies drawn | 0.3% | 44.8% | 44.2% | 29.0% | 39.3% |

Walls: x = 11.0–55.5 px, measured in the real game (ALE) by holding LEFT/RIGHT; ±1 px allowed. Extra blobs include the player's own bullets, so the real game is not 0%.

## Control (val, from scripts/check_dynamics_actions.py)

- RIGHT − LEFT after 8 steps: **19.4 px** (real ≈ 20)
- RIGHTFIRE − LEFTFIRE: **19.4 px**
- Gate (> 8 px both): **PASS**

## Playability (val, 30 s scripted, 16 games, from scripts/autoplay.py)

| Second | Peak | Enemy px | Ship seen | Ship obeys |
| --- | --- | --- | --- | --- |
| 1 | 55 | 96.2 | 95% | 90% |
| 6 | 30 | 20.2 | 98% | 90% |
| 30 | 40 | 25.4 | 100% | 92% |
- Real-game reference: peak 93, enemy px 44.3
- Controllable for the full 30 s (ship obeys stays high); enemies thin out.

## Efficiency (RX 7800 XT play path, batch 1)

| Params | Peak VRAM | ms / frame | FPS | Need |
| --- | --- | --- | --- | --- |
| 3,375,105 | 120 MB | 0.35 | 2849 | 15 |

Device: AMD Radeon RX 7800 XT (`cuda:0`).

