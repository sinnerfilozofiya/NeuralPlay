# Evaluation: `runs/dynamics/d6_mdn/best.pt`

Split: **val** · starts: 256 · seed: 0 · 2026-12-20T12:52:03.213948+00:00

## Image quality (recorded actions, open-loop)

| Horizon | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | play_recall ↑ | play_precision ↑ | ship err (px) ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 29.77 | 0.835 | 0.142 | 0.736 | 0.298 | 1.34 |
| 8 | 27.75 | 0.739 | 0.177 | 0.356 | 0.173 | 2.29 |
| 32 | 26.49 | 0.735 | 0.185 | 0.313 | 0.149 | 2.57 |
| 64 | 26.24 | 0.723 | 0.195 | 0.291 | 0.157 | 3.39 |
| 128 | 27.39 | 0.720 | 0.192 | 0.260 | 0.117 | 3.25 |

LPIPS: AlexNet v0.1 (`lpips` package), grey frames repeated to 3 channels.

## Object consistency (30 s scripted play, 16 games; share of frames)

| Failure | Real game | Imagined, 0–10 s | 10–20 s | 20–30 s | Imagined, all |
| --- | --- | --- | --- | --- | --- |
| ship missing | 1.5% | 1.9% | 2.2% | 2.7% | 2.3% |
| extra blobs on ship row (duplicates) | 18.4% | 29.8% | 30.6% | 32.2% | 30.8% |
| ship past a wall (wall-clip) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| no enemies drawn | 0.3% | 3.5% | 1.5% | 1.3% | 2.1% |

Walls: x = 11.0–55.5 px, measured in the real game (ALE) by holding LEFT/RIGHT; ±1 px allowed. Extra blobs include the player's own bullets, so the real game is not 0%.

## Control (val, from scripts/check_dynamics_actions.py)

- RIGHT − LEFT after 8 steps: **18.1 px** (real ≈ 20)
- RIGHTFIRE − LEFTFIRE: **17.4 px**
- Gate (> 8 px both): **PASS**

## Playability (val, 30 s scripted, 16 games, from scripts/autoplay.py)

| Second | Peak | Enemy px | Ship seen | Ship obeys |
| --- | --- | --- | --- | --- |
| 1 | 59 | 112.1 | 88% | 74% |
| 6 | 60 | 152.6 | 88% | 65% |
| 30 | 61 | 147.3 | 79% | 56% |
- Real-game reference: peak 93, enemy px 44.3
- Controllable for the full 30 s (ship obeys stays high); enemies thin out.

## Efficiency (RX 7800 XT play path, batch 1)

| Params | Peak VRAM | ms / frame | FPS | Need |
| --- | --- | --- | --- | --- |
| 3,835,649 | 122 MB | 0.62 | 1603 | 15 |

Device: AMD Radeon RX 7800 XT (`cuda:0`).

