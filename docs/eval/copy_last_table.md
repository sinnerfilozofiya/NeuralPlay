# Evaluation: `baseline: copy_last`

Split: **val** · starts: 256 · seed: 0 · 2026-12-20T12:55:07.083646+00:00

## Image quality (recorded actions, open-loop)

| Horizon | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | play_recall ↑ | play_precision ↑ | ship err (px) ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 27.82 | 0.920 | 0.033 | 0.465 | 0.459 | 1.47 |
| 8 | 23.95 | 0.844 | 0.093 | 0.091 | 0.078 | 5.60 |
| 32 | 23.29 | 0.833 | 0.132 | 0.070 | 0.059 | 9.38 |
| 64 | 23.32 | 0.826 | 0.149 | 0.064 | 0.062 | 10.77 |
| 128 | 23.86 | 0.829 | 0.151 | 0.057 | 0.042 | 10.44 |

LPIPS: AlexNet v0.1 (`lpips` package), grey frames repeated to 3 channels.

## Object consistency (30 s scripted play, 16 games; share of frames)

| Failure | Real game | Imagined, 0–10 s | 10–20 s | 20–30 s | Imagined, all |
| --- | --- | --- | --- | --- | --- |
| ship missing | 1.5% | 0.0% | 0.0% | 0.0% | 0.0% |
| extra blobs on ship row (duplicates) | 18.4% | 25.0% | 25.0% | 25.0% | 25.0% |
| ship past a wall (wall-clip) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| no enemies drawn | 0.3% | 0.0% | 0.0% | 0.0% | 0.0% |

Walls: x = 11.0–55.5 px, measured in the real game (ALE) by holding LEFT/RIGHT; ±1 px allowed. Extra blobs include the player's own bullets, so the real game is not 0%.

## Control (val, from scripts/check_dynamics_actions.py)

- (missing held-button report)

## Playability (val, 30 s scripted, 16 games, from scripts/autoplay.py)

- (missing autoplay report)
