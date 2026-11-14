# Game lock

**Locked game:** DemonAttack  
**Locked at:** 2026-11-14  
**Source:** Hugging Face `jat-project/jat-dataset` → `atari-demonattack`  
**Local raw path:** `data/raw/DemonAttack/jat/atari-demonattack/`

## Why DemonAttack

- Matches the Atari scope in the proposal
- Smallest clean Atari dump among the downloads (~663 MB, 20 episodes)
- Long episodes with visible motion after grayscale decode
- Inspection artifacts under `outputs/figures/inspect/`

## Do not switch

UpNDown, KungFuMaster, and SuperMarioBros stay in `data/raw/` for reference only. Training, processing, and play use **DemonAttack** only unless this lock file is explicitly revised.

## Action set (discrete IDs in the JAT dump)

Observed IDs: `0 … 5`. Working labels for logging / keyboard (ALE-style hints; confirm against ALE if evaluating with the emulator later):

| ID | Hint |
| --- | --- |
| 0 | NOOP |
| 1 | FIRE |
| 2 | UP |
| 3 | RIGHT |
| 4 | LEFT |
| 5 | DOWN |

## Preprocessing contract

- Decode JAT PNG as grayscale (channel 0 of the stored RGB pack)
- Resize to **64×64**
- Contiguous windows of **16** frames; stride **8**
- Windows never cross episode boundaries
- Split **by episode**: keep JAT `test-*.parquet` episodes as held-out test; split remaining train episodes into train / val (90 / 10 by episode count, seeded)
