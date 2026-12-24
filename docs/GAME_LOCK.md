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

DemonAttack stays the locked course game. UpNDown is a **second-game experiment** after the DemonAttack freeze; see [GAME_LOCK_UPNDOWN.md](GAME_LOCK_UPNDOWN.md). KungFuMaster and SuperMarioBros stay in `data/raw/` for reference only. Do not overwrite `runs/diffusion/diff1`.

## Action set (discrete IDs in the JAT dump)

Observed IDs: `0 … 5`. **Verified** from the recordings with `scripts/check_actions.py`, which measures ship motion and new lasers after each action. They match ALE's minimal action set for DemonAttack.

| ID | Action | Key in `play.py` | Ship moves left / right next frame | New laser | Share of train data |
| --- | --- | --- | --- | --- | --- |
| 0 | NOOP | S | 13% / 17% | 1% | 0.2% |
| 1 | FIRE | Space | 13% / 28% | 15% | 0.2% |
| 2 | RIGHT | D | 2% / **85%** | 8% | 0.3% |
| 3 | LEFT | A | **91%** / 7% | 12% | 27% |
| 4 | RIGHTFIRE | C | 7% / **86%** | 22% | 52% |
| 5 | LEFTFIRE | Z | **92%** / 6% | 24% | 20% |

The first labels (2 UP, 3 RIGHT, 4 LEFT, 5 DOWN) were wrong; the ship cannot move up or down. The recordings come from an agent that fires almost all the time, so NOOP, FIRE and RIGHT without fire are rare (under 1% together). The dynamics model will see few examples of them.

## Preprocessing contract

- Decode JAT PNG as grayscale from the **last channel** of the RGBA image. JAT stores 4 stacked frames, oldest first. Channel 0, which the first version used, is 3 steps old, so actions seemed to act 3 frames late. The old data is kept in `data/processed/DemonAttack_ch0_oldest/`.
- Resize to **64×64**
- Contiguous windows of **16** frames; stride **8**
- Windows never cross episode boundaries
- Split **by episode**: keep JAT `test-*.parquet` episodes as held-out test; split remaining train episodes into train / val (90 / 10 by episode count, seeded)
