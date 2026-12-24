# NeuralPlay — raw data

## Preferred path (no Google Cloud billing)

The original Google bucket `gs://atari-replay-datasets/dqn/` now returns **403** without a billed GCP account. Use Hugging Face instead.

```bash
source .venv/bin/activate
pip install huggingface_hub datasets pyarrow   # already in the project env if you used requirements updates
python scripts/download_hf_raw.py --all
# or pick games:
python scripts/download_hf_raw.py demonattack upndown mario
```

| Local folder | Source | Notes |
| --- | --- | --- |
| `data/raw/DemonAttack/jat/` | [jat-project/jat-dataset](https://huggingface.co/datasets/jat-project/jat-dataset) `atari-demonattack` | Proposal candidate (~0.7 GB) |
| `data/raw/UpNDown/jat/` | same repo `atari-upndown` | Proposal candidate (~3.3 GB) |
| `data/raw/SuperMarioBros/smb_worldmodel/` | [DylanRiden/smb-worldmodel-data](https://huggingface.co/datasets/DylanRiden/smb-worldmodel-data) | NES SMB frames + 8-button actions (~0.3 GB zip, extracted) |
| `data/raw/KungFuMaster/jat/` | same JAT repo `atari-kungfumaster` | Extra Atari side-scroller (~1.6 GB) |

Each download writes a `SOURCE.json` next to the files (repo id, time, notes).

**Scope reminder:** the trained NeuralPlay model still locks to **one** game. Multiple raw folders are for inspection and choice. Mario is allowed in raw data for comparison; the submitted proposal centres on Atari.

## Optional: Kung-Fu Master

```bash
python scripts/download_hf_raw.py kungfumaster
```

## After download

1. Do not edit files under `data/raw/`.
2. Inspect with the control panel (recommended):

```bash
./scripts/serve_inspect_panel.sh
# opens http://127.0.0.1:8765/
```

   Or open `outputs/figures/inspect/index.html` after regenerating figures:

```bash
.venv/bin/python scripts/inspect_raw.py
```

3. Use the panel’s verify checklist; lock one game before training (DemonAttack is locked — see [GAME_LOCK.md](GAME_LOCK.md)).
4. Build processed windows:

```bash
.venv/bin/python scripts/process_data.py --max-frames 200000 --preview
.venv/bin/python scripts/process_data.py --game UpNDown --max-frames 200000 --preview
```

   Output: `data/processed/<game>/{train,val,test}/` plus `manifest.json`. DemonAttack stays the default.
5. Keep raw/processed data out of git (see `.gitignore`).

## Legacy GCS path (usually blocked)

`scripts/download_dqn_replay.sh` still documents the original Agarwal et al. DQN Replay Dataset. Prefer the Hugging Face script above.
