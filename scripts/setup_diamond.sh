#!/usr/bin/env bash
# Fetch DIAMOND (reference world model, not part of NeuralPlay) into external/diamond and make it
# run on this project's environment (Python 3.14, gymnasium 1.x, PyTorch 2.13 ROCm).
#   bash scripts/setup_diamond.sh
# Then play their DemonAttack model (type 10 at the game menu, press m to take control):
#   cd external/diamond && /home/sina/Desktop/NeuralPlay/.venv/bin/python src/play.py --pretrained
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMMIT=5bcd1599755b4f2fae8e5e079e02f0728e174965

mkdir -p "$ROOT/external"
if [ ! -d "$ROOT/external/diamond" ]; then
  git clone https://github.com/eloialonso/diamond.git "$ROOT/external/diamond"
fi
cd "$ROOT/external/diamond"
git checkout -q "$COMMIT"
if git apply --check "$ROOT/docs/external/diamond_compat.patch" 2>/dev/null; then
  git apply "$ROOT/docs/external/diamond_compat.patch"
  echo "Applied docs/external/diamond_compat.patch"
else
  echo "Patch already applied (or the files changed); leaving external/diamond as is."
fi
"$ROOT/.venv/bin/python" -m pip install "gymnasium>=1.1" "ale-py>=0.11" h5py hydra-core torcheval tqdm wandb
