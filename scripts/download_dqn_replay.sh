#!/usr/bin/env bash
# Download ONE game from the DQN Replay Dataset into data/raw/.
# Usage:
#   ./scripts/download_dqn_replay.sh DemonAttack
#   ./scripts/download_dqn_replay.sh DemonAttack 1
# Optional second argument: run id 1..5 (default: 1 only, smaller first download).

set -euo pipefail

GAME="${1:-DemonAttack}"
RUN="${2:-1}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${ROOT}/data/raw/${GAME}"

if ! command -v gsutil >/dev/null 2>&1; then
  echo "gsutil not found. Install Google Cloud SDK first:"
  echo "  https://cloud.google.com/sdk/docs/install"
  echo "Then: gcloud auth login   # optional for public bucket access in some setups"
  exit 1
fi

mkdir -p "${DEST}"
echo "Downloading gs://atari-replay-datasets/dqn/${GAME}/${RUN} -> ${DEST}/${RUN}"
echo "Full game (runs 1-5) is large; start with one run (~50M transitions total per game)."
gsutil -m cp -R "gs://atari-replay-datasets/dqn/${GAME}/${RUN}" "${DEST}/"
echo "Done. Raw data at: ${DEST}/${RUN}"
