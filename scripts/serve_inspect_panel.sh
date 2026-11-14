#!/usr/bin/env bash
# Open the raw-data control panel in a browser.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${ROOT}/outputs/figures/inspect"
PORT="${1:-8765}"
cd "${DIR}"
echo "Raw data control panel:"
echo "  http://127.0.0.1:${PORT}/"
echo "Ctrl+C to stop."
# Try to open a browser (ignore failures in headless environments).
(xdg-open "http://127.0.0.1:${PORT}/" >/dev/null 2>&1 || true) &
python3 -m http.server "${PORT}"
