#!/usr/bin/env bash
# Pobiera MSK-Bench (przypięty commit) i tworzy środowisko Python 3.11. Wymaga: git, uv.
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=38bc257e3a0ca007f8d10eee2ad92c50173db0b5
[ -d external/MSK-Bench ] || git clone https://github.com/ZZongzheng0918/MSK-Bench external/MSK-Bench
git -C external/MSK-Bench checkout -q "$COMMIT"
uv venv -p 3.11 .venv
VIRTUAL_ENV="$PWD/.venv" uv pip install -e external/MSK-Bench
