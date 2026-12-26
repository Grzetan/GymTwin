#!/usr/bin/env bash
# Pobiera MSK-Bench (przypięty commit) i tworzy środowisko Python 3.11. Wymaga: git, uv.
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=38bc257e3a0ca007f8d10eee2ad92c50173db0b5
# tylko przypięty commit, bez historii (pełny clone bywa bardzo wolny na RunPod)
if [ "$(git -C external/MSK-Bench rev-parse HEAD 2>/dev/null)" != "$COMMIT" ]; then
  git init -q external/MSK-Bench
  git -C external/MSK-Bench fetch -q --depth 1 https://github.com/ZZongzheng0918/MSK-Bench "$COMMIT"
  git -C external/MSK-Bench checkout -q FETCH_HEAD
fi
uv venv -p 3.11 .venv
VIRTUAL_ENV="$PWD/.venv" uv pip install -e external/MSK-Bench
