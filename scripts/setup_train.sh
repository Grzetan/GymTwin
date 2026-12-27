#!/usr/bin/env bash
# Pełna instalacja do treningu (Ubuntu). Wymaga: git, uv. Do wideo także: sudo apt install libegl1 libgl1
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] || bash scripts/setup.sh
VIRTUAL_ENV="$PWD/.venv" uv pip install torch==2.8.0 stable-baselines3==2.7.0 imageio-ffmpeg
.venv/bin/python -c 'import torch; print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "BRAK (trening na CPU będzie bardzo wolny)")'
