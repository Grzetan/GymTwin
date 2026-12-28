#!/usr/bin/env bash
# Tworzy venv (Python 3.11) z symulacją. Model ciała pobiera się sam przy pierwszym uruchomieniu.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] || uv venv --python 3.11 .venv
VIRTUAL_ENV="$PWD/.venv" uv pip install mujoco==3.4.0 gymnasium==0.29.1 "numpy>=2,<3" "scipy>=1.14" imageio==2.39.0 pillow
.venv/bin/python -c 'from gym_sim.ms700 import download; print(download())'
