#!/usr/bin/env bash
# Instalacja na świeżym podzie RunPod (obraz runpod/base:3.1.1-ubuntu2404). Uruchamiać z repo w /workspace/gym-simulator.
set -euo pipefail
cd "$(dirname "$0")/.."
# najpierw sprawdź GPU: część hostów ma działające nvidia-smi, ale zepsutą CUDA
python3 -c 'import ctypes,sys; r=ctypes.CDLL("libcuda.so.1").cuInit(0); print("cuInit",r); sys.exit(r!=0)'
apt-get update -qq
apt-get install -y -qq libegl1 libgl1 libglvnd0 >/dev/null   # renderowanie bez ekranu (MUJOCO_GL=egl)
command -v uv >/dev/null || pip install -q uv
rm -rf .venv
bash scripts/setup.sh
VIRTUAL_ENV="$PWD/.venv" uv pip install torch==2.8.0 -e external/MSK-Bench/rl_paradigms/msgym
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); x=torch.randn(512,512,device="cuda"); print(torch.cuda.get_device_name(0), float((x@x).sum())!=0)'
echo POD_SETUP_OK
