# GymTwin

Cyfrowy bliźniak z siłowni: model mięśniowo-szkieletowy [MS-Human-700](https://huggingface.co/BAAI/MS-Human-700)
(700 mięśni, MuJoCo, Apache-2.0) przeskalowany pod właściciela uczy się podciągać metodą uczenia ze wzmocnieniem.
To nie jest idealny klon: siła mięśni pochodzi z dwóch testów, model się nie męczy i ma za sobą miliony prób.

## Start (Ubuntu, `uv`)
```bash
bash scripts/setup.sh         # symulacja; model ciała (ok. 25 MB) pobiera się sam
bash scripts/setup_train.sh   # dodatkowo torch i stable-baselines3
.venv/bin/python scripts/test_env.py
```

## Ręczne sterowanie mięśniami
```bash
.venv/bin/python manual/play.py
```

## Trening i film
```bash
.venv/bin/python scripts/feasibility.py            # czy ruch jest wykonalny (bez sieci), zapisuje ruch startowy
.venv/bin/python scripts/train.py --out runs/x --demo runs/feasibility/strict.npy
MUJOCO_GL=egl .venv/bin/python scripts/video.py runs/x
```

Siła: `calibration/README.md`. Kontekst i ustalenia: `AGENTS.md`.
