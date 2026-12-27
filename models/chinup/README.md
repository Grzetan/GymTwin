**Nieaktualne:** modele ze starej pozy startowej (podchwyt, łokcie do tyłu). Obecne: `../chinup_nadchwyt/`.

# Wytrenowane modele chin-upa (2026-12-27)

`GymSimChinUp-v0`, siła x3, cel 2,37 m, w pionie. Wytrenowane: 1, 5, 10, 15, 20 kg przy kolanach (każdy zalicza próbę testową).
30 kg nie zostało opanowane (ok. 300 tys. kroków, broda ok. 2,15 m). `progress.csv` to przebieg treningu.

```bash
# nagranie (przed pierwszym razem: bash scripts/setup_train.sh)
MUJOCO_GL=egl .venv/bin/python scripts/video.py models/chinup --name best_20kg --knee-kg 20
# dalszy trening od 20 kg, z kolejnymi ciężarami
bash scripts/continue_from.sh 20 runs/dalej --ladder 25,30
```
Modele działają tylko z niezmienionym środowiskiem (np. po zmianie siły mięśni trzeba je dotrenować).
Pliki `.pkl` to pickle: wczytywać tylko pliki z tego repo.
