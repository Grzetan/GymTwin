# Modele chin-upa nadchwytem (2026-12-27)

**Wytrenowane na ciele sprzed skalowania** (169 cm, 104 kg, wszystko x3): do nagrywania dodaj `--uncalibrated`.

Siła x3, cel 2,36 m (4 cm nad drążkiem), w pionie, łokcie przed ciałem. Ciężar przy kolanach: 1, 5, 10 kg
(razem ok. 250 tys. kroków). `progress.csv` to przebieg treningu.

```bash
MUJOCO_GL=egl .venv/bin/python scripts/video.py models/chinup_nadchwyt --name best_10kg --knee-kg 10 --uncalibrated
bash scripts/continue_from.sh 10 runs/dalej --ladder 15,20
```
Pliki `.pkl` to pickle: wczytywać tylko pliki z tego repo.
