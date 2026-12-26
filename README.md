# gym-simulator

Przysiad ze sztangą na modelu mięśniowo-szkieletowym (416 mięśni, MuJoCo), na bazie [MSK-Bench](https://github.com/ZZongzheng0918/MSK-Bench).

## Start

```bash
./scripts/setup.sh
MUJOCO_GL=egl .venv/bin/python scripts/smoke_squat.py
```

![model](docs/squat.png)

## Stan (26.12.2026)

- Środowisko `MSKBenchSquat-v0` działa i renderuje się bez monitora.
- Na 1 procesie CPU: ok. 67 kroków/s (losowe akcje).
- Trening nie był jeszcze uruchamiany.

## Do poprawienia w scenie

- Sztanga waży tylko 2 kg (gryf 1 kg + 2 × 0,5 kg) i jest na sztywno częścią ciała (`squat.xml`).
- Masa całego modelu w symulacji to ok. 106 kg (razem ze sztangą); trzeba ją przeskalować pod InBody.

## Dalej

1. Parametryzacja ciężaru sztangi i pozycji na plecach.
2. Skalowanie mas i siły mięśni z InBody.
3. Trening DynSyn / DepRL na mocniejszej maszynie (sam ruch, potem ciężar).

## Chin-up

```bash
MUJOCO_GL=egl .venv/bin/python scripts/chinup.py --kg 20
```

![chin-up +20 kg](docs/chinup.png)

To ustawione pozy (dół i góra), nie wytrenowany ruch.

Błędy w `MSKBenchChinUp-v0`, do poprawienia przed treningiem:

- `reset()` i nagroda `elbow_pull` używają nazw stawów, których nie ma w modelu (`shoulder_flex_*`, `elbow_flex_*`), a błąd jest po cichu ignorowany.
- Po `reset()` obie dłonie lądują po tej samej stronie drążka; prawdopodobnie zaczepy `weld` mają złe przesunięcia (do potwierdzenia).

Te same błędne nazwy są w pozie startowej przysiadu.
