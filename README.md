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

## Test siły (bez RL)

```bash
.venv/bin/python scripts/strength_test.py
```

Statyczna równowaga, aktywacje 0..1, jedna poza na każdy kąt łokcia. Domyślny model (104 kg, bez ciężaru):

| łokieć | domyślna siła | siła x1.5 | siła x2 |
|---|---|---|---|
| 48° | -8 kg | +15 kg | +29 kg |
| 67° | +6 kg | +41 kg | +65 kg |
| 87° | -11 kg | +22 kg | +51 kg |
| 106° | -31 kg | -10 kg | +5 kg |

Minus oznacza, że model nie utrzyma własnej masy. Wyniki są wrażliwe na pozę i na założoną rezerwę w stawach
(2 vs 5 Nm zmienia je o 16-30 kg), a skrajne pozycje (zwis, góra) nie są jeszcze wiarygodne.

## Nasze środowisko chin-upa (`GymSimChinUp-v0`)

`gym_sim/chinup_env.py`, test: `python scripts/test_env.py`. Zastępuje `MSKBenchChinUp-v0`, które startuje z brodą nad drążkiem i ma zbyt miękkie zaczepy dłoni (rozciągają się o ok. 20 cm).

- poprawka modelu: w MSK-Bench osie stawów lewej ręki nie są lustrem prawej (poza łokciem), co wykręcało rękę; odwracamy je w `build_model`. Checkpointy i test siły sprzed tej poprawki dotyczą zepsutej ręki,
- start: pełny zwis, nadchwyt, dłonie na sztywno przyczepione do drążka (siła chwytu nie gra roli),
- 1 kg przy kolanach (po 0,5 kg), ciało 104 kg z ciężarkami,
- zaliczone: broda na wysokości góry drążka z tolerancją 5 cm (≥ 2,27 m) przy ciele odchylonym od pionu najwyżej o 45°; za odchylenie tułowia ponad 30° i nóg ponad 40° jest kara (`--free-style` to wyłącza),
- siła mięśni ×3 względem modelu z benchmarku (przy ×1 nie podciągnie własnego ciała),
- nagroda: od -1 (zwis) do 0 (przy drążku) co krok, +10 za zaliczenie; limit 5 s,
- model: wyjście to grupy mięśni (lewa i prawa strona razem), wejście to stawy, prędkości, aktywacja grup i położenie brody.

![start](docs/chinup_start.png)

