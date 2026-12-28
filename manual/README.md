# Ręczne sterowanie mięśniami

Ta sama scena co w treningu: skalibrowane ciało, pełny zwis, nadchwyt, 1 kg przy kolanach.
Klawisz włącza grupę mięśni na 100% (lewa i prawa strona razem). Drugie kliknięcie puszcza.
Można trzymać kilka grup naraz.

```bash
.venv/bin/python manual/play.py
```

Układanie zwisu trwa ok. 20 s. Czerwony mięsień jest napięty, szary puszczony.
Legenda jest w terminalu: napis na oknie MuJoCo 3.4 przy klawiszu zawiesza podgląd.

| Klawisz | Mięsień |
|---|---|
| M | **wszystkie mięśnie** |
| K | **ciągnięcie** (to samo co 1–6) |
| 1 | biceps |
| 2 | najszerszy grzbietu |
| 3 | obły większy |
| 4 | ramienny |
| 5 | ramienno-promieniowy |
| 6 | naramienny tylny |
| 7 | piersiowy większy |
| 8 | trójgłowy, głowa długa |
| 9 | naramienny przedni |
| 0 | naramienny boczny |
| Q W E R | stożek rotatorów |
| T | kruczo-ramienny |
| Y | trójgłowy, pozostałe głowy |
| U I O P | łokieć i przedramię (obrót) |
| A S D F G | nadgarstek |
| H J | palce |
| Z X C | brzuch i prostownik grzbietu |
| V B | biodro |

W terminalu widać, ile broda ma do góry drążka (minus = pod) i najlepszy wynik od resetu.

Enter puszcza wszystko. N wraca do zwisu. Spacja pauzuje. Esc zamyka okno.

Samo `1` (biceps) w zwisie prawie nie zgina łokcia. Do ciągnięcia w górę potrzeba też pleców, głównie `2`.

## To samo na MS-Human-700: `play_ms700.py`
```bash
.venv/bin/python manual/play_ms700.py          # okno; przy pierwszym uruchomieniu pobiera model (ok. 25 MB)
.venv/bin/python manual/play_ms700.py --check  # bez okna
```
- Te same klawisze co w `play.py`, plus `L` czworoboczny, `;` dźwigacz łopatki, `'` zębaty przedni.
- Siły **nieskalibrowane** na tym modelu (przełożone nasze mnożniki, `--strength` mnoży wszystkie). Dłoń sztywna.
- To tylko podgląd: trening nadal działa na starym modelu.
