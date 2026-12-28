# Ręczne sterowanie mięśniami (`play.py`)
Ta sama scena i ciało co w treningu. Klawisz napina grupę na 100% (lewa i prawa razem), drugie kliknięcie puszcza.

```bash
.venv/bin/python manual/play.py          # okno
.venv/bin/python manual/play.py --check  # bez okna
```
- `1` biceps, `2` najszerszy, `L` czworoboczny, `;` dźwigacz łopatki, `'` zębaty; pełna lista w terminalu.
- `K` zestaw ciągnący (klawisze 1-6), `M` wszystkie mięśnie. `Enter` puszcza, `N` zwis od nowa, `spacja` pauza.
- Terminal pokazuje wysokość brody względem drążka i odchylenie od pionu.
- Skróty samego podglądu MuJoCo na literach i cyfrach są neutralizowane przez przywracanie widoku.
