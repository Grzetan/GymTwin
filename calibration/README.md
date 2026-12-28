# Jak skalibrować ludzika

## Krok po kroku (nowa osoba)
1. **Wzrost i masa**: wpisz w `gym_sim/body.py` (`HEIGHT`, `MASS`).
2. **Testy siłowe** (ciężar i powtórzenia do upadku, najlepiej 1-8, bez bujania):
   - strict barbell curl -> `python calibration/curl.py --kg 40 --reps 6`
   - wiosłowanie hantlem jedną ręką -> `python calibration/row.py --kg 50 --reps 8`

   Przed uruchomieniem ustaw w skryptach odległości i pozycję tej osoby (`FOREARM` w curl.py, `TORSO` i `END` w row.py).
3. **Mnożniki** z wyników wpisz do `MUSCLE_GROUPS` w `gym_sim/ms700.py` (curl.py trzeba uruchomić pierwszy,
   bo row.py używa mnożnika zginaczy). Pozostałe mięśnie dostają średnią automatycznie.
4. **Sprawdź**: `python scripts/test_env.py`, potem `scripts/feasibility.py` (czy ruch jest wykonalny) i trening od nowa.

Podciągania nie używamy do kalibracji ani jako testu: to ćwiczenie zbyt bliskie temu, co symulujemy (decyzja właściciela).

## 1. Rozmiar i masa (`gym_sim/body.py`)
- Wzrost: wszystkie długości ciała MS-Human-700 razy `183 / 172,9 = 1,058`. Drążek i scena zostają.
- Masa: wszystkie masy i bezwładności przeskalowane do 92 kg (oryginał ok. 60 kg). Ciężary nie są skalowane.
- Skalowanie jest jednorodne: proporcje zostają takie jak w modelu.

## 2. Siła: osobno dla każdej grupy mięśni
Jeden mnożnik na całe ciało by nie wystarczył: ktoś może mieć względem modelu mocniejszy biceps, a słabsze plecy.

Metoda (przykład: `calibration/curl.py`): pozycja z ćwiczenia, wszystko zamrożone poza testowanym stawem, ciężar
w dłoni w takiej odległości od stawu jak u właściciela (curl: 33 cm od łokcia), testowana grupa na 100%.
Maks na 1 powtórzenie ze wzoru Epleya `kg * (1 + powt./30)`, mnożnik szukany bisekcją: najmniejszy, przy którym
maks dochodzi do końca ruchu.

| Grupa | Mięśnie | Test | Mnożnik |
|---|---|---|---|
| zginacze łokcia | BIClong, BICshort, BRA, BRD | strict barbell curl 40 kg x6 (48 kg) | **1,97** |
| ciągnące ramię w dół | LD (14 pasm), TMAJ, PECM2-3, DELT3, TRIlong | wiosłowanie hantlem 50 kg x8 (63 kg) | **1,35** |
| wszystkie pozostałe | - | średnia z powyższych | **1,66** |

### Wiosłowanie (`calibration/row.py`)
Tułów 10° nad poziomem, jeden stopień swobody (kąt barku), przedramię pionowo, pobudzenia dobierane programowaniem
liniowym. Koniec 10° przed linią tułowia. Wrażliwość: koniec 0° -> 1,83, 20° -> 1,05, tułów 30° -> 1,12.
Dużo mniej pewne niż curl.

## Ograniczenia
- Curl zależy mocno od końca zakresu (model jest słaby na górze): 100° -> 1,57, 105° -> 1,69, 115° -> 1,97, 120° -> 2,12.
- Łopatka jest sztywno sprzężona z ramieniem; mięśnie łopatek (np. zębaty) mogą liczyć się nierealistycznie.
- Model się nie męczy; przyczepy i proporcje mięśni są z modelu, nie właściciela.

```bash
.venv/bin/python calibration/curl.py --kg 40 --reps 6 --video runs/curl.mp4
.venv/bin/python calibration/row.py --kg 50 --reps 8
```
