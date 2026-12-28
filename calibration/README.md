# Jak skalibrować ludzika

## Krok po kroku (nowa osoba)
1. **Wzrost i masa**: wpisz w `gym_sim/body.py` (`HEIGHT`, `MASS`).
2. **Testy siłowe** na wolnych ciężarach i w izolacji (maszyny odpadają: inna dźwignia na każdej), RIR 0:
   - biceps curl na modlitewniku (sztanga),
   - pullover jednym hantlem trzymanym oburącz,
   - focze wiosło (tylko sprawdzian, patrz niżej).

   Wyniki i ustawienia wpisz na górze `calibration/calibrate.py` (`CURL`, `PULLOVER`, `ROW`, `FOREARM`, `PREACHER`, ...).
3. `python calibration/calibrate.py --pictures runs/kalibracja` -> mnożniki i stop-klatki (obejrzyj, czy ruch się zgadza).
4. **Mnożniki** wpisz do `MUSCLE_GROUPS` w `gym_sim/ms700.py`. Pozostałe mięśnie dostają średnią automatycznie.
5. **Sprawdź**: `python scripts/test_env.py`, potem trening od nowa.

Podciągania nie używamy do kalibracji ani jako testu: to ćwiczenie zbyt bliskie temu, co symulujemy (decyzja właściciela).

## 1. Rozmiar i masa (`gym_sim/body.py`)
- Wzrost: wszystkie długości ciała MS-Human-700 razy `183 / 172,9 = 1,058`. Drążek i scena zostają.
- Masa: wszystkie masy i bezwładności przeskalowane do 92 kg (oryginał ok. 60 kg). Ciężary nie są skalowane.
- Skalowanie jest jednorodne: proporcje zostają takie jak w modelu.

## 2. Siła: osobno dla każdej grupy mięśni
Jeden mnożnik na całe ciało by nie wystarczył: ktoś może mieć względem modelu mocniejszy biceps, a słabsze plecy.

Metoda: każde ćwiczenie to ruch o jednym stopniu swobody, reszta ciała zamrożona, mięśnie z kalibrowanych grup
pobudzane tak, żeby ciągnąć jak najmocniej. Maks na 1 powtórzenie ze wzoru Epleya `kg * (1 + powt./30)`. Mnożnik to
najmniejszy, przy którym maks da się utrzymać w każdym punkcie ruchu (bez rozpędu). Testy wpływają na siebie, więc
liczone są w kilku rundach.

| Grupa | Mięśnie | Test (2026-12-28) | Mnożnik |
|---|---|---|---|
| zginacze łokcia | BIClong, BICshort, BRA, BRD | modlitewnik 35 kg x8 (44 kg) | **1,91** |
| plecy i tył barku | LD, TMAJ, PECM2-3, TRIlong, DELT2-3, INFSP, TMIN | pullover 40 kg x6 (48 kg) | **1,72** |
| wszystkie pozostałe | - | średnia z powyższych | **1,82** |

Mięsień zębaty i mięśnie samych nóg mają siłę zero (`gym_sim/ms700.py`).

### Focze wiosło (80 kg x6, 96 kg): sprawdzian, który nie przeszedł
Samo wiosło wymagałoby mnożnika pleców ok. **x3,8**, czyli ponad dwa razy więcej niż pullover. U człowieka końcówkę
szerokiego wiosła robi ściąganie łopatek, a w MS-Human-700 łopatka idzie sztywno za ramieniem i nie ma mięśni
równoległobocznych. Dlatego tego testu nie używamy do mnożników. To też znaczy, że kalibracja pleców nie jest
potwierdzona drugim, niezależnym testem.

## Założenia do sprawdzenia
- Curl: sztanga 35 kg łącznie, ramię 50° do podłogi, przedramię 33 cm od łokcia do chwytu, góra ruchu 115°.
- Pullover: od ręki za głową w poziomie do pionu, łokcie stale ugięte o 20°.
- Wiosło: chwyt 80 cm, liczone do chwili, gdy łokieć dochodzi do linii barku.

## Ograniczenia
- Łopatka jest sztywno sprzężona z ramieniem; mięśnie łopatek liczą się nierealistycznie.
- Łokieć modelu zgina się do 126°, a siła zginaczy na końcu zakresu spada prawie do zera.
- Model się nie męczy; przyczepy i proporcje mięśni są z modelu, nie właściciela.
