# Jak skalujemy ciało i siłę

## 1. Rozmiar i masa (`gym_sim/body.py`)
- Wzrost: wszystkie długości ciała razy `183 / 168,9 = 1,0835` (kości, siatki, przyczepy i owijki mięśni,
  długości mięśni, stawy przesuwne). Drążek i scena zostają.
- Masa: wszystkie masy i bezwładności przeskalowane do 92 kg. Ciężary (kolana, sztanga) nie są skalowane.
- Skalowanie jest jednorodne: proporcje (długość rąk, nóg, tułowia) zostają takie jak w modelu.

## 2. Siła: osobno dla każdej grupy mięśni
Jeden mnożnik na całe ciało by nie wystarczył: ktoś może mieć względem modelu mocniejszy biceps, a słabsze plecy.
Każda grupa ma własny test i własny mnożnik (`MUSCLE_GROUPS` w `gym_sim/chinup_env.py`).

Metoda (przykład: `scripts/curl.py`):
1. **Pozycja z ćwiczenia** (curl: stanie, ręce przy tułowiu, podchwyt).
2. **Zamrożenie wszystkiego** poza testowanym stawem. Liczymy układ o jednym stopniu swobody (tu: łokieć),
   więc inne stawy nie mogą pomagać ani uciekać.
3. **Ciężar** w dłoni, w takiej odległości od stawu jak u właściciela (curl: 33 cm od łokcia).
4. **Testowana grupa na 100%**, pozostałe mięśnie bez pobudzenia (bierne siły zostają). Napięcie narasta w 0,2 s.
5. **Maks na 1 powtórzenie** z serii wzorem Epleya: `kg * (1 + powt./30)`; 40 kg x6 -> 48 kg.
6. **Szukanie mnożnika** (bisekcja): najmniejszy, przy którym 48 kg dochodzi od wyprostu do końca ruchu.

| Grupa | Mięśnie | Test | Mnożnik |
|---|---|---|---|
| zginacze łokcia | BIClong, BICshort, BRA, BRD | strict barbell curl 40 kg x6 | **1,23** |
| ciągnące ramię w dół | LAT1-3, TMAJ, PECM2-3, DELT3, TRIlong | wiosłowanie hantlem 50 kg x8 | **1,34** |
| wszystkie pozostałe | - | średnia z powyższych | **1,29** |

### Wiosłowanie (`scripts/row.py`)
Tułów 10° nad poziomem i zamrożony, jeden stopień swobody (kąt barku), łokieć zgina się tak, że przedramię wisi
pionowo. Pobudzenia zginaczy i mięśni ciągnących są w każdej chwili dobierane (programowanie liniowe) tak, żeby
ciągnąć najmocniej bez ruszania przedramienia z pionu. Zginacze mają mnożnik z curla. Maks: 63 kg.
Ruch kończy się 10° przed linią tułowia. Wrażliwość mnożnika: koniec 0° -> 1,71, 20° -> 1,03, tułów 30° -> 1,03.
Ten test jest dużo mniej pewny niż curl. Model nie ma czworobocznego ani równoległobocznych (ściąganie łopatek),
więc ich udział wpada w mnożnik tej grupy.

Sprawdzian całości (nie do strojenia): maks w podciąganiu nadchwytem z ciężarem.

## Ograniczenia
- Wynik zależy od końca zakresu ruchu (model jest najsłabszy na samej górze): 105° -> 1,16, 115° -> 1,23, 125° -> 1,33.
- W curlu pracują tylko główne zginacze; drobne mięśnie przedramienia są wyłączone, więc mnożnik je "zastępuje".
- Model się nie męczy: sprawdza jedno powtórzenie, nie serię.
- Przyczepy i proporcje mięśni są z modelu, nie właściciela.

```bash
.venv/bin/python scripts/curl.py --kg 40 --reps 6 --video runs/curl.mp4
.venv/bin/python scripts/row.py --kg 50 --reps 8
```
