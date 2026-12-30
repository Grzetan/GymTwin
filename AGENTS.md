# Kontekst dla agenta

Rozmawiamy po polsku. Repo prywatne (GymTwin), pushujemy prosto na `master`. Przeczytaj to przed pracą.

## Cel
Rolka IG/TikTok łącząca siłownię i tech: cyfrowy "ja" (model mięśniowy + RL) kontra właściciel repo na żywo.
Kolejność: tech, live, wynik. Mówimy wprost, że to nie jest idealny klon. Najpierw chin-up z dodatkowym ciężarem
(docelowo ok. +40 kg), przysiad później.

## Ustalenia
- Bez naśladowania nagrania: model sam wymyśla technikę. Szybki, wybuchowy ruch jest OK.
- Start w pełnym zwisie, dłonie przyczepione do drążka, nadchwyt, 1 kg przy kolanach.
- Zaliczone: broda 4 cm nad górą drążka (2,36 m), w pionie (tułów i nogi <= 45° przez całą próbę),
  łokcie przed ciałem, broda w poziomie najwyżej 15 cm za drążkiem (2026-12-28). Głowa może się odchylać do tyłu.
- Do kalibracji nie używamy podciągania (zbyt bliskie symulowanemu).
- RunPod do ustawienia i testów; długi trening właściciel puszcza u siebie: RTX 4060 8 GB, 32 GB RAM, Ubuntu.
- **2026-12-28: tylko MS-Human-700.** Poprzedni model (MSK-Bench, 416 mięśni) usunięty z repo na prośbę właściciela:
  barki wykręcały się przy ręcznym napinaniu, a MS-700 reaguje jak człowiek. Stare pliki, modele i wyniki są tylko
  w historii gita (ostatni commit z nimi: `c382d8b`). Nie działają z obecnym kodem.

## Stan (2026-12-28)
- `gym_sim/ms700.py` (model, skalowanie 183 cm / 92 kg, drążek, zwis, kalibrowane grupy), `gym_sim/chinup_env.py`
  (`GymSimChinUp-v0`; liczba wyjść i sterowanie: patrz niżej).
- Siła (nowa kalibracja 2026-12-28): zginacze łokcia x1,91, plecy i tył barku x1,72, reszta x1,82
  (`calibration/README.md`, `calibration/calibrate.py`). Modele w `models/` trenowano na starej (x1,97 / x1,35 / x1,66).
- **Sieci jeszcze nie trenowano** na tym modelu (poza testem 3000 kroków).
- Stałe 100% ze zwisu (broda względem góry drążka, zwis ok. -54 cm): `K` -22 cm, `M` -18 cm.
- `feasibility.py` na podzie (2026-12-28, start od zestawu `K`, ruchy i filmy w `demos/`):
  - **wg obecnych zasad zalicza** po 20 pokoleniach (ok. 4 min): `chinup_ms700_1kg.npy`, broda 2,36 m, 9/10 z zaburzonym
    startem. Ale odchyla się w tył: broda **32 cm za drążkiem**, głowa odchylona (+29° przez cały czas).
  - wariant kontrolny (głowa trzymana prosto sztywnością 300, broda ma być <= 10 cm za drążkiem, 250 pokoleń):
    `chinup_ms700_1kg_glowa_prosto.npy`, broda 2,355 m (3,5 cm nad drążkiem), 17 cm za nim, tułów 22°, nogi 40°.
    Te dwie dodatkowe reguły **nie są w środowisku**; właściciel jeszcze nie zdecydował.

## Trening od zera: DZIAŁA (2026-12-28, `models/chinup_ms700/`)
- Bez przykładu, z zasadą broda <= 15 cm za drążkiem: pierwsze zaliczenia po ok. 0,9 mln kroków, model z 1,3 mln
  (ok. 45 min na podzie RTX 4090, 16 równoległych symulacji, ok. 500 kroków/s).
- Próba bez zaburzeń zalicza (broda 2,36-2,37 m, 13 cm za drążkiem, ok. 2 s, 1 kg). Z zaburzonym startem **10/20**.
  Łokcie do 8 cm za linią (granica), szyja odchylona 29° (dozwolone), nogi rozjeżdżają się w wykroku (nic za to nie karze).
- Nagranie: `MUJOCO_GL=egl .venv/bin/python scripts/video.py models/chinup_ms700`
- Do zrobienia: dłuższy trening, ciężar (`--ladder`), ewentualnie kara za nogi i za wysiłek.

## Zmiana: chwyt 60 cm, lewa = prawa, talerz (2026-12-28)
- Decyzja właściciela: szerszy chwyt (`GRIP = 0.325`, dłonie 63 cm), sterowanie lewa = prawa (103 wyjścia zamiast 142),
  ciężar pokazany jako jeden talerz przed kolanami (masa nadal w niewidocznych kulach po połowie na nogę).
- Powód: przy chwycie 44 cm łokieć kończył zakres (126°) na brodzie ok. 2,16 m i resztę model robił nadgarstkami.
- `models/chinup_ms700/` i ruchy w `demos/` są sprzed tej zmiany (142 wyjścia): **nie uruchomią się z obecnym kodem**
  (działają z commitem `6d8718f`). Właściciel chce zaakceptować pozycję startową przed nowym treningiem.

## Trening z ciężarem, chwyt 63 cm (2026-12-28, `models/chinup_ms700_63cm/`)
- Od zera, lewa = prawa, drabinka co 5 kg z progiem 60%: 1 kg zaliczone po ok. 0,2 mln kroków, potem po 50 tys.
  kroków na każde 5 kg, aż do **60 kg** (ok. 35 min, RTX PRO 4500, 32 symulacje). Zapisane: `best_{1,10,20,30,40,50,60}kg`
  i `last` (w trakcie 70 kg); wznowienie: kopia katalogu i `train.py --resume` (bufor doświadczeń nie zachował się).
- **To nierealistycznie mocne:** z +50 kg (razem 142 kg) broda nad drążkiem w 0,44 s, prędkość do ok. 2,5 m/s.
  Właściciel w realu podciąga się z +50 kg, ale na pewno nie tak szybko. Przyczyna jeszcze niezbadana (podejrzenia:
  za duże mnożniki siły, wiele mięśni pomaga naraz, łopatka sprzężona z ramieniem).
- Ciężar w symulacji sprawdzony (masa rośnie poprawnie). Próba 50 kg z zaburzonym startem: 10/10.
- Uwaga przy sterowaniu z poda: `cd ... && export ... && setsid nohup python &` daje w `$!` PID powłoki, nie Pythona.
  SIGINT nie działa na proces w tle; pauza: `kill -STOP -- -<pid pythona>`, wznowienie `-CONT`.

### Skąd nadwyżka siły przy 50 kg (zbadane 2026-12-28 na `best_50kg`)
- Praca netto mięśni ok. 1000 J przy potrzebnych ok. 900 J (energia się zgadza, fizyka nie daje nic za darmo).
- **Zamach nogami:** przy 50 kg zwis startowy ma kolana zgięte o 53°. W pierwsze 0,12 s model odrzuca uda w tył
  (biodro 9° -> -32°) i prostuje kolana. Ciężar siedzi przy kolanach. Nogi i brzuch: ok. 560 J. Właściciel nie zgadza się,
  że to kipping; do oceny na poprawionym filmie `models/chinup_ms700_63cm/50kg.mp4`.
- Pierwszy film "50 kg" był naprawdę z 1 kg (`video.py` miał domyślnie 1 kg). Poprawione: ciężar z nazwy modelu.
- **Mięsień zębaty i czworoboczny:** ok. 310 J (zębaty 210 J, najwięcej ze wszystkich). U człowieka zębaty nie ciągnie
  w dół; działa tak przez sprzężenie łopatki z ramieniem.
- Bicepsy, ramienne, najszerszy, pierś: tylko ok. 250 J. Skracają się wolno (najwyżej ok. 1 długości włókna/s).
- Właściciel 2026-12-28: ciężar ZOSTAJE na kolanach (jak w streetliftingu). Do decyzji: nieruchome nogi,
  wyłączony zębaty. Czy to wystarczy, pokaże dopiero nowy trening.
- Rachunek "maks. ciężar w bezruchu" (programowanie liniowe na pozach z ruchu) okazał się niewiarygodny; nie używać.

## Zębaty wyłączony (2026-12-28)
- `DISABLED = ("SerrAnt",)` w `gym_sim/ms700.py`: siła zero (wyjście sieci zostaje, ale nic nie robi). Kalibracja bez zmian.
- Modele w `models/chinup_ms700_63cm/` były trenowane Z zębatym; od tej zmiany zachowują się inaczej niż na filmie
  (działają jak na filmie z commitem `bd4bca1`).
- Do decyzji: nogi nieruchome w stałej pozycji (bez sterowania nimi), potem nowy trening od zera.

## Nogi nieruchome (2026-12-28)
- Decyzja właściciela: nogi proste (kolana 0°), ciężar zostaje przy kolanach. Stawy nóg trzymane więzami `lock_*`,
  78 mięśni samych nóg ma siłę zero (`_lock_legs`, `_leg_muscles` w `gym_sim/ms700.py`). Liczba wejść sieci: 276.
- Modele w `models/chinup_ms700_63cm/` (315 wejść) **nie uruchomią się** z tym kodem; działają z commitem `bd4bca1`.

## Wynik: nogi proste, bez zębatego (2026-12-28, `models/chinup_ms700_nogi/`)
- Od zera, drabinka co 10 kg: 1 kg po ok. 0,55 mln kroków, potem 10-40 kg po 50 tys. kroków na próg.
- **40 kg:** 0,62 s, broda 9 cm za drążkiem, tułów 22°, 10/10 z zaburzonym startem.
- **50 kg:** 0,72 s, 8 cm za, tułów 23°, 10/10 (`best_50kg` = najlepszy stan z próby). Trening dalej się rozjechał
  (zaliczenia 38% -> 0% po 0,95 mln kroków), więc 60 kg nie sprawdzone. To nie jest dowód, że więcej się nie da.
- Właściciel w realu robi +50 kg (nie używać do kalibracji). Zgodność z wynikiem jest obiecująca, nie potwierdzona.
- Do sprawdzenia: skąd rozjazd przy 50 kg (np. mniejsze kroki co 5 kg, wznowienie od `best_40kg`).

### Model z 50 kg na większych ciężarach, bez douczania (2026-12-28, `ciezary_50_80.mp4`)
- `best_50kg`: 60 kg -> broda 2,345 m (3 cm nad drążkiem, do progu brakuje 1,5 cm), 70 kg -> 2,27 m, 80 kg -> 2,19 m.
  Zaburzony start: 50 kg 10/10, 60-80 kg 0/10. To dolna granica możliwości: sieć nie trenowała na tych ciężarach.

## Pułapki i uwagi
- Dłoń MS-700 jest sztywna (brak stawów palców): drążek siedzi w haku, trzymany więzami `connect`.
- Łopatka i obojczyk są sprzężone z uniesieniem ramienia; mięsień zębaty liczy się jako "ściągający" (podejrzane).
- Bierny opór barku jest zerowy: bez mięśni rotacja ramienia w zwisie dryfuje.
- Szyja bez napięcia odchyla głowę, co podnosi brodę (zwis 1,78 m). Sieć może to wykorzystywać; obejrzeć na filmie.
- Nazwy stawów miednicy z OpenSim: `pelvis_tx` w przód, `pelvis_ty` w górę, `pelvis_tz` w bok.
- Optymalizacja oszukuje: pion trzeba sprawdzać przez całą próbę, a rozsypana fizyka nie może być sukcesem.
- Render 700 mięśni bez GPU jest bardzo wolny (film z 7,5 s ok. 8 min na 4 rdzeniach).
- Symulacja: ok. 130 kroków środowiska/s na rdzeń.
- Modele `.pkl`/`.zip`: wczytywać tylko własne treningi.

## RunPod
- Klucz w `RUN_POD_API_KEY` (nie wypisywać, nie wrzucać na poda). Saldo ok. 20 $ (2026-12-28).
- Sterowanie: `scripts/pod/pod.py` (create/exec/put/get/status/kill). Pod sam się usuwa po zadanym czasie;
  dysk znika razem z nim, więc wyniki pobrać wcześniej. Zawsze na końcu `kill` i `status`.
- SSH i rest.runpod.io nie działają z sesji w chmurze; działa GraphQL i proxy HTTPS poda.
- `runpodctl` w podzie ma "Unauthorized"; samousunięcie robi `curl` GraphQL (`selfkill.sh`).
- Nigdy `pkill -f` z wzorcem pasującym do komendy startowej kontenera lub samego `exec`.
- Host RTX 4090 community z zepsutą CUDA (`cuInit 999`) trafiał się: od razu sprawdzić cuInit.
- Instalacja na podzie: `scripts/pod_setup.sh`. Folderu repo nie nazywać `gym` (zasłania bibliotekę).

## Trening po nowej kalibracji (2026-12-28, `models/chinup_ms700_kal/`)
- Plecy x1,72, zginacze x1,91, reszta x1,81; zębaty wyłączony, nogi proste. RunPod RTX 5090, ok. 1,50 $.
- Od zera co 10 kg: 30 kg po 0,6 mln kroków, na 40 kg utknął (ponad 1 mln kroków). Wznowienie od `best_30kg` co 5 kg
  poszło od razu: 35-75 kg po ok. 50-100 tys. kroków na próg. 80 kg: 0 zaliczeń przez ok. 0,8 mln kroków (najlepsza
  próba 2,35 m, próg 2,36).
- Zapisane: `best_{1,50,75}kg`, filmy `50kg.mp4`, `75kg.mp4`, `progress*.csv`. Zaburzony start: 10/10 przy 1, 50, 75 kg.
- 50 kg w 0,54 s (maks. 1,6 m/s), 75 kg w 0,62 s.
- **Ludzik jest wyraźnie za mocny:** 75 kg przy realnych +50 kg właściciela (ta liczba nie służy do kalibracji).
  Przyczyna niezbadana. Nie pokazywać wyniku jako przewidywania dla właściciela.
- **Sprawdzone później:** model `best_75kg` bez douczania zalicza **80 kg** (10/10 z zaburzonym startem), 85 kg nie.
  Niezaliczone 80 kg w treningu to wina treningu, nie siły.
- Skąd tempo: siła na drążku to ok. 175% ciężaru na dole, ale 60-95% w górnej połowie ruchu (łokcie dochodzą do
  końca zakresu 126°). Ludzik wyrzuca się z dołu i górę przelatuje częściowo z rozpędu. Mięśnie mają >90% pobudzenia
  już po 0,08 s.

## Wolniejsze narastanie siły: 100 ms (2026-12-28, decyzja właściciela)
- `ACTIVATION_TIME = 0.1` w `gym_sim/ms700.py` (było 10 ms). Modele sprzed tej zmiany zachowują się teraz inaczej;
  filmy w `models/` sprzed zmiany pokazują ruch z 10 ms (commit `37254fc`).
- Bez douczania: sieć 75 kg zalicza 30, 50 i 60 kg (0,66 / 0,72 / 0,90 s).

### Trening ze 100 ms (2026-12-28, `models/chinup_ms700_100ms/`)
- Start od sieci 75 kg (10 ms) na 55 kg, co 5 kg; RunPod RTX 4090, ok. 0,95 $. 55-70 kg po 50-100 tys. kroków na próg.
  75 kg: 0 zaliczeń przez ok. 0,4 mln kroków i rozjazd (jak wcześniej na 80 kg) - to nie dowód braku siły.
- **70 kg:** 2,84 s, broda 2,360 m (na styk), zaburzony start 3/10. Sieć 70 kg nie zalicza 75 kg (2,353 m).
- 55 kg: 0,70 s, 10/10; ta sama sieć na 50 kg: 0,68 s, 10/10 (`50kg.mp4`).

## Dip z obciążeniem: sam setup (2026-12-28, `gym_sim/dip_env.py`, `GymSimDip-v0`)
- Poręcze 56 cm, chwyt neutralny, ciężar przy kostkach. Decyzja właściciela: pełne powtórzenie (start w podporze,
  zejście aż barki nie wyżej niż łokcie, wyjście, łokcie <= 12° przez 0,5 s) i **nogi wolne** (`docs/dip_setup.png`).
- Zębaty wyłączony: w dipie przez sprzężoną łopatkę sam dawałby ok. 174 J z ok. 289 J potrzebnych na wypchnięcie.
- Trening: `train.py --exercise dip`, film: `video.py <kat> --exercise dip`. Decyzje właściciela: 0,5 s na górze, szybkie
  zejście OK, przewrócenie kończy próbę (-250). Na sztywnych pobudzeniach da się zejść
  i wypchnąć do wyprostu (1 kg), ale bez równowagi na górze.
- **Siła pchania nieskalibrowana:** triceps, pierś i przód barku mają mnożniki z testów ciągnięcia (ok. x1,7-1,8).
  Propozycje testów: french press leżąc, rozpiętki hantlami, wznos przodem.

### Pierwszy trening dipa (2026-12-29, `models/dip_ms700_1kg/`, 1 kg)
- RunPod RTX 4090, ok. 1,80 $, ok. 2,6 mln kroków z kilkoma poprawkami po drodze (saldo po: 15,93 $).
- **Od prostych łokci sieć nie zaczyna zejścia** (stoi w podporze). Od ok. 35° zgięcia zalicza całe powtórzenie
  (w dół, w górę, 0,5 s). `scripts/video_dip.py` zadaje ten pierwszy kawałek ręcznie i podpisuje to na filmie.
- Po drodze: próg wyprostu był nieosiągalny (barki pod ciężarem siadają o 9 cm, `SAG`); wymóg nóg w pionie usunięty;
  część prób treningowych startuje w dole lub w trakcie zejścia (`random_start`).
- Nogi uciekają w przód/tył, a technika wygląda nienaturalnie; nic poza łagodną karą tego nie ogranicza.
- Do spróbowania: kara za stanie w fazie zejścia rosnąca z czasem albo więcej startów tuż przy wyproście.

### Nowe zasady dipa (2026-12-29, decyzja właściciela; obowiązują zamiast wcześniejszych)
- Dół: oba łokcie zgięte > 90°. Góra: oba < 5° przez 0,5 s. **Wysokości nie mierzymy** (tylko jako zabezpieczenie
  przed upadkiem). Nogi dalej od pionu niż 30° = próba od razu niezaliczona.
- Postęp w nagrodzie liczony z kątów łokci. Stary, z wysokości barków, dawał ok. 0,17 za darmo (barki siadają pod
  ciężarem przy prostych rękach) i tam sieć utykała.
- Pozy startowe mają teraz zgięte biodra, żeby nogi wisiały pionowo (wcześniej do 41° w dole). Z dołu da się wypchnąć
  i zaliczyć sztywnym napięciem mięśni. **Sieci z tymi zasadami jeszcze nie trenowano**; `models/dip_ms700_1kg` jest
  sprzed zmiany (nogi do ok. 80°).

### Trening dipa z nowymi zasadami (2026-12-29, `models/dip_ms700_zasady/`, 1 kg): NIE zalicza
- RunPod RTX 4090, ok. 1,03 $, ok. 2,4 mln kroków (saldo po: 14,90 $).
- **Od góry nie schodzi** (stoi z prostymi łokciami). Z dołu wypycha i zalicza tylko przy nogach do 60°
  (`wypchniecie_z_dolu.mp4`); przy 30° wg zasad niezaliczone (nogi 31° od razu).
- **Prawdopodobna przyczyna (z rachunku, niesprawdzona treningiem):** `gamma=0.99` i -1 za krok, więc stanie kosztuje
  w przybliżeniu -100, a nieudana próba -250. Sieci opłaca się nie ruszać. Do sprawdzenia: `FAILURE` ok. -110.
- Próbowane: granica nóg 60° tylko w treningu (`DIP_LEG_LIMIT=60`); zaliczenia w treningu do 33%, od góry bez zmian.

### Trzeci trening dipa: kara -110, etapy nóg (2026-12-29, `models/dip_ms700_etapy/`): NIE zalicza
- Kontynuacja od `dip_ms700_zasady/last`, RTX 4090, ok. 1,04 $, ok. 2 mln kroków (saldo po: 13,86 $).
- Zmiany: `FAILURE=-110`, `LEG_STAGES` (60/50/40/30, próg 50% zaliczeń), `HOLD_SPEED` 0,15 -> 0,5, więcej startów
  przy górze. Etap nóg nie wyszedł poza 60°; zaliczenia skakały 5-45%.
- **Od góry nadal nie schodzi** (najwyżej kilkanaście-30° ugięcia). Niższa kara tego nie naprawiła.
  W połowie treningu (ok. 3,6 mln kroków) z ugięcia 53° robił cały ruch przy nogach do 60°; na końcu już nie.
- Wniosek: samym RL od zera trzy razy nie wyszło. Następny krok do decyzji: przykładowe zejście i wypchnięcie
  (jak `--demo` w chin-upie) jako start dla sieci.

## Dip: ZNALEZIONE pełne powtórzenie wg zasad (2026-12-29, bez RL i bez RunPoda)
- `demos/dip_ms700_1kg.npy` (+ `.json`, `.mp4`): start w podporze, łokcie 100°, powrót do prostych, 2,22 s,
  nogi max 19°, tułów max 23°. Odtworzenie: `python scripts/video_dip_demo.py demos/dip_ms700_1kg.npy [--no-video]`.
- Sposób: `scripts/dip_demo.py` (w każdym kroku napięcia grup z dynamiki odwrotnej, żeby iść po ścieżce z
  `waypoints`; po przekroczeniu 90° sztywne wypchnięcie) + `scripts/dip_search.py` (CEM po ustawieniach, 4 rdzenie,
  pierwsze zaliczenie po ok. 40 s, łącznie ok. 25 min).
- **To ruch z otwartą pętlą:** z zaburzonym startem zalicza tylko 1/20. Do stabilnej wersji potrzebna sieć
  zaczynająca od tego przykładu (`train.py --demo` obsługuje na razie tylko chin-up).

### Chwyt w dipie naprawiony: koniec "opierania o ścianę" (2026-12-29, zgłoszone przez właściciela)
- Błąd: dwa zaczepy na dłoń blokowały przechył, dłonie przenosiły ok. 250 Nm i ruch z `demos/dip_ms700_1kg` kończył się
  ze środkiem ciężkości 25-29 cm za chwytem. **Ten ruch i wszystkie wcześniejsze treningi dipa są przez to nieważne.**
- Teraz: jeden punkt na dłoń + moment od zaciśniętej dłoni z limitem (`GRIP_TORQUE` 25 Nm, `GRIP_YAW` 15 Nm);
  góra liczy się tylko przy środku ciężkości do 8 cm od chwytu (`BALANCE`). Pozy pośrednie liczone z nieruchomą dłonią.
- Statycznie siły (bez zębatego) wystarcza na każdej głębokości, brakuje najwyżej kilku Nm na nadgarstkach przy 40-70°.
- `dip_demo.py`/`dip_search.py` (poprawione: wiedzą o chwycie) **jeszcze nie znalazły powtórzenia**: balans trzyma
  (1-3 cm), ale w zejściu łokcie składają się i ciało spada. Pomysł: sterowanie z przewidywaniem (próbowanie kilku
  napięć w symulacji przed każdym krokiem) albo trening RL od nowa.

### Dip: szukanie drzewem (2026-12-29, `scripts/dip_mpc.py`)
- `dip_mpc.py` (wiele częściowych ruchów naraz, co 0,1 s różne ustawienia sterownika) znalazł pełne powtórzenie w ok.
  6 min: `demos/dip_ms700_1kg.{npy,mp4}` (2,06 s, balans -6..+4 cm, koniec +0,3 cm). Z zaburzonym startem 0/20.
- Po dodaniu `GRIP_ROLL` 10 Nm (dłonie przetaczały się na poręczy) szukanie znalazło nowy ruch w ok. 5 min; to on jest
  w `demos/dip_ms700_1kg.{npy,mp4}`: 1,84 s, łokcie 91°, balans -6..0 cm, koniec 0 cm, nogi 19°, tułów do 32°.
  Zaburzony start 2/20. W połowie drogi w górę dłoń nadal przetacza się do ok. 60° (nadgarstek na granicy zakresu).
- W tym ruchu nadgarstek przez 72% czasu leży na granicy zakresu, przedramię -17..+18° od pionu. Propozycja (czeka na
  właściciela): zablokować nadgarstki; przedramienia NIE przyspawać (dałoby dowolny moment w łokciu, jak "ściana").

## Dip: zablokowane nadgarstki i głębsze zejście (2026-12-29, decyzja właściciela; obowiązuje)
- Zasady: dół = **staw barkowy na wysokości łokcia lub niżej** (środki stawów, obie strony; nie kąt łokcia), góra = łokcie
  < 5° przez 0,5 s z balansem, nogi <= 30°. `flexion_*` i `deviation_*` zablokowane na 0.
- Przy prostym nadgarstku dłoń buja się na poręczy z przedramieniem (do ok. 20°): chwyt stawia opór względem
  ułożenia zależnego od ugięcia łokci (`grip_target`), limit 25 Nm. Na boki dłoń się nie przetacza (`GRIP_ROLL` 60 Nm).
- `demos/dip_ms700_1kg.{npy,mp4}` (z `dip_mpc.py`, ok. 5 min szukania): 2,26 s, bark 0,5 cm poniżej łokcia, łokcie 101°,
  nadgarstki 0°, dłoń na boki 3°, balans koniec 0 cm, nogi 21°, tułów do 43°. Zaburzony start 2/20 (otwarta pętla).
- Sieci z tymi zasadami nie trenowano; modele `models/dip_*` są nieaktualne. `train.py` nie umie jeszcze startu
  od przykładu dla dipa.

### Dip: trening poprawek na RunPodzie NIE pomógł; ciężary robi szukanie (2026-12-29)
- `train.py --exercise dip --demo demos/dip_ms700_1kg.npy` (poprawki do przykładu, `_stany.npz`): dwie wersje
  (`models/dip_ms700_przyklad/`: logi a = nagroda z łokci, b = nagroda za śledzenie, mniejsze poprawki). Po 0,65 mln
  i 0,25 mln kroków sieć nie była lepsza niż sam przykład (próba testowa bez zaburzeń gorsza). Koszt ok. 1,8 $,
  saldo po: 12,08 $. Wersja b trenowała krótko.
- **Szukanie drzewem działa dla ciężaru:** `dip_mpc.py --kg N`, 6-7 min na 4 rdzeniach, za darmo. Zaliczone 10, 20,
  30, 40 kg (`demos/dip_ms700_{10,20,30,40}kg.npy`, film 40 kg). Większych nie sprawdzano. Zaburzony start 1-4/20
  (otwarta pętla). Film z sieci/innym ciężarem: `video_dip_demo.py ... --kg N [--model ...]`.
- Siła pchania nadal nieskalibrowana: 40 kg nie jest przewidywaniem dla właściciela.

## Handstand (2026-12-30, `gym_sim/handstand.py`, `handstand_env.py`, `scripts/handstand*.py`, `train_handstand.py`)
- Pomysł właściciela na trzecią rolkę (najpierw rolki z dipa i podciągania). Zmęczenie mięśni potem z jego testów.
- Zasady właściciela: koniec przy dotknięciu ziemi czymś poza dłońmi albo odchyleniu > 30°; największa nagroda za
  "świecę"; nogi razem w górze, nie zablokowane; **losowe osłabienie mięśni w treningu zostaje** (etapy 0 / 0,15 / 0,3 /
  0,5, sieć je widzi). Szyja do 70° (oczy na ziemię), pobudzenie 60 ms (tylko handstand).
- **Błąd naprawiony:** pierwsza poza i pierwszy trening miały dłonie spodem DO GÓRY (nic tego nie wymagało), więc
  zginacze unosiły palce. `models/handstand_ms700/` i tamte liczby są nieważne. Sprawdzać zawsze orientację dłoni.
- Dłoń płasko pod pionowym przedramieniem wymagałaby ok. 72° wyprostu w stawie, a ścięgna nadgarstka działają tylko
  ok. ±34-50° (przy 72° 7 Nm z potrzebnych 24, przy 85° moment się odwraca). Dlatego zakres stawu zostaje, a
  **podparcie i kości dłoni obrócone względem nadgarstka** (`HAND_TILT = 85`); w pozie staw -28°, zginacze 47 Nm
  (nieskalibrowane), potrzeba 23 Nm na rękę.
- **Rozmiar dłoni z modelu** (`HAND_SCALE = 1.0`, decyzja właściciela). Test z zablokowanym ciałem, sterowane tylko
  nadgarstki (`scripts/handstand_balance.py`): **stoi 10 s**; zapas na pchnięcie mały. Stałe napięcie: upadek po 2 s.
- Punkty podparcia obniżone o 3,7 cm (pięta) i 1,7 cm (palce), żeby kości dłoni nie wchodziły pod ziemię (zgłoszone
  przez właściciela). Ścięgna palców (tylko linie, bez obrócenia z kośćmi) nadal schodzą do 9 cm pod podłogę.
- **Długa próba "posągu" (2026-12-30):** stawy zablokowane, nadgarstki na mięśniach: bez zmęczenia stoi 600 s (limit
  próby), także z lekkimi pchnięciami co 5 s; ze zmęczeniem (Frey-Law, sterownik napina mocniej) 126-132 s (zginacze
  55% zmęczone). To mierzy tylko nadgarstki, a ich siła nie jest skalibrowana. **Z wolnymi stawami bez sieci nie stoi:**
  sterownik z `scripts/handstand.py` (8 wariantów ustawień) upada po 1,0-1,6 s, nogi od razu odjeżdżają do ok. 45°.
- **Film `demos/handstand_balans.mp4`** (`scripts/handstand_video.py --no-fatigue --seconds 125`): 125 s na rękach,
  szturchnięcia 50 N przez 0,2 s co 6 s, sterownik kp 30 / kd 10, stawy zablokowane, bez zmęczenia. Właściciel: w kadrze
  tylko timer. Sterownik mierzy wychylenie względem dłoni (dłonie po szturchnięciu lekko się przesuwają).
- Poza (`docs/handstand_poza.png`): świeca (tułów 0°, nogi 4°, łokcie 0°), statycznie 0 mięśni > 0,9.
- Środowisko: lewa = prawa; akcja to poprawka do napięć trzymających pozę; odruch na rozciąganie; koniec też przy
  rozjechanych/zgiętych nogach i oderwanych dłoniach; kości przedramienia mają 2,5 cm zapasu w "dotyku". Bez sieci
  ok. 1,25 s. **Sieci po poprawce jeszcze nie trenowano.**

### Trening handstandu z wolnym ciałem (2026-12-30, `models/handstand_ms700_rusztowanie/`): jeszcze NIE stoi sam
- Właściciel: film z zablokowanymi stawami wygląda martwo; ma balansować całe ciało i upaść ze zmęczenia.
- Dwie zmiany: ręczny **odruch równowagi w nadgarstkach** (`HandstandEnv.balance`) i **rusztowanie** (sprężyny w stawach
  poza nadgarstkami, `assist` 1 = 600 Nm/rad), zmniejszane etapami (`STAGES`). Bez sieci z pomocą >= 8% stoi 10 s.
- RunPod RTX 4090, ok. 2,16 $ (saldo po: 9,14 $), ok. 1,6 mln kroków. Etap 4% zaliczony w 77% prób, ale przeskok do 0%
  dał ok. 1,5 s. Wznowienie od `best_etap6` z etapami 3 / 2 / 1,2 / 0,6 / 0% miało za mało czasu (15 min).
- Wynik: **bez pomocy 1,6-1,7 s**; z pomocą 4% 12-15 s, ze zmęczeniem 9-18 s. Następny krok: wznowić `last` na dłużej
  (`train_handstand.py --resume`, bufor doświadczeń się nie zachował).

