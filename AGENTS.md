# Kontekst dla agenta

Rozmawiamy po polsku. Repo prywatne, pushujemy prosto na `master`. Przeczytaj to przed pracą, żeby nie powtarzać zrobionych rzeczy.

## Cel
Rolka IG/TikTok łącząca siłownię i tech: cyfrowy "ja" (model mięśniowy + RL) kontra właściciel repo na żywo.
Kolejność: tech, live, wynik. Mówimy wprost, że to nie jest idealny klon (model skalowany pod masę i siłę,
miliony prób w symulacji, brak zmęczenia jak u człowieka). Najpierw chin-up z dodatkowym ciężarem (docelowo ok. +40 kg),
przysiad później (osobne środowisko i osobny trening).

## Ustalenia o zadaniu
- Bez naśladowania nagrania: model sam wymyśla technikę.
- Start w pełnym zwisie, dłonie przyczepione do drążka (nie mogą spaść), 1 kg przy kolanach.
- Zaliczone: broda 4 cm nad górą drążka (patrz Stan), w pionie. Chwyt: nadchwyt.
- RunPod do ustawienia i testów pipeline'u; długi trening właściciel puszcza u siebie: RTX 4060 8 GB, 32 GB RAM, Ubuntu.

## Stan (2026-12-27)
`gym_sim/chinup_env.py` + `scripts/train.py` (SB3 SAC, 512x512). Cel: broda 2,36 m (4 cm nad drążkiem; 2,37 było o 0,4 mm poza zasięgiem przy sztywnych limitach), w pionie
(kara za tułów >30° i nogi >40°, zaliczenie do 45°). Siła x3.
Kontynuacja z zapisanych modeli: `scripts/continue_from.sh`.
- Start z `--demo demos/chinup_upright_x3_1kg.npy` (ruch z `feasibility.py` dla nadchwytu; bez przykładu RL w pionie utyka).
- `--ladder 5,10,...`: ciężar rośnie po opanowaniu (>=90% zaliczeń). Nadchwyt: 1, 5, 10 kg w ok. 250 tys. kroków.
  Powyżej 10 kg nadchwytem nie trenowano. (Stary podchwyt: 20 kg opanowane, 30 kg nie po ok. 300 tys.)
- Ruch trwa ok. 0,6 s przy 5-20 kg. Właściciel: wybuchowe ciągnięcie to nic złego (sam tak robi); oczekuje, że
  przy ciężarze bliskim maksimum ruch sam zwolni (niesprawdzone). Do zrobienia później: dostosować siłę mięśni.
- `--free-style` (zamach dozwolony) daje ciało prawie poziomo; właściciel tego nie chce.
- Film (`video.py`): po zaliczeniu mięśnie puszczają w 0,5 s i nagranie trwa jeszcze 2 s.

## Kalibracja ciała (2026-12-27), opis metody: `calibration/README.md`
- Ciało przeskalowane do właściciela (183 cm, 92 kg), domyślnie w `build_model` (`gym_sim/body.py`).
- Siła per grupa mięśni z osobnego testu (`MUSCLE_GROUPS`), nie jeden mnożnik na całe ciało (ustalenie właściciela).
  Zginacze łokcia **x1,23** (strict curl 40 kg x6), ciągnące ramię **x1,34** (wiosło hantlem 50 kg x8,
  `calibration/row.py`, niepewne: 1,0-1,7), reszta średnia **x1,29** (ustalenie właściciela). Siła x3 to już tylko
  `calibrated=False`.
- `models/chinup_nadchwyt/` i `demos/` są sprzed skalowania (`calibrated=False`, `video.py --uncalibrated`).
  Na skalibrowanym ciele nie sprawdzono jeszcze, czy podciągnięcie jest wykonalne; potrzebny nowy
  `feasibility.py` i trening. Film z curla: `calibration/curl.mp4`.

## Skalibrowane ciało: pierwsza próba podciągnięcia (2026-12-27)
- Film `models/calibrated/pullup_1kg.mp4` (ruch `demos/chinup_calibrated_1kg.npy`, z optymalizacji, nie sieć):
  broda 2,28 m, próg obniżony do `--target 2.27`. **To zamach (kip), nie strict**: tułów do 67°, nogi do 93°.
  Stary `feasibility.py` sprawdzał pion tylko w chwili liczenia wysokości; teraz wymaga go przez cały ruch.
- RL (SAC) w pionie nie nauczył się: ok. 2,1 m po 1 mln kroków (próg 2,27 i 2,36). Prawdopodobnie tyle wynosi
  dziś sufit strict przy tej sile (niesprawdzone poprawionym `feasibility.py`).
- 2,36 m nieosiągnięte (ok. 2,31 z zamachem). Przy sile x1,25 i x1,5 ponad kalibrację: ok. 2,34 (z luką jak wyżej).
- Możliwa przyczyna: plecy niedoszacowane (wiosło daje 1,0-1,7; brak mięśni łopatek w modelu).
- Naprawione: rozsypana fizyka (prędkości ~7e4) bywała zaliczana jako sukces; teraz `MAX_SPEED` w środowisku.

## Dlaczego skalibrowany ludzik nie podciąga się w pionie (2026-12-27, `scripts/hold_test.py`)
Test statyczny w pozach z udanego ruchu starego modelu; najgorszy punkt to broda 2,1-2,2 m (łokieć 120-130°):
| sterowanie | potrzebna siła względem kalibracji (maks. do 2,30 m) |
|---|---|
| każdy mięsień osobno | x1,22 |
| mięśnie rąk osobno, lewa = prawa (85 sterowań) | x1,85 |
| obecne 39 grup | x2,46 |
- Główny podejrzany: **grupowanie mięśni**. Jedna grupa to np. biceps + ramienny + ramienno-promieniowy + odwracacz,
  inna: wszystkie 3 części naramiennego, inna: cały triceps. Ludzik nie może spiąć jednego bez drugiego.
  Kalibracja (curl, wiosło) liczyła mięśnie osobno, więc siła w podciąganiu jest realnie mniejsza niż skalibrowana.
- Zostaje niedobór ok. 20% nawet przy sterowaniu osobno (w granicach niepewności wiosła).
- Ograniczenia: rozpęd pominięty; stary model x3 też wychodzi tu do x1,16 (na dole i górze ponad x2), a ruch wykonuje.
  Wynik zależy od pozy, a w tych pozach liczą się też mięśnie przedramienia i nadgarstka.

## Inne modele ciała (sprawdzone 2026-12-27)
- Nasz model to MyoFullBody (416 mięśni). MS-Human-700 (huggingface BAAI/MS-Human-700, Apache-2.0, MuJoCo) ma
  czworoboczny, zębaty przedni i dźwigacz łopatki oraz najszerszy w 14 pasmach zamiast 3; równoległobocznych nie znaleziono.
- W obu łopatka jest sztywno sprzężona z uniesieniem ramienia, więc mięśnie łopatek w 700 nie poruszą nią niezależnie.
- OpenSim, Seth 2019: łopatka ruchoma niezależnie, ale to sam bark i inny symulator.
- Wniosek: na razie zostać przy obecnym; zmiana = od nowa poza, chwyt, kalibracja i trening, zysk niepewny.

## Strict podciągnięcie na skalibrowanym ciele (2026-12-27): DZIAŁA
- Sterowanie: mięśnie barków, pleców (LAT), rąk i dłoni **osobno** (lewa i prawa też), nogi i tułów w grupach:
  150 wyjść (`muscle_groups(split_upper=True)`, domyślne dla `calibrated=True`; modele niekalibrowane: 39 grup).
- Zaliczenie wymaga teraz pionu (tułów i nogi <= 45°) **przez całą próbę**, nie tylko na górze.
- Szukanie ruchu (CEM, `demos/chinup_calibrated_strict_1kg.npy`, start ze starego ruchu x3): broda **2,305 m** w 1,3 s,
  tułów 44°, nogi 41°. Ok. 200 pokoleń po 256, ok. 55 min na 16 vCPU.
- Sieć (`models/calibrated_strict/`, 450 tys. kroków, ok. 30 min): broda 2,251 m (próg 2,25), 1,1 s, 39°;
  20/20 prób z zaburzonym startem. Po 450 tys. trening się rozjechał (SAC), zapisany jest najlepszy model.
- **Jeszcze nie ma brody nad drążkiem** (góra 2,32, próg docelowy 2,36): brakuje 1,5 cm w CEM, 7 cm w sieci.
  Następny krok: dłuższy trening `train.py --demo ... --target 2.25 --target-ladder 2.28,2.3,2.32,2.34,2.36`.
- Na filmie ciało odchyla się ok. 40° (mieści się w regule 45°, wizualnie da się zaostrzyć).
```bash
MUJOCO_GL=egl .venv/bin/python scripts/video.py models/calibrated_strict --target 2.25
MUJOCO_GL=egl .venv/bin/python scripts/video.py runs/x --plan demos/chinup_calibrated_strict_1kg.npy --target 2.30
```

## Czy utrzyma się statycznie na górze? (2026-12-28, `scripts/hold_sim.py`, bez sieci i treningu)
Poza z ruchu starego modelu, regulator dobiera 150 sterowań 50 razy na sekundę, siła skalibrowana, 3-4 s:
- zwis i 2,25 m (7 cm pod drążkiem): trzyma stabilnie; 2,30 m: chwieje się, 2,24-2,29 m;
- 2,34 m i 2,36 m (broda nad drążkiem): **nie utrzymał**, opada do ok. 2,1 m;
- 2,34 m z usztywnionym tułowiem i nogami: 2,28-2,33 m, nad drążkiem ok. 1 s z 3 s.
To nie dowód niemożliwości: regulator jest toporny (z siłą x3 na górze też się chwieje), a test `hold_test.py`
(statyka, nogi i kręgosłup zablokowane) mówi, że przy 2,35 m wystarcza 71% siły.

## Ręczne sterowanie mięśniami (2026-12-28, `manual/play.py`)
Ta sama scena co trening. Klawisz przełącza grupę mięśni 0/100% (lewa i prawa razem): 1 biceps, 2 najszerszy,
reszta w `manual/README.md`. Enter puszcza wszystko, N wraca do zwisu. Układanie zwisu ok. 20 s.
Nie wołać `viewer.set_texts` w pętli: MuJoCo 3.4 + `key_callback` zakleszcza okno przy pierwszym klawiszu.
`M` = wszystkie mięśnie, `K` = zestaw ciągnący (1-6). Stałe 100% od zwisu daje mało: M -58 cm, K -52 cm
(broda względem góry drążka; zwis to -66 cm). Mięśnie przeciwne walczą ze sobą i brak rozłożenia w czasie.

### Trening trzymania (2026-12-28, `scripts/hold_train.py`, modele i logi w `models/hold/`)
Start: broda 2,34 m (2 cm nad drążkiem), mięśnie już napięte, 3 s; próba kończy się poniżej 2,15 m.
| siła | kroki | nad drążkiem z 3 s | przetrwanie |
|---|---|---|---|
| skalibrowana (x1) | 475 tys. | 0,6 s (tyle trwa samo opadanie) | 1,0 s, od 75 tys. prawie bez zmian |
| x1,5 (kontrola) | ok. 275 tys. | 1,6 s | 3 s i 5 s (koniec 2,28 m); trening niestabilny |
Wniosek: poszlaka, że na górze brakuje siły, **nie dowód**: przy x1 sieć nie nauczyła się nawet utrzymać ok. 2,25 m,
choć regulator (`hold_sim.py`) tyle trzyma, więc samo uczenie też zawodzi. Jeden przebieg na wariant.

## Chwyt z zawiniętymi palcami (2026-12-28, `calibrated=True`)
- Właściciel chciał, żeby dłonie obejmowały drążek jak w realu (podciąganie na razie odłożone). Obraz: `docs/chinup_grip.png`.
- Drążek leży u nasady palców (`WRAP`), palce i kciuk zawinięte i zablokowane limitami (`_wrap_fingers`). Dłonie nadal
  trzymają więzy, więc napinanie palców nic by nie dało; mięśnie palców zostają w sterowaniu (przechodzą przez nadgarstek).
- Zwis jest o ok. 4 cm niżej (broda 1,665 m). **Wszystkie modele, ruchy i testy skalibrowane sprzed zmiany są nieaktualne**
  (`models/calibrated_strict/`, `models/hold/`, `demos/*calibrated*`, `demos/hold_pose_2.34.npz`): trzeba szukać i trenować
  od nowa. `calibrated=False` ma stary chwyt, więc `models/chinup_nadchwyt/` działa.
- Kciuk idzie pod drążkiem trochę po skosie (ogranicza go zakres stawów).

## Dlaczego ręczne ciągnięcie wykręca ludzika (2026-12-28)
- **Poza startowa z nowym chwytem nie jest stabilna** (błąd wprowadzony razem z chwytem lub wcześniej): bez żadnych mięśni
  w 0,5 s rotacja barku idzie z 34° do limitu 120°, uniesienie z 123° do 179°. Stary chwyt też dryfuje (inaczej).
  W stawach barku brak oporu biernego (więzadeł). Do naprawy przed kolejnym treningiem; nienaprawione.
- Najszerszy ma małe ramię przy ręce nad głową (z ruchem łopatki, uniesienie 150°: 0,3-2,4 cm; 90°: 2,3-4,6 cm),
  a LAT1 jest skrócony do 0,38 L0 (prawie bez siły). DELT3 w tym zakresie unosi ramię, zamiast je ściągać.
- Zestaw `K`: łokcie 11 cm za ciałem, tułów w przód 37°. Brzuch i grzbiet nic nie zmieniają; z rotatorami (W, R): 5 cm, 16°.

### MS-Human-700 sprawdzony na plikach (2026-12-28, wersja 58e19b7f): nie przesiadamy się
- To nie jest podmiana pliku: inne nazwy ciał i mięśni, brak drążka i ciała `head`, **brak stawów palców** (sztywna dłoń),
  masa 60 kg, więc od nowa poza, chwyt, skalowanie, kalibracja i grupy.
- Maks. moment ściągania ramienia (siła oryginalna, uniesienie 160/130/90/45°): nasz 106/110/98/71 Nm,
  700: 170/216/195/157, ale bez mięśni łopatki 97/139/109/66. Sam zębaty daje 45-51 Nm jako "ściągający",
  choć anatomicznie pomaga unosić ramię (podejrzana geometria). Najszerszy: nasz 18/26/32/31, 700: 33/32/26/14.
- Zginanie łokcia podobne w obu.

### Ręczne sterowanie MS-Human-700 (2026-12-28, `manual/play_ms700.py`, model pobiera `scripts/get_ms700.py`)
- Zwis nadchwytem na sztywnej dłoni (hak) działa. Siły nieskalibrowane (przełożone mnożniki z `MUSCLE_GROUPS`).
- Stałe 100% ze zwisu, broda względem góry drążka: bez mięśni ok. -53 cm, `K` -32 cm, `M` -34 cm (tułów wygina się 68°).
  Szyja bez mięśni odchyla głowę, więc wysokości brody nie porównywać wprost ze starym modelem.
- Też nie ma biernego oporu barku: bez mięśni rotacja i płaszczyzna uniesienia dryfują (37° -> 1°, 31° -> 9° w 1 s).

## Czego brakuje (omówione, niezrobione)
- Podciąganie właściciela (+50 kg) NIE służy do kalibracji (ćwiczenie zbyt bliskie symulowanemu); tylko jako
  sygnał, że model, który nie podciąga się z 1 kg, jest gdzieś wyraźnie zaniżony.
- Kara za wysiłek w nagrodzie: typowa w biomechanice dla naturalniejszego ruchu; na razie jej nie ma.
- Na filmie z 10 kg ciało odchyla się (tułów do 32°, nogi do 38°): mieści się w zasadach, można zaostrzyć.
- Modele sprawdzane jedną próbą z tego samego startu, bez zaburzeń; jeden przebieg treningu.

## Znalezione błędy i pułapki (nie odkrywać ponownie)
MSK-Bench (commit 38bc257, pobierany do `external/`):
1. `MSKBenchChinUp-v0` używa nieistniejących nazw stawów (`shoulder_flex_*`, `elbow_flex_*`), błąd jest połykany:
   reset startuje z głową NAD drążkiem, nagroda za łokcie zawsze 0. Squat ma to samo, a jego sztanga waży 2 kg.
2. Osie stawów lewej ręki nie są lustrem prawej (poza łokciem): wykręcona ręka, krzywy zwis. Poprawka: `_mirror_left_joints`.
3. Domyślne weld dłoni: miękkie (rozciągają się ~20 cm) i ze złymi przesunięciami. Zastąpione parami `connect`
   na osi drążka z `solref=0.004`.
4. Sztywny weld (blokujący też obrót wokół drążka) sprawiał, że zadanie było praktycznie niewykonalne nawet przy sile x3.
5. Przy sile x1 model nie podciągnie własnego ciała. Domyślnie `strength=3.0`.
6. Gotowe checkpointy (huggingface Zzz0918/MSK-Bench) są dla innych środowisk/zepsutej ręki; nieużywane.
   Pliki pickle tylko własne.
7. `scripts/chinup.py`, `scripts/strength_test.py` liczą na oryginalnym modelu (błędy 2 i 3): ich wyniki są nieaktualne.

## Poza startowa (poprawiona 2026-12-27)
- Teraz **nadchwyt** (decyzja właściciela), łokcie zginają się przed ciało, limity stawów rąk usztywnione (przekroczenia <= 3°).
  Ręce podczas układania zwisu trzymają sprężyny: bezwładne ramię samo obraca się w złą stronę.
- Zasada w nagrodzie: łokieć cofnięty >5 cm za linię bark-nadgarstek to kara, >8 cm w próbie = brak zaliczenia.
- Modele w `models/chinup/` i film stamtąd są ze starej, błędnej pozy (podchwyt): nie działają z obecnym środowiskiem.
  Nowe: `models/chinup_nadchwyt/` (1, 5, 10 kg, ok. 250 tys. kroków, ok. 20 min na podzie).

## RunPod
- Klucz w `RUN_POD_API_KEY` (nie wypisywać, nie wrzucać na poda). Saldo 2026-12-27 po testach: ok. 3,30 $.
- Sterowanie: `scripts/pod/pod.py` (create/exec/put/get/status/kill). Pod sam się usuwa po zadanym czasie;
  dysk znika razem z nim, więc wyniki pobrać wcześniej. Zawsze na końcu `kill` i `status`.
- SSH i rest.runpod.io nie działają z sesji w chmurze; działa GraphQL i proxy HTTPS poda.
- `runpodctl` w podzie ma "Unauthorized"; samousunięcie robi `curl` GraphQL (`selfkill.sh`).
- Nigdy `pkill -f` z wzorcem pasującym do komendy startowej kontenera lub samego `exec`.
- Host RTX 4090 community z zepsutą CUDA (`cuInit 999`) trafił się kilka razy: od razu sprawdzić cuInit, w razie czego inna karta.
- Hosty RTX 4000 Ada community dwa razy nie wystartowały wcale; SECURE (np. RTX PRO 4500, 0,72 $/h) były pewne.
- Instalacja: `scripts/pod_setup.sh` (ok. 2-20 min). `git clone` całego MSK-Bench bywa bardzo wolny (stąd fetch --depth 1).

## Komendy
```bash
bash scripts/setup_train.sh                      # instalacja (wcześniej: apt install git libegl1 libgl1, uv)
.venv/bin/python scripts/test_env.py             # test środowiska
.venv/bin/python scripts/train.py --out runs/x --demo demos/chinup_upright_x3_1kg.npy   # trening; --resume, --knee-kg, --strength
MUJOCO_GL=egl .venv/bin/python scripts/video.py runs/x
.venv/bin/python scripts/feasibility.py          # czy ruch jest w ogóle fizycznie wykonalny (CEM, bez sieci)
```
Na pracę z podem: folderu repo nie nazywać `gym` (zasłania bibliotekę). Renderowanie bez GPU (osmesa) to ~5 s na klatkę.
