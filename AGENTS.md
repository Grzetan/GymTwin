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
- Zaliczone: broda na wysokości góry drążka, może brakować 5 cm (>= 2,27 m).
- RunPod do ustawienia i testów pipeline'u; długi trening właściciel puszcza u siebie: RTX 4060 8 GB, 32 GB RAM, Ubuntu.

## Stan (2026-12-27)
`gym_sim/chinup_env.py` + `scripts/train.py` (SB3 SAC, 512x512). Cel: broda 2,37 m (5 cm nad górą drążka), w pionie
(kara za tułów >30° i nogi >40°, zaliczenie do 45°). Siła x3.
**Gotowe modele w `models/chinup/`: 1, 5, 10, 15, 20 kg** (zob. tamtejszy README). Nie trenować ich od nowa;
kontynuacja: `scripts/continue_from.sh`.
- Start z `--demo demos/chinup_upright_x3_1kg.npy` (ruch z `feasibility.py` dla celu 2,37; bez przykładu RL w pionie utyka).
- `--ladder 5,10,...`: ciężar rośnie po opanowaniu (>=90% zaliczeń). Przebieg: 1 kg 800 tys. kroków, potem 5-20 kg
  w sumie ok. 300 tys.; 30 kg nieopanowane po ok. 300 tys. (nie sprawdzono, czy jest wykonalne przy x3).
- Ruch trwa ok. 0,6 s przy 5-20 kg. Właściciel: wybuchowe ciągnięcie to nic złego (sam tak robi); oczekuje, że
  przy ciężarze bliskim maksimum ruch sam zwolni (niesprawdzone). Do zrobienia później: dostosować siłę mięśni.
- `--free-style` (zamach dozwolony) daje ciało prawie poziomo; właściciel tego nie chce.
- Film (`video.py`): po zaliczeniu mięśnie puszczają w 0,5 s i nagranie trwa jeszcze 2 s.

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

## OTWARTE: zła poza startowa (wykryte 2026-12-27, jeszcze niepoprawione)
- Obecny chwyt to podchwyt, a ramię jest źle obrócone (`elv_angle` ok. -7°): zgięcie łokcia wypycha łokcie do TYŁU
  (ok. 15 cm w pierwszych 0,3 s), u człowieka idą przed ciało. Modele w `models/chinup/` nauczyły się na tej pozie.
- Poprawna poza istnieje (sprawdzone samą kinematyką, koszt ~0): dołożyć do `_solve_grip_pose` warunek, że zgięcie
  łokcia o 0,5 rad cofa dłoń o ok. 12 cm. Wychodzi `elv_angle` ok. 90-100°, `elbow_flexion` 3°; nadchwyt:
  `shoulder_rot` 20, `pro_sup` 22, `flexion` -11; podchwyt: `shoulder_rot` 10, `pro_sup` -45, `flexion` 45.
  Nadchwyt = w residuum kciuk - mały palec po y z przeciwnym znakiem.
- W ruchu nadgarstki wychodzą daleko poza zakresy (pro_sup do 137° przy 90, deviation 63° przy 25, flexion -82°
  przy -45): miękkie limity stawów trzeba usztywnić.
- Po poprawce potrzebny nowy `feasibility.py` (nowy przykład startowy) i trening od zera.

## RunPod
- Klucz w `RUN_POD_API_KEY` (nie wypisywać, nie wrzucać na poda). Saldo 2026-12-27 po testach: ok. 7,84 $.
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
