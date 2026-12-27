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

## Stan
Działa: `gym_sim/chinup_env.py` (`GymSimChinUp-v0`) + `scripts/train.py` (SB3 SAC, sieć 512x512, 24 środowiska, ok. 500 kroków/s na podzie).
- Dowolna technika (`--free-style`): ~100% zaliczeń od ok. 500 tys. kroków, ale to mocny zamach (ciało prawie poziomo).
  Właściciel uznał, że za bardzo się buja.
- W pionie (domyślnie; kara za tułów >30° i nogi >40°, zaliczenie tylko do 45°): sam RL utknął w wiszeniu (broda ok. 1,85 m
  po 600 tys. kroków). Pomaga start z przykładu `--demo demos/chinup_upright_x3_1kg.npy` (ruch z `feasibility.py`,
  nie z nagrania człowieka): 80% po 200 tys., 100% po 500 tys. kroków. Ruch trwa ok. 0,5 s, nierealnie szybko (siła x3).
- Przykład dotyczy 1 kg i siły x3. Przy innym ciężarze: `--resume` z mniejszego ciężaru albo nowy `feasibility.py --knee-kg N`.
- Nietestowane: zwiększanie `--knee-kg` (czy +40 kg jest wykonalne), trening na komputerze właściciela.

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

## RunPod
- Klucz w `RUN_POD_API_KEY` (nie wypisywać, nie wrzucać na poda). Saldo 2026-12-27 po testach: ok. 8,75 $.
- Sterowanie: `scripts/pod/pod.py` (create/exec/put/get/status/kill). Pod sam się usuwa po zadanym czasie;
  dysk znika razem z nim, więc wyniki pobrać wcześniej. Zawsze na końcu `kill` i `status`.
- SSH i rest.runpod.io nie działają z sesji w chmurze; działa GraphQL i proxy HTTPS poda.
- `runpodctl` w podzie ma "Unauthorized"; samousunięcie robi `curl` GraphQL (`selfkill.sh`).
- Nigdy `pkill -f` z wzorcem pasującym do komendy startowej kontenera lub samego `exec`.
- Host RTX 4090 community z zepsutą CUDA (`cuInit 999`) trafił się 3 razy: od razu sprawdzić cuInit, w razie czego inna karta.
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
