#!/usr/bin/env python3
"""Ręczne podciąganie: klawisz napina grupę mięśni na 100%, ponowne kliknięcie puszcza.

Start w pełnym zwisie, to samo ciało i zaczepy co w treningu. Sterowanie jest przełącznikiem,
bo przy podciąganiu trzeba trzymać kilka grup naraz.
Użycie: .venv/bin/python manual/play.py
        .venv/bin/python manual/play.py --check   # bez okna: czy klawisze ruszają mięśniami
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gym_sim.chinup_env import BAR_TOP, MAX_SPEED, ChinUpEnv

# Klawisz, nazwa, mięśnie prawej strony (lewa dokładana automatycznie) albo przedrostki tułowia/nóg.
CONTROLS = [
    ("1", "biceps", ("BIClong", "BICshort")),
    ("2", "najszerszy grzbietu", ("LAT1", "LAT2", "LAT3")),
    ("3", "obly wiekszy", ("TMAJ",)),
    ("4", "ramienny", ("BRA",)),
    ("5", "ramienno-promieniowy", ("BRD",)),
    ("6", "naramienny tylny", ("DELT3",)),
    ("7", "piersiowy wiekszy", ("PECM1", "PECM2", "PECM3")),
    ("8", "trojglowy, glowa dluga", ("TRIlong",)),
    ("9", "naramienny przedni", ("DELT1",)),
    ("0", "naramienny boczny", ("DELT2",)),
    ("Q", "nadgrzebieniowy", ("SUPSP",)),
    ("W", "podgrzebieniowy", ("INFSP",)),
    ("E", "podlopatkowy", ("SUBSC",)),
    ("R", "obly mniejszy", ("TMIN",)),
    ("T", "kruczo-ramienny", ("CORB",)),
    ("Y", "trojglowy, reszta", ("TRIlat", "TRImed")),
    ("U", "lokciowy", ("ANC",)),
    ("I", "odwracacz", ("SUP",)),
    ("O", "nawracacz obly", ("PT",)),
    ("P", "nawracacz czworoboczny", ("PQ",)),
    ("A", "prostownik nadgarstka promieniowy", ("ECRL", "ECRB")),
    ("S", "prostownik nadgarstka lokciowy", ("ECU",)),
    ("D", "zginacz nadgarstka promieniowy", ("FCR",)),
    ("F", "zginacz nadgarstka lokciowy", ("FCU",)),
    ("G", "dloniowy dlugi", ("PL",)),
    ("H", "zginacze palcow", ("FDS5", "FDS4", "FDS3", "FDS2", "FDP5", "FDP4", "FDP3", "FDP2", "FPL")),
    ("J", "prostownik palcow", ("EDC5", "EDC4", "EDC3", "EDC2", "EDM", "EIP", "EPL", "EPB")),
    ("Z", "prosty brzucha", ("rect_abd",)),
    ("X", "skosne brzucha", ("EO", "IO")),
    ("C", "prostownik grzbietu", ("Ps_", "IL_", "LTpT_", "LTpL_", "QL_", "MF_")),
    ("V", "biodrowo-ledzwiowy", ("iliacus", "psoas")),
    ("B", "posladkowy wielki", ("glmax1", "glmax2", "glmax3")),
]
# gotowe zestawy: None = wszystkie mięśnie, inaczej lista nazw
PRESETS = [
    ("M", "WSZYSTKIE miesnie", None),
    # to samo co klawisze 1-6; bez glowy dlugiej tricepsa, bo prostuje lokiec i walczy z bicepsem
    ("K", "ciagniecie: biceps, ramienne, najszerszy, obly wiekszy, naramienny tylny",
     ("BIClong", "BICshort", "BRA", "BRD", "LAT1", "LAT2", "LAT3", "TMAJ", "DELT3")),
]
KEY_OFF, KEY_RESET, KEY_PAUSE = 257, 78, 32  # Enter, N, spacja
RELAXED = np.array([0.62, 0.62, 0.64, 0.28])
TENSED = np.array([0.95, 0.12, 0.08, 1.0])


def actuator_ids(model, tokens):
    """Indeksy aktuatorów: dokładna nazwa (+ _l / _r) albo przedrostek grupy tułowia i nóg."""
    ids = []
    for i in range(model.nu):
        name = model.actuator(i).name
        for token in tokens:
            if token.endswith("_"):
                if name.startswith(token):
                    ids.append(i)
                    break
            elif name in (token, token + "_l", token + "_r"):
                ids.append(i)
                break
            elif name.startswith(token) and name[len(token):len(token) + 1] in "0123456789_":
                ids.append(i)
                break
    if not ids:
        raise RuntimeError(f"brak mięśni dla {tokens}")
    return np.array(ids, int)


def build_keymap(model):
    keys = {}
    for key, label, tokens in CONTROLS:
        keys[ord(key)] = {"key": key, "label": label, "ids": actuator_ids(model, tokens)}
    for key, label, tokens in PRESETS:
        ids = np.arange(model.nu) if tokens is None else actuator_ids(model, tokens)
        keys[ord(key)] = {"key": key, "label": label, "ids": ids}
    return keys


def apply_ctrl(data, keymap, active):
    data.ctrl[:] = 0
    for code, on in active.items():
        if on:
            data.ctrl[keymap[code]["ids"]] = 1.0


def color_tendons(model, data):
    for i in range(model.nu):
        tendon = int(model.actuator_trnid[i, 0])
        model.tendon_rgba[tendon] = RELAXED + (TENSED - RELAXED) * float(np.clip(data.act[i], 0, 1))


def reset_hang(env):
    env._reset_data(noise=0.0)
    env.data.ctrl[:] = 0
    env.data.act[:] = 0
    mujoco.mj_forward(env.model, env.data)


def unstable(data):
    return (not np.isfinite(data.qpos).all() or any(w.number for w in data.warning)
            or float(np.abs(data.qvel).max()) > MAX_SPEED)


def print_help(entries=PRESETS + CONTROLS):
    print("Klawisz napina mięsień na 100%. Drugie kliknięcie puszcza. Można trzymać kilka naraz.", flush=True)
    print("Enter: puść wszystko.  N: zwis od nowa.  Spacja: pauza.  Esc: wyjście.\n", flush=True)
    for key, label, _ in entries:
        print(f"  {key}  {label}", flush=True)
    print(flush=True)


def run_check():
    print("Układam zwis...", flush=True)
    env = ChinUpEnv()
    keymap = build_keymap(env.model)
    reset_hang(env)
    start = float(env.chin()[2])
    elbow0 = float(env.data.qpos[env.model.joint("elbow_flexion").qposadr[0]])
    active = {ord("1"): True, ord("2"): True}
    apply_ctrl(env.data, keymap, active)
    biceps = keymap[ord("1")]["ids"]
    lats = keymap[ord("2")]["ids"]
    assert set(biceps) == {env.model.actuator(n).id for n in ("BIClong", "BICshort", "BIClong_l", "BICshort_l")}
    assert env.data.ctrl[biceps].min() == 1 and env.data.ctrl[lats].min() == 1
    assert env.data.ctrl.sum() == len(biceps) + len(lats)
    highest = start
    for _ in range(500):
        apply_ctrl(env.data, keymap, active)
        mujoco.mj_step(env.model, env.data)
        if unstable(env.data):
            raise RuntimeError("fizyka rozsypała się przy 1+2")
        highest = max(highest, float(env.chin()[2]))
    elbow1 = float(env.data.qpos[env.model.joint("elbow_flexion").qposadr[0]])
    print(f"klawisze: {len(keymap)}, mięśnie bicepsa: {len(biceps)}, najszerszego: {len(lats)}")
    print(f"start broda {start:.3f} m, po 1 s z 1+2 max {highest:.3f} m, łokieć {np.degrees(elbow0):.0f} -> {np.degrees(elbow1):.0f} deg")
    print(f"aktywacja bicepsa {env.data.act[biceps].mean():.2f}, najszerszego {env.data.act[lats].mean():.2f}")
    if env.data.act[biceps].mean() < 0.9 or env.data.act[lats].mean() < 0.9:
        raise RuntimeError("mięśnie nie doszły do pełnej aktywacji")
    for key, label, _ in PRESETS:
        reset_hang(env)
        highest = start
        for _ in range(1500):
            apply_ctrl(env.data, keymap, {ord(key): True})
            mujoco.mj_step(env.model, env.data)
            if unstable(env.data):
                print(f"{key}: fizyka się rozsypała")
                break
            highest = max(highest, float(env.chin()[2]))
        print(f"{key} {label}: najwyżej {highest:.3f} m ({(highest - BAR_TOP) * 100:+.0f} cm względem góry drążka)")
    print("OK")


def run_viewer(env, keymap):
    from mujoco import viewer as mjviewer

    reset_hang(env)

    pending, lock = [], threading.Lock()
    active = {code: False for code in keymap}
    paused = False
    reset_frames = 0
    last_status = 0.0
    last_key_time = {}

    def on_key(keycode):
        # tylko kolejka: callback leci na wątku okna i nie może czekać na pętlę symulacji
        with lock:
            pending.append(keycode)

    # MuJoCo 3.4: set_texts w pętli + key_callback zakleszcza okno przy pierwszym klawiszu.
    with mjviewer.launch_passive(env.model, env.data, key_callback=on_key, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.lookat[:] = [0.3, 0, 1.5]
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.6, -5, 130
        viewer.opt.tendongroup[:] = 1
        # podgląd MuJoCo ma własne skróty na literach i cyfrach (np. ukrywanie warstw), więc przywracamy widok
        flags, groups = viewer.opt.flags.copy(), [viewer.opt.geomgroup.copy(), viewer.opt.sitegroup.copy()]
        highest = env.hang_chin_z
        steps = max(1, int(round(1 / 60 / env.model.opt.timestep)))
        while viewer.is_running():
            started = time.time()
            with lock:
                keys = pending[:]
                pending.clear()
            for keycode in keys:
                now = time.time()
                if now - last_key_time.get(keycode, 0) < 0.18:  # ignoruj auto-repeat klawiatury
                    continue
                last_key_time[keycode] = now
                if keycode in (KEY_RESET, 259):  # N albo Backspace
                    reset_frames = 8
                    active = {code: False for code in keymap}
                    print("zwis od nowa", flush=True)
                elif keycode == KEY_OFF:
                    active = {code: False for code in keymap}
                    print("puszczone wszystkie", flush=True)
                elif keycode == KEY_PAUSE:
                    paused = not paused
                    print("pauza" if paused else "symulacja", flush=True)
                elif keycode in keymap:
                    active[keycode] = not active[keycode]
                    stan = "100%" if active[keycode] else "puszczony"
                    print(f"{keymap[keycode]['key']} {keymap[keycode]['label']}: {stan}", flush=True)
            with viewer.lock():
                if reset_frames:
                    reset_hang(env)
                    highest = env.hang_chin_z
                    reset_frames -= 1
                apply_ctrl(env.data, keymap, active)
                if not paused:
                    for _ in range(steps):
                        mujoco.mj_step(env.model, env.data)
                        if unstable(env.data):
                            print("fizyka się rozsypała, wracam do zwisu", flush=True)
                            reset_hang(env)
                            active = {code: False for code in keymap}
                            break
                color_tendons(env.model, env.data)
                chin = float(env.chin()[2])
                highest = max(highest, chin)
                viewer.opt.flags[:], viewer.opt.geomgroup[:], viewer.opt.sitegroup[:] = flags, *groups
                viewer.opt.tendongroup[:] = 1
            viewer.sync()
            if started - last_status > 0.5:
                on = [keymap[c]["key"] for c, flag in active.items() if flag]
                trunk, legs = env.tilt()
                print(f"broda {(chin - BAR_TOP) * 100:+.0f} cm od gory drazka (najwyzej {(highest - BAR_TOP) * 100:+.0f})  "
                      f"tulow {trunk:.0f} nogi {legs:.0f} st.  wlaczone: {' '.join(on) if on else '-'}", flush=True)
                last_status = started
            leftover = steps * env.model.opt.timestep - (time.time() - started)
            if leftover > 0:
                time.sleep(leftover)


def main():
    parser = argparse.ArgumentParser(description="Ręczne sterowanie mięśniami w zwisie na drążku")
    parser.add_argument("--knee-kg", type=float, default=1.0)
    parser.add_argument("--check", action="store_true", help="test bez okna")
    args = parser.parse_args()
    if args.check:
        run_check()
    else:
        print("Układam zwis (ok. 20 s)...", flush=True)
        env = ChinUpEnv(knee_kg=args.knee_kg)
        print_help()
        run_viewer(env, build_keymap(env.model))


if __name__ == "__main__":
    main()
