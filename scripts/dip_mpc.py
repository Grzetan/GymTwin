#!/usr/bin/env python3
"""Szukanie dipa drzewem (beam search): wiele częściowych ruchów naraz; każdy przedłuża się o 0,1 s z różnymi
ustawieniami sterownika z dip_demo.py, zostają najlepsze. Symulacja jest deterministyczna, więc ścieżka od startu
do zaliczenia to gotowy zapis napięć mięśni.

python scripts/dip_mpc.py [--beam 48 --children 8]   -> runs/dip_mpc/best.npy (akcje środowiska, jedna na krok)
"""
import argparse, sys, time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dip_demo
from gym_sim.dip_env import DipEnv

# nazwa: (dół, góra, start, skala logarytmiczna)
SPACE = {"ahead": (0.02, 0.6, 0.2, False), "kp": (30, 600, 120, True), "weight": (0.3, 10, 3.0, True),
         "effort": (0.02, 1.0, 0.1, True), "lead": (1.0, 6.0, 4.0, False), "com": (1, 100, 10, True),
         "com_x": (-0.05, 0.05, 0.0, False), "push": (0.0, 1.0, 0.0, False), "tilt": (-0.3, 0.3, 0.0, False),
         "hip": (-0.3, 0.3, 0.0, False), "elbow": (0.5, 8, 2.0, True), "shoulder": (0.3, 6, 1.0, True)}
SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
STEP = 5
env = push_groups = None


def decode(v):
    return {k: float(lo * (hi / lo) ** x if log else lo + (hi - lo) * x) for x, (k, (lo, hi, _, log)) in zip(v, SPACE.items())}


def start():
    return np.array([np.log(s / lo) / np.log(hi / lo) if log else (s - lo) / (hi - lo) for lo, hi, s, log in SPACE.values()])


def setup(kg=1.0):
    global env, push_groups
    env = DipEnv(ankle_kg=kg)
    env.reset(seed=0)
    env._reset_data(noise=0.0)
    push_groups = np.unique(env.group[env.tense])


def save():
    state = np.zeros(mujoco.mj_stateSize(env.model, SPEC))
    mujoco.mj_getState(env.model, env.data, state, SPEC)
    return state, (env.held, env.tilt_worst, env.phase)


def load(snapshot):
    state, (env.held, env.tilt_worst, env.phase) = snapshot
    mujoco.mj_setState(env.model, env.data, state, SPEC)
    mujoco.mj_forward(env.model, env.data)


def drive(p, steps, record=None):
    """Steruje przez `steps` kroków z ustawieniami p. Cel leży o `ahead` dalej na ścieżce niż obecne ugięcie łokci,
    więc ścieżka nie ucieka przed ciałem. Zwraca (koszt, info)."""
    q_at = dip_demo.reference(env, 1.0)
    adr = lambda n: env.model.joint(n).qposadr[0]
    control = dip_demo.Controller(env, kp=p["kp"], weight=p["weight"], effort=p["effort"], lead=p["lead"], com=p["com"],
                                  com_x=p["com_x"], scale={"elbow": p["elbow"], "shoulder": p["shoulder"]})

    def path(x):
        q = q_at(x)
        q[adr("pelvis_tilt")] += min(3 * x, 1) * p["tilt"]
        for side in ("_r", "_l"):
            q[adr("hip_flexion" + side)] += min(3 * x, 1) * p["hip"]
        return q

    dt = env.model.opt.timestep * env.frame_skip
    cost, info = 0.0, None
    for step in range(steps):
        way = -1.0 if env.phase else 1.0
        before = float(np.mean(env.elbows()))
        now = float(np.clip(before / env.bottom_bend, 0, 1))
        new = float(np.clip(now + way * p["ahead"], 0, 1))
        action = control.action(path(new), (path(new) - path(now)) * 2)
        if env.phase and max(env.elbows()) > 20:  # wypychanie: mięśnie pchające co najmniej na poziomie push
            action[push_groups] = np.maximum(action[push_groups], 2 * p["push"] - 1)
        _, _, done, _, info = env.step(action)
        if record is not None:
            record.append(action)
        gained = way * (float(np.mean(info["elbows"])) - before)  # stopnie w dobrą stronę
        cost += ((env.balance() / 0.05) ** 2 * 0.3 + max(info["trunk"] - 30, 0) / 10 + max(info["legs"] - 18, 0) / 5
                 + info["speed"] ** 2 - 0.6 * min(gained, 3.0))
        if env.phase:  # w górę: im bliżej prostych rąk, tym lepiej; na górze spokój
            cost += max(info["elbows"]) / 25
        else:
            cost += max(env.gap() + 0.02, 0) * 8  # do głębokości: barki na wysokość łokci
        if done:
            if not info["is_success"]:
                cost += 500 + 20 * (steps - step)
            else:
                cost -= 500
            break
    if not info["is_success"]:  # na końcu horyzontu ciało ma być w ruchu do opanowania
        qvel = env.data.qvel
        cost += sum(float(qvel[env.model.joint("elbow_flexion" + x).dofadr[0]]) ** 2 for x in ("_r", "_l")) * 0.5
        cost += (info["speed"] / 0.3) ** 2
    return float(cost), info


def grow(job):
    """Przedłuża jeden częściowy ruch o STEP kroków. Zwraca (koszt stanu, stan, ustawienia, akcje, klucz, opis)."""
    snapshot, v = job
    load(snapshot)
    actions = []
    try:
        _, info = drive(decode(v), STEP, record=actions)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if info["fallen"] or info["swung"] or (len(actions) < STEP and not info["is_success"]):
        return None
    low, high = min(info["elbows"]), max(info["elbows"])
    progress = (1 + max(env.bottom_bend - high, 0) / env.bottom_bend + info["held"] / 25 if env.phase
                else float(np.clip(1 - env.gap() / env.top_gap, 0, 1)))
    bend_speed = sum(float(env.data.qvel[env.model.joint("elbow_flexion" + x).dofadr[0]]) ** 2 for x in ("_r", "_l")) / 2
    cost = (-10 * progress + 0.3 * (env.balance() / 0.04) ** 2 + max(info["trunk"] - 30, 0) / 8
            + max(info["legs"] - 18, 0) / 4 + info["speed"] ** 2 + 0.15 * bend_speed)
    key = (env.phase, int(high // 8))
    text = (f"faza {env.phase} łokcie {high:.0f} balans {100 * env.balance():+.0f} tułów {info['trunk']:.0f} "
            f"nogi {info['legs']:.0f} v {info['speed']:.2f} held {info['held']}")
    return float(cost), save(), v, actions, key, text, bool(info["is_success"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--beam", type=int, default=48)
    parser.add_argument("--children", type=int, default=8)
    parser.add_argument("--layers", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/dip_mpc")
    parser.add_argument("--kg", type=float, default=1.0, help="ciężar przy kostkach")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    setup(args.kg)
    push = list(SPACE).index("push")
    with Pool(args.workers, initializer=setup, initargs=(args.kg,)) as pool:
        beam, began, deepest = [(0.0, save(), start(), [])], time.time(), None
        for layer in range(args.layers):
            jobs, parents = [], []
            for n, (_, snapshot, v, actions) in enumerate(beam):
                for c in range(max(args.children, args.beam // len(beam))):
                    child = rng.random(len(SPACE)) if c % 4 == 3 else np.clip(v + 0.2 * rng.standard_normal(len(SPACE)), 0, 1)
                    if c == 0:
                        child = v.copy()
                    if snapshot[1][2] and c % 2:  # w górę: połowa prób z mocnym wypychaniem
                        child[push] = rng.uniform(0.6, 1.0)
                    jobs.append((snapshot, child))
                    parents.append(n)
            results = [(r, n) for r, n in zip(pool.map(grow, jobs, chunksize=4), parents) if r is not None]
            if not results:
                print("wszystkie warianty upadły", flush=True)
                break
            results.sort(key=lambda x: x[0][0])
            done = [(r, n) for r, n in results if r[6]]
            if done:
                r, n = done[0]
                np.save(out / "best.npy", np.array(beam[n][3] + r[3], np.float32))
                print(f"ZALICZONE po {len(beam[n][3] + r[3]) / 50:.2f} s ruchu ({time.time() - began:.0f} s szukania)", flush=True)
                break
            chosen, per_key, per_parent = [], {}, {}
            for r, n in results:  # różnorodność: nie same potomki jednego ruchu ani jedna głębokość
                if per_key.get(r[4], 0) < args.beam // 3 and per_parent.get(n, 0) < 3:
                    chosen.append((r[0], r[1], r[2], beam[n][3] + r[3]))
                    per_key[r[4]] = per_key.get(r[4], 0) + 1
                    per_parent[n] = per_parent.get(n, 0) + 1
                if len(chosen) == args.beam:
                    break
            beam = chosen
            top = results[0][0]
            np.save(out / "partial.npy", np.array(beam[0][3], np.float32))
            print(f"t={len(beam[0][3]) / 50:.1f}s żywych {len(results)}/{len(jobs)} w górze {sum(1 for b in beam if b[1][1][2])}/{len(beam)} | "
                  f"najlepszy: {top[5]} ({time.time() - began:.0f} s)", flush=True)
