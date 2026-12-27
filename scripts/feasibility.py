#!/usr/bin/env python3
"""Czy ten ludzik w ogóle może się podciągnąć? Optymalizacja (CEM) przebiegu pobudzeń w czasie, bez sieci.

python scripts/feasibility.py [--strength X] [--generations 40] [--out runs/feasibility]
"""
import argparse, multiprocessing as mp, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym_sim.chinup_env import ELBOW_LIMIT, TARGET, UPRIGHT_LIMIT, ChinUpEnv, muscle_groups

STEPS, KEYS = 125, 6  # 2,5 s ruchu, 6 punktów w czasie
env = None


def init(strength, knee_kg=1.0, free_style=False, boost=1.0):
    global env
    env = ChinUpEnv(strength=strength, knee_kg=knee_kg, upright=not free_style)
    env.model.actuator_gainprm[:, 2] *= boost  # diagnostyka: o ile więcej siły trzeba
    env.model.actuator_biasprm[:, 2] *= boost


def plan(params):
    keys = params.reshape(KEYS, -1)
    at = np.linspace(0, KEYS - 1, STEPS)
    return np.array([np.interp(at, np.arange(KEYS), column) for column in keys.T]).T


def load_params(path, env):
    """Zapisany ruch; ruch z modelu grupowanego (39 wyjść) przelicza na obecne sterowanie."""
    params = np.load(path)
    size = env.action_space.shape[0]
    if params.size == KEYS * size:
        return params
    old = muscle_groups(env.model)
    keys = params.reshape(KEYS, old.max() + 1)
    column = np.zeros(size, int)
    column[env.group] = old  # z której dawnej grupy pochodzi każde nowe wyjście
    return keys[:, column].ravel()


def rollout(params):
    env.reset(seed=0)
    env._reset_data(noise=0.0)
    best, total, success, strict = -1e9, 0.0, False, True
    for action in plan(params):
        _, _, done, _, info = env.step(action)
        # wysokość liczy się tylko w pionie i z łokciami przed ciałem
        # w pionie przez CAŁY ruch: inaczej optymalizacja robi zamach i prostuje się dopiero na górze
        strict = strict and (not env.upright or max(info["trunk"], info["legs"]) <= UPRIGHT_LIMIT)
        ok = strict and env.elbow_worst <= ELBOW_LIMIT
        height = info["chin_z"] if ok else env.hang_chin_z
        best = max(best, height)
        total += min(height, TARGET)
        success = info["is_success"] and ok
        if done:
            break
    return (best if info["chin_z"] == info["chin_z"] else 0.0) + 0.2 * total / STEPS - max(env.elbow_worst - ELBOW_LIMIT, 0) + success, best, success


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--strength", type=float)
    parser.add_argument("--knee-kg", type=float, default=1.0)
    parser.add_argument("--generations", type=int, default=40)
    parser.add_argument("--population", type=int, default=96)
    parser.add_argument("--workers", type=int, default=mp.cpu_count())
    parser.add_argument("--init", help="zacznij od zapisanego ruchu (.npy)")
    parser.add_argument("--free-style", action="store_true", help="zamach dozwolony")
    parser.add_argument("--boost", type=float, default=1.0, help="mnożnik wszystkich mięśni ponad kalibrację")
    parser.add_argument("--out", default="runs/feasibility")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    options = (args.strength, args.knee_kg, args.free_style, args.boost)
    init(*options)
    size = KEYS * env.action_space.shape[0]
    mean, std = np.zeros(size), np.full(size, 0.7)
    if args.init:
        mean, std = load_params(args.init, env), np.full(size, 0.3)
    record = -1e9
    with mp.get_context("spawn").Pool(args.workers, init, options) as pool:
        for generation in range(args.generations):
            start = time.time()
            population = np.clip(mean + std * rng.standard_normal((args.population, size)), -1, 1)
            results = pool.map(rollout, population)
            order = np.argsort([result[0] for result in results])[::-1]
            elite = population[order[:args.population // 8]]
            mean = elite.mean(0)
            std = np.maximum(elite.std(0), 0.1)
            height = results[order[0]][1]
            if results[order[0]][0] > record:
                record = results[order[0]][0]
                np.save(out / "strict.npy", population[order[0]])
            print(f"pokolenie {generation}: broda {height:.3f} m (cel {TARGET:.2f}), {time.time() - start:.0f} s", flush=True)
            if results[order[0]][2]:
                print("ZALICZONE")
                break
