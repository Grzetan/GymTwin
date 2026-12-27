#!/usr/bin/env python3
"""Czy ten ludzik w ogóle może się podciągnąć? Optymalizacja (CEM) przebiegu pobudzeń w czasie, bez sieci.

python scripts/feasibility.py [--strength 3.0] [--generations 40] [--out runs/feasibility]
"""
import argparse, multiprocessing as mp, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym_sim.chinup_env import ELBOW_LIMIT, TARGET, UPRIGHT_LIMIT, ChinUpEnv

STEPS, KEYS = 125, 6  # 2,5 s ruchu, 6 punktów w czasie
env = None


def init(strength, knee_kg=1.0):
    global env
    env = ChinUpEnv(strength=strength, knee_kg=knee_kg)


def plan(params):
    keys = params.reshape(KEYS, -1)
    at = np.linspace(0, KEYS - 1, STEPS)
    return np.array([np.interp(at, np.arange(KEYS), column) for column in keys.T]).T


def rollout(params):
    env.reset(seed=0)
    env._reset_data(noise=0.0)
    best, total = -1e9, 0.0
    for action in plan(params):
        _, _, done, _, info = env.step(action)
        # wysokość liczy się tylko w pionie i z łokciami przed ciałem
        ok = max(info["trunk"], info["legs"]) <= UPRIGHT_LIMIT and env.elbow_worst <= ELBOW_LIMIT
        height = info["chin_z"] if ok else env.hang_chin_z
        best = max(best, height)
        total += min(height, TARGET)
        if done:
            break
    return (best if info["chin_z"] == info["chin_z"] else 0.0) + 0.2 * total / STEPS - max(env.elbow_worst - ELBOW_LIMIT, 0), best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--strength", type=float, default=3.0)
    parser.add_argument("--knee-kg", type=float, default=1.0)
    parser.add_argument("--generations", type=int, default=40)
    parser.add_argument("--population", type=int, default=96)
    parser.add_argument("--workers", type=int, default=mp.cpu_count())
    parser.add_argument("--init", help="zacznij od zapisanego ruchu (.npy)")
    parser.add_argument("--out", default="runs/feasibility")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    init(args.strength, args.knee_kg)
    size = KEYS * env.action_space.shape[0]
    mean, std = np.zeros(size), np.full(size, 0.7)
    if args.init:
        mean, std = np.load(args.init), np.full(size, 0.3)
    record = -1e9
    with mp.get_context("spawn").Pool(args.workers, init, (args.strength, args.knee_kg)) as pool:
        for generation in range(args.generations):
            start = time.time()
            population = np.clip(mean + std * rng.standard_normal((args.population, size)), -1, 1)
            results = pool.map(rollout, population)
            order = np.argsort([score for score, _ in results])[::-1]
            elite = population[order[:args.population // 8]]
            mean = elite.mean(0)
            std = np.maximum(elite.std(0), 0.1)
            height = results[order[0]][1]
            if results[order[0]][0] > record:
                record = results[order[0]][0]
                np.save(out / f"strict_x{args.strength}.npy", population[order[0]])
            print(f"pokolenie {generation}: broda {height:.3f} m (cel {TARGET:.2f}), {time.time() - start:.0f} s", flush=True)
            if height > TARGET + 0.005:  # z małym zapasem, żeby przykład przechodził też z szumem
                print("ZALICZONE")
                break
