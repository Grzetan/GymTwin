#!/usr/bin/env python3
"""Przeszukiwanie ustawień sterownika z dip_demo.py aż powtórzenie będzie zaliczone wg zasad (CEM).

python scripts/dip_search.py --minutes 30 --workers 4   -> runs/dip_search/{best.npy,best.json}
"""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dip_demo
from gym_sim.dip_env import DipEnv

# nazwa: (dół, góra, start, czy w skali logarytmicznej)
SPACE = {"down": (0.6, 4.0, 1.5, False), "up": (0.6, 4.0, 1.5, False), "pause": (0.0, 0.8, 0.2, False),
         "deep": (0.72, 1.0, 0.85, False), "kp": (20, 600, 100, True), "damping": (0.4, 2.5, 1.0, True),
         "weight": (0.05, 8.0, 3.0, True), "effort": (0.02, 5.0, 0.1, True), "lead": (1.0, 6.0, 4.0, False),
         "tilt": (-0.35, 0.35, 0.0, False), "hip": (-0.4, 0.4, 0.0, False), "shoulder": (-0.4, 0.4, 0.0, False),
         "w_root": (0.01, 3.0, 0.2, True), "w_elbow": (0.2, 10, 2.0, True), "w_shoulder": (0.2, 10, 1.0, True),
         "w_leg": (0.1, 10, 1.0, True), "w_rest": (0.1, 10, 1.0, True),
         "push": (0.0, 1.0, 0.7, False), "ramp": (0.0, 0.5, 0.1, False),
         "com": (0.3, 100, 10, True), "com_kp": (5, 300, 40, True), "com_x": (-0.04, 0.04, 0.0, False)}
env = None


def unit(x, lo, hi, log):
    return float(lo * (hi / lo) ** x if log else lo + (hi - lo) * x)


def decode(v):
    p = {k: unit(np.clip(x, 0, 1), lo, hi, log) for x, (k, (lo, hi, _, log)) in zip(v, SPACE.items())}
    p["scale"] = {k: p.pop("w_" + k) for k in ("root", "elbow", "shoulder", "leg", "rest")}
    return p


def start():
    return np.array([np.log(s / lo) / np.log(hi / lo) if log else (s - lo) / (hi - lo) for lo, hi, s, log in SPACE.values()])


def evaluate(v):
    global env
    env = env or DipEnv()
    try:
        actions, info, worst = dip_demo.run(env, **decode(v))
    except (np.linalg.LinAlgError, ValueError):
        return -1.0, None, "błąd"
    best = max(info["progress"], 0.5 if info["phase"] else 0.0)
    # dalej w powtórzeniu > dłużej > zapas na nogach i tułowiu
    score = (10 * best + 4 * info["held"] / 25 + 20 * info["is_success"] + min(len(actions), 250) / 250
             + 2 * min(worst["elbow"], 92) / 92 - max(worst["legs"] - 25, 0) / 20 - max(worst["trunk"] - 40, 0) / 40)
    if info["is_success"]:  # wśród zaliczonych wygrywa ładniejsze: tułów i nogi bliżej pionu
        score += 5 - max(worst["trunk"] - 25, 0) / 10 - max(worst["legs"] - 15, 0) / 15
    score -= min(abs(env.balance()), 0.3) * 10  # kończy nad chwytem
    text = (f"postęp {info['progress']:.2f} faza {info['phase']} kroki {len(actions)} zgięcie {worst['elbow']:.0f} "
            f"nogi {worst['legs']:.0f} tułów {worst['trunk']:.0f} held {info['held']} balans {100 * env.balance():+.0f} cm"
            + (" ZALICZONE" if info["is_success"] else " nogi!" if info["swung"] else " upadek" if info["fallen"] else ""))
    return float(score), actions if info["is_success"] or score > 0 else None, text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--population", type=int, default=80)
    parser.add_argument("--out", default="runs/dip_search")
    parser.add_argument("--from", dest="source", help="best.json z wcześniejszego szukania jako punkt startowy")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    mean, std = start(), np.full(len(SPACE), 0.25)
    if args.source:
        p = json.loads(Path(args.source).read_text())
        p |= {"w_" + k: x for k, x in p.pop("scale").items()}
        mean = np.clip([np.log(p[k] / lo) / np.log(hi / lo) if log else (p[k] - lo) / (hi - lo)
                        for k, (lo, hi, _, log) in SPACE.items()], 0, 1)
        std = np.full(len(SPACE), 0.1)
    best, began, generation = -np.inf, time.time(), 0
    with Pool(args.workers) as pool:
        while time.time() - began < args.minutes * 60:
            sample = np.clip(mean + std * rng.standard_normal((args.population, len(SPACE))), 0, 1)
            sample[0] = mean
            results = pool.map(evaluate, sample, chunksize=1)
            order = np.argsort([-r[0] for r in results])
            elite = sample[order[: args.population // 6]]
            mean = 0.3 * mean + 0.7 * elite.mean(0)
            std = np.maximum(0.3 * std + 0.7 * elite.std(0), 0.04)
            top = results[order[0]]
            if top[0] > best and top[1] is not None:
                best = top[0]
                np.save(out / "best.npy", top[1])
                (out / "best.json").write_text(json.dumps(decode(sample[order[0]]) | {"wynik": top[2]}, indent=1))
            generation += 1
            count = sum("ZALICZONE" in r[2] for r in results)
            print(f"pokolenie {generation} ({time.time() - began:.0f} s): {top[2]} | zaliczonych {count}/{args.population}", flush=True)
