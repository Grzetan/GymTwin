#!/usr/bin/env python3
"""Nagrywa próbę wytrenowanego modelu: MUJOCO_GL=egl python scripts/video.py runs/chinup [--name best]"""
import argparse, re, sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from gym_sim.chinup_env import ChinUpEnv
from gym_sim.dip_env import DipEnv
from feasibility import plan

parser = argparse.ArgumentParser()
parser.add_argument("run")
parser.add_argument("--exercise", choices=("chinup", "dip"), default="chinup")
parser.add_argument("--name", default="best")
parser.add_argument("--strength", type=float)
parser.add_argument("--target", type=float, help="wysokość brody do zaliczenia [m]")
parser.add_argument("--knee-kg", type=float, help="domyślnie z nazwy modelu (best_50kg) albo z knee_kg.txt")
parser.add_argument("--free-style", action="store_true")
parser.add_argument("--plan", help="zamiast sieci odtwórz ruch znaleziony przez feasibility.py (plik .npy)")
args = parser.parse_args()
run = Path(args.run)
if args.knee_kg is None:  # bez tego film pokazywałby 1 kg także dla modelu z dużym ciężarem
    named, saved = re.search(r"_([\d.]+)kg$", args.name), run / "knee_kg.txt"
    args.knee_kg = float(named[1]) if named else float(saved.read_text()) if saved.exists() else 1.0
print(f"ciężar: {args.knee_kg:g} kg")
def make(render=None):
    if args.exercise == "dip":
        return DipEnv(ankle_kg=args.knee_kg, strength=args.strength, render_mode=render)
    return ChinUpEnv(knee_kg=args.knee_kg, strength=args.strength, render_mode=render, upright=not args.free_style, **({"target": args.target} if args.target else {}))


env = make("rgb_array")
env.reset(seed=0)
env._reset_data(noise=0.0)
if args.plan:
    actions = iter(plan(np.load(args.plan)))
    policy = lambda obs: next(actions, None)
    target = run / "plan.mp4"
else:
    # pliki .pkl to pickle: wczytuj tylko własne treningi
    norm = VecNormalize.load(str(run / f"{args.name}_norm.pkl"), DummyVecEnv([make]))
    model = SAC.load(run / f"{args.name}.zip", device="cpu")
    policy = lambda obs: model.predict(norm.normalize_obs(obs), deterministic=True)[0]
    target = run / f"{args.name}.mp4"
dip = args.exercise == "dip"
obs, highest = env._obs(), 0.0 if dip else env.hang_chin_z
worst = [0.0, 0.0]
with imageio.get_writer(target, fps=50, quality=8) as writer:
    for _ in range(25):
        writer.append_data(env.render())
    for step in range(400 if dip else 250):
        action = policy(obs)
        if action is None:
            break
        obs, _, done, _, info = env.step(action)
        highest = max(highest, info.get("progress", info.get("chin_z")))
        worst = [max(worst[0], info["trunk"]), max(worst[1], info["legs"])]
        writer.append_data(env.render())
        if done:
            break
    reached = info["is_success"]
    if dip:
        print(f"faza {info['phase']}, łokcie na końcu {max(info['elbows']):.0f}°, przewrócony: {info['fallen']}")
    else:
        print(f"łokcie maks. {env.elbow_worst * 100:.0f} cm za linią bark-nadgarstek")
    seconds = (step + 1) / 50
    last = action if action is not None else np.full(env.action_space.shape, -1.0)
    if dip and reached:  # sekunda trzymania na górze, zanim puści napięcie
        for _ in range(50):
            last = policy(env._obs())
            env.step(last)
            writer.append_data(env.render())
    for i in range(100):  # 2 s: w pół sekundy puszcza napięcie mięśni i opada
        release = min(i / 25, 1.0)
        env.step((1 - release) * last - release)
        writer.append_data(env.render())
print(f"{target}: {'postęp' if dip else 'broda max'} {highest:.3f}, {'ZALICZONE' if reached else 'niezaliczone'}, {seconds:.1f} s, max odchylenie tułów {worst[0]:.0f}°, nogi {worst[1]:.0f}°")
