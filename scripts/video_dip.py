#!/usr/bin/env python3
"""Film z dipa. Sieć nie umie jeszcze sama zacząć zejścia z prostych łokci, więc na start dostaje stałe, niskie
napięcie mięśni, aż łokcie zegną się do --unlock stopni; dalej steruje sieć. Podpis na filmie to mówi.

MUJOCO_GL=egl python scripts/video_dip.py models/dip_ms700_1kg [--unlock 35]
"""
import argparse, sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from gym_sim.dip_env import DipEnv

parser = argparse.ArgumentParser()
parser.add_argument("run")
parser.add_argument("--name", default="last")
parser.add_argument("--unlock", type=float, default=35.0)
parser.add_argument("--from-bottom", action="store_true", help="start na dole: pokazuje samo wypchnięcie")
parser.add_argument("--leg-limit", type=float, default=30.0, help="granica nóg; zasady właściciela to 30")
args = parser.parse_args()
run = Path(args.run)
env = DipEnv(render_mode="rgb_array", leg_limit=args.leg_limit)
# pliki .pkl to pickle: wczytuj tylko własne treningi
norm = VecNormalize.load(str(run / f"{args.name}_norm.pkl"), DummyVecEnv([DipEnv]))
model = SAC.load(run / f"{args.name}.zip", device="cpu")
unlock = np.full(env.action_space.shape, -1.0)
unlock[np.unique(env.group[env.tense])] = -0.9  # pobudzenie 0,05
env.reset(seed=0)
if args.from_bottom:
    env._start = len(env.waypoints) - 1
env._reset_data(noise=0.0)
note = f"\nnogi do {args.leg_limit:.0f}°: wg zasad niezaliczone" if args.leg_limit > 30 else ""
font = ImageFont.truetype("DejaVuSans.ttf", 22)


def frame(text):
    image = Image.fromarray(env.render(115, -8))
    ImageDraw.Draw(image).text((10, 8), text, fill=(20, 20, 20), font=font)
    return np.asarray(image)


obs, free, info = env._obs(), False, {"is_success": False}
with imageio.get_writer(run / "dip.mp4", fps=50, quality=8, macro_block_size=4) as writer:
    for _ in range(25):
        writer.append_data(frame(("start: na dole" if args.from_bottom else "start: podpór") + note))
    for step in range(400):
        free = free or max(env.elbows()) >= args.unlock
        action = model.predict(norm.normalize_obs(obs), deterministic=True)[0] if free else unlock
        obs, _, done, _, info = env.step(action)
        writer.append_data(frame(("steruje sieć" if free else "start zejścia: zadany ręcznie") + note))
        if done:
            break
    if not info["is_success"]:
        why = "nogi ponad 30° od pionu" if info["swung"] else "przewrócenie" if info["fallen"] else "koniec czasu"
        last = frame(f"niezaliczone: {why}")
        for _ in range(75):
            writer.append_data(last)
    if info["is_success"]:
        for _ in range(50):
            env.step(model.predict(norm.normalize_obs(env._obs()), deterministic=True)[0])
            writer.append_data(frame("w górze" + note if note else "zaliczone"))
print(f"{run / 'dip.mp4'}: zaliczone {info['is_success']}, {(step + 1) / 50:.2f} s")
