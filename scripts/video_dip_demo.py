#!/usr/bin/env python3
"""Film z powtórzenia znalezionego przez dip_search.py: odtwarza zapisane napięcia, na górze trzyma 1 s, potem puszcza.

MUJOCO_GL=egl python scripts/video_dip_demo.py demos/dip_ms700_1kg.npy [--out film.mp4]

Z wytrenowaną siecią (poprawki do przykładu, trening z --demo): --model runs/dip/best_10kg --kg 10 --out film.mp4
"""
import argparse, sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym_sim.dip_env import DipEnv

parser = argparse.ArgumentParser()
parser.add_argument("actions")
parser.add_argument("--out")
parser.add_argument("--no-video", action="store_true", help="tylko sprawdź zaliczenie, też z zaburzonym startem")
parser.add_argument("--model", help="ścieżka sieci bez .zip (obok leży _norm.pkl); tylko własne treningi")
parser.add_argument("--kg", type=float, default=1.0, help="ciężar przy kostkach")
args = parser.parse_args()
actions = np.load(args.actions)
env = DipEnv(ankle_kg=args.kg, demo=args.actions if args.model else None,
             render_mode=None if args.no_video else "rgb_array")
policy = None
if args.model:
    import pickle
    from stable_baselines3 import SAC
    network = SAC.load(args.model + ".zip", device="cpu")
    with open(args.model + "_norm.pkl", "rb") as f:  # pickle: tylko własne treningi
        normalizer = pickle.load(f)

    def policy():
        return network.predict(normalizer.normalize_obs(env._obs()), deterministic=True)[0]


taken = []


def play(seed=None, frame=None):
    env.reset(seed=seed or 0)
    env._start = None
    env._reset_data(noise=0.0 if seed is None else 0.01)
    worst = dict(elbow=0.0, legs=0.0, trunk=0.0)
    taken.clear()
    for t in range(len(actions) + 75 if policy else len(actions)):
        a = policy() if policy else actions[t]
        taken.append(a)
        _, _, done, _, info = env.step(a)
        worst = dict(elbow=max(worst["elbow"], min(info["elbows"])), legs=max(worst["legs"], info["legs"]),
                     trunk=max(worst["trunk"], info["trunk"]))
        if frame:
            frame(info)
        if done:
            break
    return info, worst


info, worst = play()
print(f"{args.kg:g} kg: zaliczone {info['is_success']}, {len(taken) / 50:.2f} s, zgięcie {worst['elbow']:.0f}°, nogi {worst['legs']:.0f}°, tułów {worst['trunk']:.0f}°")
if args.no_video:
    ok = sum(play(seed)[0]["is_success"] for seed in range(1, 21))
    print(f"z zaburzonym startem: {ok}/20")
    sys.exit()

font = ImageFont.truetype("DejaVuSans.ttf", 22)
target = Path(args.out or Path(args.actions).with_suffix(".mp4"))
with imageio.get_writer(target, fps=50, quality=8, macro_block_size=4) as writer:
    def write(text):
        image = Image.fromarray(env.render(115, -8))
        ImageDraw.Draw(image).multiline_text((10, 8), text, fill=(20, 20, 20), font=font)
        writer.append_data(np.asarray(image))

    env.reset(seed=0)
    env._start = None
    env._reset_data(noise=0.0)
    for _ in range(25):
        write(f"{args.kg:g} kg\nstart: podpór")
    info, _ = play(frame=lambda i: write(f"{args.kg:g} kg, {'w górę' if i['phase'] else 'w dół'}\nłokcie {max(i['elbows']):.0f}°"))
    # ostatnie napięcia wysłane do mięśni (z siecią: przykład plus poprawka)
    last = 2 * np.bincount(env.group, env.data.ctrl) / np.bincount(env.group) - 1
    env.demo, keep = None, env.demo
    for _ in range(50):
        env.step(last)
        write("zaliczone" if info["is_success"] else "niezaliczone")
    for k in range(100):  # stopniowo odpuszcza napięcie
        env.step((last + 1) * max(1 - k / 50, 0) - 1)
        write("zaliczone" if info["is_success"] else "niezaliczone")
    env.demo = keep
print(target)
