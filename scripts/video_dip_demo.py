#!/usr/bin/env python3
"""Film z powtórzenia znalezionego przez dip_search.py: odtwarza zapisane napięcia, na górze trzyma 1 s, potem puszcza.

MUJOCO_GL=egl python scripts/video_dip_demo.py demos/dip_ms700_1kg.npy [--out film.mp4]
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
args = parser.parse_args()
actions = np.load(args.actions)
env = DipEnv(render_mode=None if args.no_video else "rgb_array")


def play(seed=None, frame=None):
    env.reset(seed=seed or 0)
    env._start = None
    env._reset_data(noise=0.0 if seed is None else 0.01)
    worst = dict(elbow=0.0, legs=0.0, trunk=0.0)
    for a in actions:
        _, _, done, _, info = env.step(a)
        worst = dict(elbow=max(worst["elbow"], min(info["elbows"])), legs=max(worst["legs"], info["legs"]),
                     trunk=max(worst["trunk"], info["trunk"]))
        if frame:
            frame(info)
        if done:
            break
    return info, worst


info, worst = play()
print(f"zaliczone {info['is_success']}, {len(actions) / 50:.2f} s, zgięcie {worst['elbow']:.0f}°, nogi {worst['legs']:.0f}°, tułów {worst['trunk']:.0f}°")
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
        write("start: podpór")
    play(frame=lambda i: write(f"{'w górę' if i['phase'] else 'w dół'}\nłokcie {max(i['elbows']):.0f}°"))
    for _ in range(50):
        env.step(actions[-1])
        write("zaliczone")
    for k in range(100):  # stopniowo odpuszcza napięcie
        env.step((actions[-1] + 1) * max(1 - k / 50, 0) - 1)
        write("zaliczone")
print(target)
