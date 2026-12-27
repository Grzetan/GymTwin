"""Sprawdza GymSimChinUp-v0: pełny zwis, broda pod drążkiem, dłonie trzymają przy dowolnych akcjach."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym_sim.chinup_env import BAR, BAR_TOP, ChinUpEnv

env = ChinUpEnv()
env.reset(seed=0)
start = float(env.chin()[2])
print(f"broda na starcie: {start:.2f} m, góra drążka: {BAR_TOP:.2f} m")
assert start < BAR_TOP - 0.4
for part in ("lunate", "humerus", "radius", "tibia"):  # zwis ma być prosty: lewa strona = lustro prawej
    right = env.data.body(part if part in ("lunate", "humerus", "radius") else part + "_r").xpos
    diff = np.linalg.norm(right * [1, -1, 1] - env.data.body(part + "_l").xpos)
    print(f"asymetria {part}: {diff * 100:.1f} cm")
    assert diff < 0.03, part
grip = {s: env.data.body("lunate" + s).xpos.copy() for s in ("", "_l")}
for name, value in (("luz", -1.0), ("maksimum", 1.0), ("losowo", None)):
    env.reset(seed=1)
    env.action_space.seed(1)
    for _ in range(150):
        action = env.action_space.sample() if value is None else np.full(env.action_space.shape, value)
        obs, reward, done, _, info = env.step(action)
        assert np.isfinite(obs).all() and reward <= 0 and not done, (name, reward, info)
    slip = max(np.linalg.norm(env.data.body("lunate" + s).xpos - p) for s, p in grip.items())
    print(f"{name}: broda {info['chin_z']:.2f} m, odjazd dłoni {slip * 100:.1f} cm")
    assert slip < 0.01
print("OK")
