"""Sprawdza GymSimChinUp-v0: pełny zwis, broda pod drążkiem, dłonie trzymają przy dowolnych akcjach."""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym_sim.chinup_env import BAR_TOP, ChinUpEnv

env = ChinUpEnv()
m, d = env.model, env.data
env.reset(seed=0)
env._reset_data(0.0)
print(f"mięśni {m.nu}, wyjść sterujących {env.action_space.shape[0]}, wejść {env.observation_space.shape[0]}, "
      f"masa {m.body_mass.sum():.1f} kg")
assert m.nu == 700 and env.group.max() + 1 == env.action_space.shape[0]
names = [m.actuator(i).name for i in range(m.nu)]
assert all(env.group[i] == env.group[names.index(n[:-1] + "l")] for i, n in enumerate(names) if n.endswith("_r")), "lewa != prawa"
start = float(env.chin()[2])
print(f"broda na starcie: {start:.2f} m, góra drążka: {BAR_TOP:.2f} m")
assert start < BAR_TOP - 0.4
for part in ("hand", "humerus", "radius", "tibia"):  # zwis ma być prosty: lewa strona = lustro prawej
    diff = np.linalg.norm(d.body(part + "_r").xpos * [1, -1, 1] - d.body(part + "_l").xpos)
    print(f"asymetria {part}: {diff * 100:.1f} cm")
    assert diff < 0.03, part


def grip_error():
    """Największe rozejście się punktów chwytu dłoni i drążka [m]."""
    worst = 0.0
    for i in range(m.neq):
        if m.eq_type[i] == mujoco.mjtEq.mjEQ_CONNECT and env.data.eq_active[i]:
            hand, bar = m.eq_obj1id[i], m.eq_obj2id[i]
            a = env.data.xpos[hand] + env.data.xmat[hand].reshape(3, 3) @ m.eq_data[i][:3]
            worst = max(worst, np.linalg.norm(a - env.data.xpos[bar] - m.eq_data[i][3:6]))
    return worst


for name, value in (("luz", -1.0), ("maksimum", 1.0), ("losowo", None)):
    env.reset(seed=1)
    env.action_space.seed(1)
    for _ in range(150):
        action = env.action_space.sample() if value is None else np.full(env.action_space.shape, value)
        obs, reward, done, _, info = env.step(action)
        assert np.isfinite(obs).all() and reward <= 0 and not done, (name, reward, info)
    slip = grip_error()
    print(f"{name}: broda {info['chin_z']:.2f} m, odjazd dłoni {slip * 100:.1f} cm")
    assert slip < 0.01
print("OK")
