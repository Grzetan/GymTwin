"""Sprawdza GymSimChinUp-v0: pełny zwis, broda pod drążkiem, dłonie trzymają przy dowolnych akcjach."""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym_sim.chinup_env import BAR, BAR_TOP, ChinUpEnv

env = ChinUpEnv(strength=1.0)
m, d = env.model, env.data
env.reset(seed=0)
env._reset_data(0.0)
# nadchwyt: kciuki do środka; zgięcie łokcia cofa dłoń (łokieć idzie przed ciało)
assert d.body("distal_thumb").xpos[1] - d.body("distph5").xpos[1] > 0.03, "to nie jest nadchwyt"
before = d.body("lunate").xpos[0]
d.qpos[m.joint("elbow_flexion").qposadr[0]] += 0.5
mujoco.mj_kinematics(m, d)
assert d.body("lunate").xpos[0] - before < -0.05, "łokcie zginają się w złą stronę"
env.reset(seed=0)
start = float(env.chin()[2])
print(f"broda na starcie: {start:.2f} m, góra drążka: {BAR_TOP:.2f} m")
assert start < BAR_TOP - 0.4
for part in ("lunate", "humerus", "radius", "tibia"):  # zwis ma być prosty: lewa strona = lustro prawej
    right = env.data.body(part if part in ("lunate", "humerus", "radius") else part + "_r").xpos
    diff = np.linalg.norm(right * [1, -1, 1] - env.data.body(part + "_l").xpos)
    print(f"asymetria {part}: {diff * 100:.1f} cm")
    assert diff < 0.03, part
def grip_error():
    """Największe rozejście się punktów chwytu dłoni i drążka [m]."""
    m, d, worst = env.model, env.data, 0.0
    for i in range(m.neq):
        if m.eq_type[i] == mujoco.mjtEq.mjEQ_CONNECT and d.eq_active[i]:
            hand, bar = m.eq_obj1id[i], m.eq_obj2id[i]
            a = d.xpos[hand] + d.xmat[hand].reshape(3, 3) @ m.eq_data[i][:3]
            worst = max(worst, np.linalg.norm(a - d.xpos[bar] - m.eq_data[i][3:6]))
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
