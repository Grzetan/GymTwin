#!/usr/bin/env python3
"""Zapisuje stany ciała z odtworzenia przykładu przy 1 kg (start prób w środku ruchu): python scripts/dip_states.py demos/x.npy"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym_sim.dip_env import DipEnv

path = Path(sys.argv[1])
env, actions = DipEnv(), np.load(path)
env.reset(seed=0)
env._reset_data(noise=0.0)
states = {k: [] for k in ("qpos", "qvel", "act", "held", "phase")}
for a in actions:
    for key, value in (("qpos", env.data.qpos), ("qvel", env.data.qvel), ("act", env.data.act), ("held", env.held), ("phase", env.phase)):
        states[key].append(np.array(value))
    info = env.step(a)[-1]
np.savez_compressed(path.with_name(path.stem + "_stany.npz"), **states)
print("zaliczone", info["is_success"], "kroków", len(actions))
