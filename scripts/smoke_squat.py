"""Uruchamia MSKBenchSquat-v0, mierzy szybkość i renderuje klatkę do docs/squat.png.

Linux bez monitora: MUJOCO_GL=egl python scripts/smoke_squat.py
"""
import time
from pathlib import Path

import gymnasium as gym
import imageio.v3 as iio
import mujoco
import msk_bench  # noqa: F401  (rejestruje środowiska)

env = gym.make("MSKBenchSquat-v0")
env.reset(seed=0)
env.action_space.seed(0)
sim = env.unwrapped.sim
model = getattr(sim.model, "ptr", sim.model)
data = getattr(sim.data, "ptr", sim.data)
print(f"mięśnie: {model.nu}, masa modelu: {sum(model.body_mass):.1f} kg")

steps = 1000
start = time.time()
for _ in range(steps):
    _, _, terminated, truncated, _ = env.step(env.action_space.sample())
    if terminated or truncated:
        env.reset()
print(f"kroki/s (1 proces, losowe akcje): {steps / (time.time() - start):.0f}")

env.reset(seed=0)
camera = mujoco.MjvCamera()
camera.lookat[:] = [0, 0, 0.9]
camera.distance, camera.azimuth, camera.elevation = 3, 135, -10
option = mujoco.MjvOption()
option.tendongroup[:] = 1  # pokaż wszystkie grupy mięśni
renderer = mujoco.Renderer(model, 480, 480)
renderer.update_scene(data, camera, option)
iio.imwrite(Path(__file__).resolve().parents[1] / "docs" / "squat.png", renderer.render())
renderer.close()
env.close()
