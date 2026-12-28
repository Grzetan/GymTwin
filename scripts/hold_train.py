#!/usr/bin/env python3
"""Czy sieć utrzyma brodę nad drążkiem? Start w pozie z brodą 2 cm nad drążkiem, 3 s trzymania (SAC).

Akcja to poprawka do pobudzeń startowych (z hold_sim.py), więc zerowa akcja = "napnij tak jak na starcie",
a pełny zakres 0..1 nadal jest dostępny. Uruchomienie: python scripts/hold_train.py --out runs/hold
"""
import argparse, os, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco, numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from gym_sim.chinup_env import BAR_TOP, ChinUpEnv

STEPS = 150  # 3 s
FALL = 2.15  # poniżej tej wysokości próba się kończy


class HoldEnv(ChinUpEnv):
    def __init__(self, pose=str(ROOT / "demos/hold_pose_2.34.npz"), boost=1.0, **kwargs):
        saved = np.load(pose)
        self.pose, self.base = None, saved["a"]
        super().__init__(**kwargs)
        self.pose = saved["q"]
        self.model.actuator_gainprm[:, 2] *= boost  # kontrola: silniejsze mięśnie
        self.model.actuator_biasprm[:, 2] *= boost
        self.limit = STEPS

    def _reset_data(self, noise):
        super()._reset_data(noise)
        if self.pose is None:  # w trakcie budowy klasy bazowej
            return
        self.data.qpos[:] = self.pose
        self.data.act[:] = self.base[self.group]  # mięśnie już napięte
        mujoco.mj_forward(self.model, self.data)
        self.count = 0

    def step(self, action):
        activation = np.clip(self.base + action, 0, 1)
        obs, _, unstable_done, _, info = super().step(2 * activation - 1)
        unstable = unstable_done and not info["is_success"]
        chin = info["chin_z"]
        self.count += 1
        reward = 1 - np.clip((2.34 - chin) / 0.2, 0, 1) + 0.5 * (chin > BAR_TOP)
        reward -= (max(info["trunk"] - 40, 0) + max(info["legs"] - 40, 0)) / 30 + max(info["elbow"] - 0.05, 0) / 0.1
        reward = 0.0 if unstable else max(float(reward), 0.0)  # nigdy ujemna: nie opłaca się spaść
        fell = unstable or chin < FALL
        info = {**info, "above": bool(chin > BAR_TOP)}
        info.pop("is_success")
        return obs, reward, bool(fell), bool(not fell and self.count >= self.limit), info


def make_env(boost=1.0):
    return HoldEnv(boost=boost)


def evaluate(model, normalizer, env, seed=None, seconds=3):
    """(sekundy z brodą nad drążkiem, sekundy do upadku, broda na końcu)"""
    env.limit = int(seconds * 50)
    obs, _ = env.reset(seed=0 if seed is None else seed)
    if seed is None:
        env._reset_data(noise=0.0)
        obs = env._obs()
    above = 0
    for step in range(env.limit):
        action, _ = model.predict(normalizer.normalize_obs(obs), deterministic=True)
        obs, _, fell, done, info = env.step(action)
        above += info["above"]
        if fell or done:
            break
    env.limit = STEPS
    return above / 50, (step + 1) / 50, info["chin_z"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="runs/hold")
    parser.add_argument("--steps", type=int, default=600_000)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--boost", type=float, default=1.0, help="mnożnik siły wszystkich mięśni (kontrola metody)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = VecNormalize(make_vec_env(make_env, args.envs, seed=0, vec_env_cls=SubprocVecEnv,
                                    env_kwargs={"boost": args.boost}), norm_reward=False)
    model = SAC("MlpPolicy", env, buffer_size=600_000, batch_size=512, gamma=0.98, learning_rate=3e-4,
                learning_starts=5_000, train_freq=1, gradient_steps=max(1, args.envs // 8), ent_coef="auto_0.02",
                policy_kwargs={"net_arch": [512, 512]}, seed=0)
    import torch
    with torch.no_grad():  # zaczynaj blisko pobudzeń startowych, z małym szumem
        model.actor.mu.weight *= 0.01
        model.actor.mu.bias.zero_()
        model.actor.log_std.weight *= 0.01
        model.actor.log_std.bias.fill_(-2.5)
    probe, best, start = HoldEnv(boost=args.boost), -1.0, time.time()
    while model.num_timesteps < args.steps:
        model.learn(25_000, reset_num_timesteps=False)
        above, alive, chin = evaluate(model, env, probe)
        print(f"kroki {model.num_timesteps:>7} | {model.num_timesteps / (time.time() - start):.0f}/s | nad drążkiem "
              f"{above:.2f} s, do upadku {alive:.2f} s z 3, broda na końcu {chin:.3f}", flush=True)
        score = above + 0.01 * alive + 0.001 * chin
        if score > best:
            best = score
            model.save(out / "best.zip")
            env.save(str(out / "best_norm.pkl"))
    os._exit(0)
