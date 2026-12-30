#!/usr/bin/env python3
"""Trening stania na rękach (SAC). Etapy (STAGES): najpierw znika rusztowanie w stawach, potem rośnie osłabienie
mięśni; następny etap, gdy sieć ustaje przy obecnym.

python scripts/train_handstand.py --out runs/hs [--steps 3000000] [--resume runs/hs] [--hours 2]
W katalogu: last.zip/last_norm.pkl, best_etapN.* (najdłużej stojąca przy etapie N), progress.csv.
"""
import argparse, os, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from gym_sim.handstand_env import STAGES, HandstandEnv
from train import fill_buffer, save


def make_env():
    from gym_sim.handstand_env import HandstandEnv
    return HandstandEnv()


def trial(env, model, normalizer, weak, assist):
    """Próba bez losowości: (sekundy, średnie odchylenie od pionu)."""
    env.reset(seed=0)
    env.set_assist(assist)
    env._reset_data(0.0, np.full(5, weak))
    obs, tilt = env._obs(), []
    while True:
        action, _ = model.predict(normalizer.normalize_obs(obs), deterministic=True)
        obs, _, done, cut, info = env.step(action)
        tilt.append((info["trunk"] + info["legs"]) / 2)
        if done or cut:
            return info["stood"], float(np.mean(tilt)), info["reason"]


class Progress(BaseCallback):
    def __init__(self, out, every, advance, hours):
        super().__init__()
        self.out, self.every, self.advance, self.hours = out, every, advance, hours
        saved = out / "stage.txt"
        self.stage = int(saved.read_text()) if saved.exists() else 0
        self.episodes, self.best = [], 0.0

    def _on_training_start(self):
        self.training_env.env_method("set_stage", self.stage)
        self.eval_env = HandstandEnv(seconds=30)
        self.next, self.start, self.first = self.num_timesteps + self.every, time.time(), self.num_timesteps
        csv = self.out / "progress.csv"
        if not csv.exists():
            csv.write_text("kroki,kroki_na_s,etap,pomoc,ustane_10s_proc,sredni_czas_s,test_etapu_s,test_bez_pomocy_s,odchylenie_st\n")

    def _on_step(self):
        self.episodes += [(i["is_success"], i["stood"]) for i in self.locals["infos"] if "episode" in i]
        if self.num_timesteps < self.next:
            return True
        self.next += self.every
        recent, self.episodes = self.episodes[-200:] or [(False, 0.0)], self.episodes[-200:]
        assist, weakness = STAGES[self.stage]
        normalizer = self.model.get_vec_normalize_env()
        here, tilt, reason = trial(self.eval_env, self.model, normalizer, weakness, assist)
        alone = trial(self.eval_env, self.model, normalizer, 0.0, 0.0)[0]  # bez rusztowania i osłabienia
        success = 100 * np.mean([s for s, _ in recent])
        row = (self.num_timesteps, round((self.num_timesteps - self.first) / (time.time() - self.start)), self.stage,
               assist, round(success, 1), round(float(np.mean([t for _, t in recent])), 2), here, alone, round(tilt, 1))
        with open(self.out / "progress.csv", "a") as f:
            f.write(",".join(map(str, row)) + "\n")
        print(f"kroki {row[0]:>9} | {row[1]}/s | etap {self.stage}: pomoc {assist:g}, osłabienie {weakness:g} | ustane {row[4]}% "
              f"śr. {row[5]} s | test {here} s ({tilt:.1f}° od pionu{', ' + reason if reason else ''}) | BEZ POMOCY {alone} s", flush=True)
        save(self.model, self.out, "last")
        if here + alone >= self.best:
            self.best = here + alone
            save(self.model, self.out, f"best_etap{self.stage}")
        if self.stage < len(STAGES) - 1 and len(recent) >= 100 and success >= 100 * self.advance:
            self.stage += 1
            (self.out / "stage.txt").write_text(str(self.stage))
            self.training_env.env_method("set_stage", self.stage)
            self.episodes, self.best = [], 0.0
            print(f"=== etap {self.stage}: pomoc {STAGES[self.stage][0]:g}, osłabienie do {STAGES[self.stage][1]:g} ===", flush=True)
        return not self.hours or time.time() - self.start < 3600 * self.hours


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="runs/hs")
    parser.add_argument("--resume")
    parser.add_argument("--steps", type=int, default=5_000_000)
    parser.add_argument("--envs", type=int, default=min(os.cpu_count(), 32))
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--advance", type=float, default=0.6, help="udział ustanych prób, przy którym rośnie osłabienie")
    parser.add_argument("--hours", type=float, help="limit czasu")
    args = parser.parse_args()
    out = Path(args.resume or args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = make_vec_env(make_env, args.envs, seed=0, vec_env_cls=SubprocVecEnv)
    if args.resume:
        env = VecNormalize.load(str(out / "last_norm.pkl"), env)  # pickle: tylko własne treningi
        model = SAC.load(out / "last.zip", env=env)
        fill_buffer(model)
    else:
        env = VecNormalize(env, norm_reward=False)
        model = SAC("MlpPolicy", env, buffer_size=1_000_000, batch_size=512, gamma=0.99, learning_rate=3e-4,
                    train_freq=1, gradient_steps=max(1, args.envs // 8), ent_coef="auto_0.002",
                    policy_kwargs={"net_arch": [512, 512]}, seed=0, verbose=0)
        import torch
        with torch.no_grad():  # na start sieć prawie nic nie zmienia w napięciach trzymających pozę
            model.actor.mu.weight *= 0.01
            model.actor.mu.bias *= 0.0
            model.actor.log_std.weight *= 0.01
            model.actor.log_std.bias.fill_(-1.6)
        fill_buffer(model)
    model.learning_starts = 0
    model.learn(args.steps, callback=Progress(out, args.eval_every, args.advance, args.hours), reset_num_timesteps=not args.resume)
    save(model, out, "last")
    os._exit(0)
