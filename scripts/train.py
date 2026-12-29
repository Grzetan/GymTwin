#!/usr/bin/env python3
"""Trening chin-upa (SAC). Przerwanie Ctrl+C zapisuje stan; wznowienie: --resume runs/nazwa.

python scripts/train.py --out runs/chinup --steps 20000000
W katalogu wyjściowym: best.zip + best_norm.pkl (najwyższa broda w ewaluacji), last.*, progress.csv.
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

from gym_sim.chinup_env import TARGET, ChinUpEnv
from gym_sim.dip_env import LEG_STAGES, DipEnv
from feasibility import plan


def seed_with_plan(model, path, steps=60_000, clone_updates=3000):
    """Start z przykładem: wypełnia bufor ruchem z feasibility.py (z losowymi zaburzeniami) i uczy z niego
    sieć sterującą, zanim zacznie się właściwy trening. Bez tego trudne ruchy (np. w pionie) są nie do trafienia."""
    env = model.get_env()
    actions = plan(np.load(path))
    rng = np.random.default_rng(0)
    noise = np.linspace(0.0, 0.3, env.num_envs)[:, None]
    env.reset()
    clock = np.zeros(env.num_envs, int)
    successes = episodes = 0
    obs = env.get_original_obs()
    for _ in range(steps // env.num_envs):
        action = actions[np.minimum(clock, len(actions) - 1)] + noise * rng.standard_normal((env.num_envs, actions.shape[1]))
        action = np.clip(action, -1, 1).astype(np.float32)
        _, reward, done, infos = env.step(action)
        following = env.get_original_obs()
        for i in np.flatnonzero(done):
            following[i] = env.unnormalize_obs(infos[i]["terminal_observation"])
            episodes += 1
            successes += infos[i].get("is_success", False)
        model.replay_buffer.add(obs, following, action, reward, done, infos)
        obs = env.get_original_obs()
        clock = np.where(done, 0, clock + 1)
        # po wykonaniu ruchu i chwili przytrzymania zacznij od nowa
        for i in np.flatnonzero(clock >= len(actions) + 25):
            obs[i] = env.env_method("reset", indices=int(i))[0][0]
            clock[i] = 0
    print(f"przykład: {episodes} prób zakończonych, zaliczone {successes}", flush=True)
    for _ in range(clone_updates):
        batch = model.replay_buffer.sample(512, env=model.get_vec_normalize_env())
        mean, _, _ = model.actor.get_action_dist_params(batch.observations)
        loss = ((mean.tanh() - batch.actions) ** 2).mean()
        model.actor.optimizer.zero_grad()
        loss.backward()
        model.actor.optimizer.step()
    print(f"sieć po naśladowaniu przykładu: błąd {loss.item():.3f}", flush=True)


def fill_buffer(model, steps=30_000):
    env = model.get_env()
    env.reset()
    obs = env.get_original_obs()
    for _ in range(steps // env.num_envs):
        action, _ = model.predict(env.normalize_obs(obs), deterministic=False)
        _, reward, done, infos = env.step(action)
        following = env.get_original_obs()
        for i in np.flatnonzero(done):
            following[i] = env.unnormalize_obs(infos[i]["terminal_observation"])
        model.replay_buffer.add(obs, following, action, reward, done, infos)
        obs = env.get_original_obs()


class Progress(BaseCallback):
    def __init__(self, out, every, args):
        super().__init__()
        self.out, self.every, self.args = out, every, args
        self.episodes, self.best, self.advance = [], -np.inf, False
        saved = out / "leg_stage.txt"
        self.stage = int(saved.read_text()) if saved.exists() else 0
        if args.exercise == "dip" and args.demo:
            self.stage = len(LEG_STAGES) - 1  # przykład mieści się w docelowej granicy nóg

    def _on_training_start(self):
        self.next = self.num_timesteps + self.every
        self.start, self.first = time.time(), self.num_timesteps
        self.advance = False
        if self.args.exercise == "dip":
            self.training_env.env_method("set_legs", *LEG_STAGES[self.stage])
            self.eval_env = DipEnv(ankle_kg=self.args.knee_kg, strength=self.args.strength, demo=self.args.demo)
        else:
            self.eval_env = ChinUpEnv(knee_kg=self.args.knee_kg, strength=self.args.strength, upright=not self.args.free_style, target=self.args.target)
        csv = self.out / "progress.csv"
        if not csv.exists():
            csv.write_text("kroki,kroki_na_s,zaliczone_proc,broda_srednia,broda_test,zaliczone_test,tulow_max_st,nogi_max_st,ciezar_kg,lokcie_cm\n")
        elif (self.out / "best_height.txt").exists():
            self.best = float((self.out / "best_height.txt").read_text())

    def evaluate(self):
        """Jedna próba bez losowości: najlepszy wynik (chin-up: broda [m], dip: postęp 0..1) i czy zaliczona."""
        env = self.eval_env
        env.reset(seed=0)
        env._reset_data(noise=0.0)
        obs, highest = env._obs(), 0.0 if self.args.exercise == "dip" else env.hang_chin_z
        self.tilt = [0.0, 0.0]
        for _ in range(400 if self.args.exercise == "dip" else 250):
            action, _ = self.model.predict(self.training_env.normalize_obs(obs), deterministic=True)
            obs, _, done, cut, info = env.step(action)
            highest = max(highest, info.get("progress", info.get("chin_z")))
            self.tilt = [max(self.tilt[0], info["trunk"]), max(self.tilt[1], info["legs"])]
            if done or cut:
                break
        return highest, info["is_success"]

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                self.episodes.append((info.get("is_success", False), info["chin_max"]))
        if self.num_timesteps >= self.next:
            self.next += self.every
            height, success = self.evaluate()
            tilt = self.tilt
            recent = self.episodes[-200:] or [(False, np.nan)]
            self.episodes = self.episodes[-200:]
            row = (self.num_timesteps, round((self.num_timesteps - self.first) / (time.time() - self.start)),
                   round(100 * np.mean([s for s, _ in recent]), 1), round(float(np.mean([h for _, h in recent])), 3),
                   round(height, 3), int(success), round(tilt[0]), round(tilt[1]), self.args.knee_kg, round(getattr(self.eval_env, "elbow_worst", 0) * 100))
            with open(self.out / "progress.csv", "a") as f:
                f.write(",".join(map(str, row)) + "\n")
            name, goal = ("postęp", 1.0) if self.args.exercise == "dip" else ("broda", self.args.target)
            print(f"{self.args.knee_kg:g} kg | kroki {row[0]:>10} | {row[1]} kroków/s | zaliczone {row[2]}% | {name} śr. {row[3]} test {row[4]} "
                  f"(cel {goal:.2f}) tułów {row[6]}° nogi {row[7]}°{' ZALICZONE' if success else ''}", flush=True)
            save(self.model, self.out, "last")
            # zaliczone próby są równe wysokością, więc nowsza zastępuje starszą
            score = height + (10 if success else 0)
            if score >= self.best or success:
                self.best = score
                (self.out / "best_height.txt").write_text(str(score))
                save(self.model, self.out, "best")
            # dip: nogi coraz ostrzej, gdy sieć zalicza przy obecnym etapie
            if (self.args.exercise == "dip" and self.stage < len(LEG_STAGES) - 1 and len(recent) >= 100
                    and np.mean([s for s, _ in recent]) >= self.args.leg_advance):
                save(self.model, self.out, f"legs_{LEG_STAGES[self.stage][0]:g}")
                self.stage += 1
                (self.out / "leg_stage.txt").write_text(str(self.stage))
                self.training_env.env_method("set_legs", *LEG_STAGES[self.stage])
                self.episodes = []
                print(f"=== nogi: granica {LEG_STAGES[self.stage][0]:g}°, waga kary {LEG_STAGES[self.stage][1]:g} ===", flush=True)
            # następny ciężar: model radzi sobie i w treningu, i w próbie bez losowości
            mastered = len(recent) >= 100 and np.mean([s for s, _ in recent]) >= self.args.advance and success
            raise_target = any(t > self.args.target for t in self.args.target_ladder)
            if mastered and raise_target:
                save(self.model, self.out, f"best_{self.args.target:g}m")
                self.advance = True
                return False
            if mastered and any(kg > self.args.knee_kg for kg in self.args.ladder):
                save(self.model, self.out, f"best_{self.args.knee_kg:g}kg")
                self.advance = True
                return False
        return True


class TrackHeight(__import__("gymnasium").Wrapper):
    def reset(self, **kwargs):
        self.highest = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        self.highest = max(self.highest, info.get("progress", info.get("chin_z")))
        info["chin_max"] = self.highest
        return obs, reward, done, truncated, info


def make_env(strength, knee_kg, upright, target=TARGET, exercise="chinup", demo=None):
    import gymnasium as gym
    import gym_sim.chinup_env  # noqa: F401  (rejestruje środowisko w procesie potomnym)
    import gym_sim.dip_env  # noqa: F401
    if exercise == "dip":
        return TrackHeight(gym.make("GymSimDip-v0", strength=strength, ankle_kg=knee_kg, random_start=True, demo=demo))
    return TrackHeight(gym.make("GymSimChinUp-v0", strength=strength, knee_kg=knee_kg, upright=upright, target=target))


def save(model, out, name):
    model.save(out / f"{name}.zip")
    model.get_vec_normalize_env().save(str(out / f"{name}_norm.pkl"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exercise", choices=("chinup", "dip"), default="chinup", help="dip: --knee-kg i --ladder to ciężar przy kostkach")
    parser.add_argument("--out", default="runs/chinup")
    parser.add_argument("--resume", help="katalog poprzedniego treningu (kontynuacja w tym samym miejscu)")
    parser.add_argument("--steps", type=int, default=20_000_000)
    parser.add_argument("--envs", type=int, default=min(os.cpu_count(), 24), help="równoległe symulacje")
    parser.add_argument("--strength", type=float, help="mnożnik mięśni spoza skalibrowanych grup (domyślnie z kalibracji)")
    parser.add_argument("--knee-kg", type=float, help="łączny ciężar przy kolanach na start [kg] (domyślnie 1 albo z --resume)")
    parser.add_argument("--ladder", type=lambda s: [float(x) for x in s.split(",")], default=[],
                        help="kolejne ciężary, np. 5,10,20: przejście po opanowaniu poprzedniego")
    parser.add_argument("--target-ladder", type=lambda s: [float(x) for x in s.split(",")], default=[],
                        help="kolejne progi brody [m], np. 2.2,2.3,2.36: przejście po opanowaniu poprzedniego")
    parser.add_argument("--advance", type=float, default=0.9, help="udział zaliczeń potrzebny do zwiększenia ciężaru")
    parser.add_argument("--free-style", action="store_true", help="bez wymogu pionu: zamach dozwolony")
    parser.add_argument("--buffer", type=int, default=1_000_000)
    parser.add_argument("--eval-every", type=int, default=100_000)
    parser.add_argument("--target", type=float, default=TARGET, help="wysokość brody do zaliczenia [m]")
    parser.add_argument("--leg-advance", type=float, default=0.5, help="dip: udział zaliczeń, przy którym granica nóg się zaostrza")
    parser.add_argument("--demo", help="ruch startowy (.npy): chin-up z feasibility.py; dip z dip_mpc.py (sieć uczy poprawek, podawać też przy --resume)")
    args = parser.parse_args()
    out = Path(args.resume or args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.knee_kg is None:
        saved = out / "knee_kg.txt"
        args.knee_kg = float(saved.read_text()) if args.resume and saved.exists() else 1.0

    def vec_env():
        (out / "knee_kg.txt").write_text(str(args.knee_kg))
        return make_vec_env(make_env, args.envs, seed=0, vec_env_cls=SubprocVecEnv, monitor_kwargs={"info_keywords": ()},
                            env_kwargs={"strength": args.strength, "knee_kg": args.knee_kg, "upright": not args.free_style, "target": args.target,
                                        "exercise": args.exercise, "demo": args.demo if args.exercise == "dip" else None})

    env = vec_env()
    updates = max(1, args.envs // 8)
    if args.resume:
        env = VecNormalize.load(str(out / "last_norm.pkl"), env)
        model = SAC.load(out / "last.zip", env=env)
        if (out / "buffer.pkl").exists():  # pickle: tylko własne treningi
            model.load_replay_buffer(out / "buffer.pkl")
        else:  # bez bufora: najpierw zbierz doświadczenia tą samą siecią (losowe akcje zepsułyby model)
            fill_buffer(model)
            model.learning_starts = 0
    else:
        env = VecNormalize(env, norm_reward=False)
        model = SAC("MlpPolicy", env, buffer_size=args.buffer, batch_size=512, gamma=0.99, learning_rate=3e-4,
                    learning_starts=20_000, train_freq=1, gradient_steps=updates, ent_coef="auto_0.002" if args.demo and args.exercise == "dip" else "auto_0.05",
                    policy_kwargs={"net_arch": [512, 512]}, seed=0, verbose=0)
    if args.demo and args.exercise == "dip" and not args.resume:
        # poprawki do przykładu: na start sieć prawie nic nie dodaje i mało losuje
        import torch
        with torch.no_grad():
            model.actor.mu.weight *= 0.01
            model.actor.mu.bias *= 0.0
            model.actor.log_std.weight *= 0.01
            model.actor.log_std.bias.fill_(-1.5)
        model.target_entropy = -1.0 * env.action_space.shape[0]
        fill_buffer(model)
        model.learning_starts = 0
    elif args.demo and not args.resume:
        seed_with_plan(model, args.demo)
        model.learning_starts = 0
    progress = Progress(out, args.eval_every, args)
    end = model.num_timesteps + args.steps
    try:
        while model.num_timesteps < end:
            model.learn(end - model.num_timesteps, callback=progress, reset_num_timesteps=False)
            if not progress.advance:
                break
            higher = [t for t in args.target_ladder if t > args.target]
            if higher:
                args.target = min(higher)
                progress.eval_env.target = args.target
                print(f"=== opanowane, podnoszę próg do {args.target:g} m ===", flush=True)
            else:
                args.knee_kg = min(kg for kg in args.ladder if kg > args.knee_kg)
                print(f"=== opanowane, zwiększam ciężar do {args.knee_kg:g} kg ===", flush=True)
            normalizer = model.get_vec_normalize_env()
            normalizer.venv.close()
            following = VecNormalize(vec_env(), norm_reward=False)
            following.obs_rms = normalizer.obs_rms
            model.set_env(following)
            progress.episodes, progress.best = [], -np.inf
            (out / "best_height.txt").unlink(missing_ok=True)
    except KeyboardInterrupt:
        print("przerwane, zapisuję")
    save(model, out, "last")
    model.save_replay_buffer(out / "buffer.pkl")
    os._exit(0)  # po Ctrl+C procesy symulacji mogą już nie odpowiadać na zamknięcie
