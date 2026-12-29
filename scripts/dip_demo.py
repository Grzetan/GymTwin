#!/usr/bin/env python3
"""Przykładowe powtórzenie dipa bez sieci: sterownik, który w każdym kroku dobiera napięcia mięśni (grupy jak w
środowisku), żeby ciało szło po zadanej ścieżce góra -> dół -> góra.

python scripts/dip_demo.py [--down 1.5 --up 1.5]   -> runs/dip_demo.npy (akcje środowiska, jedna na krok)
"""
import argparse, sys, time
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import lsq_linear

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym_sim.dip_env import GRIP_DAMP, GRIP_ROLL, GRIP_STIFF, GRIP_TORQUE, GRIP_YAW, ROLL_DAMP, ROLL_STIFF, DipEnv

ROOT = ("pelvis_tx", "pelvis_ty", "pelvis_tz", "pelvis_tilt", "pelvis_list", "pelvis_rotation")


def reference(env, deep):
    """Ścieżka od podporu (s=0) do dołu (s=1); na górze łokcie całkiem proste."""
    path = np.array(env.waypoints)
    for side in ("_r", "_l"):
        path[0, env.model.joint("elbow_flexion" + side).qposadr[0]] = 0.0
    grid = np.linspace(0, 1, len(path))
    return lambda s: np.array([np.interp(s * deep, grid, path[:, i]) for i in range(path.shape[1])])


class Controller:
    def __init__(self, env, kp=120.0, weight=0.3, effort=1.0, damping=1.0, scale=None, lead=4.0, com=10.0, com_kp=40.0, com_x=0.0):
        self.env, self.kp, self.kd, self.effort, self.lead = env, kp, 2 * np.sqrt(kp) * damping, effort, lead
        self.com, self.com_kp, self.com_x = com, com_kp, com_x
        m = env.model
        self.n = env.action_space.shape[0]
        self.weight = np.full(m.nv, weight)
        for j in range(m.njnt):
            name, dof = m.joint(j).name, m.jnt_dofadr[j]
            kind = ("root" if name in ROOT else "elbow" if name.startswith("elbow") else
                    "shoulder" if name.startswith(("shoulder", "elv")) else
                    "leg" if name.startswith(("hip", "knee", "ankle", "subtalar", "mtp")) else "rest")
            self.weight[dof] = weight * (scale or {}).get(kind, 0.2 if kind == "root" else 1.0)

    def action(self, q_ref, qd_ref):
        env = self.env
        m, d = env.model, env.data
        mujoco.mj_forward(m, d)
        moment = np.zeros((m.nu, m.nv))
        mujoco.mju_sparse2dense(moment, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
        gain = np.array([mujoco.mju_muscleGain(d.actuator_length[i], d.actuator_velocity[i], m.actuator_lengthrange[i],
                                               m.actuator_acc0[i], m.actuator_gainprm[i, :9]) for i in range(m.nu)])
        bias = np.array([mujoco.mju_muscleBias(d.actuator_length[i], m.actuator_lengthrange[i], m.actuator_acc0[i],
                                               m.actuator_biasprm[i, :9]) for i in range(m.nu)])
        torque = np.zeros((m.nv, self.n))
        np.add.at(torque.T, env.group, moment * gain[:, None])
        passive = d.qfrc_passive - d.qfrc_bias + moment.T @ bias
        # dłoń na poręczy: moment od chwytu (z limitem) jest tym, czym sterownik może dociskać; dłoń ma się nie obracać
        # moment na granicy limitu jest już znany (tak go liczy symulacja), więc nie jest niewiadomą i dłoń może się obracać
        G, held, limit, jacr = [], [], [], np.zeros((3, m.nv))
        velocity = np.zeros(6)
        for hand in env.grip_rest:
            body = m.body(hand).id
            mujoco.mj_jacBody(m, d, None, jacr, body)
            error = d.xmat[body].reshape(3, 3) @ env.grip_target(hand).T
            angle = 0.5 * np.array([error[2, 1] - error[1, 2], error[0, 2] - error[2, 0], error[1, 0] - error[0, 1]])
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
            for axis, top, stiff, damp in ((0, GRIP_ROLL, ROLL_STIFF, ROLL_DAMP), (1, GRIP_TORQUE, GRIP_STIFF, GRIP_DAMP),
                                           (2, GRIP_YAW, GRIP_STIFF, GRIP_DAMP)):
                now_torque = -stiff * angle[axis] - damp * velocity[axis]
                free = abs(now_torque) < top
                if not free:
                    passive = passive + jacr[axis] * np.sign(now_torque) * top
                G.append(jacr[axis] * free)
                held.append(free * (-200 * angle[axis] - 28 * velocity[axis]))
                limit.append(top)
        G, held, limit = np.array(G), np.array(held), np.array(limit)
        pelvis = m.body("pelvis").id
        jcom = np.zeros((3, m.nv))
        mujoco.mj_jacSubtreeCom(m, d, jcom, pelvis)
        balance = self.com_kp * (self.com_x - d.subtree_com[pelvis][0]) - 2 * np.sqrt(self.com_kp) * (jcom[0] @ d.qvel)
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, M, d.qM)
        J = d.efc_J.reshape(-1, m.nv) if d.efc_J.size == d.nefc * m.nv else None
        if J is None:
            J = np.zeros((d.nefc, m.nv))
            mujoco.mju_sparse2dense(J, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind)
        rows = d.efc_type[: d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        J, aref = J[: d.nefc][rows], d.efc_aref[: d.nefc][rows]  # takie przyspieszenie więzów wymusza symulacja
        k = len(J)
        target = self.kp * (q_ref - d.qpos) + self.kd * (qd_ref - d.qvel)
        # niewiadome: przyspieszenia, siły w zaczepach i sprzężeniach, napięcia grup
        zero = np.zeros
        A = np.vstack([
            np.hstack([M, -J.T, -torque, -G.T]) * 3.0,                              # równanie ruchu
            np.hstack([J, zero((k, k + self.n + 6))]) * 30.0,                       # zaczepy się nie ruszają
            np.hstack([np.diag(self.weight), zero((m.nv, k + self.n + 6))]),        # śledzenie ścieżki
            np.hstack([zero((self.n, m.nv + k)), np.eye(self.n) * self.effort, zero((self.n, 6))]),  # mały wysiłek
            np.hstack([zero((k, m.nv)), np.eye(k) * 1e-3, zero((k, self.n + 6))]),
            np.hstack([G * 10.0, zero((6, k + self.n + 6))]),                        # dłonie się nie obracają
            np.hstack([zero((6, m.nv + k + self.n)), np.eye(6) * 0.02]),
            np.r_[jcom[0] * self.com, zero(k + self.n + 6)][None],                     # równowaga: środek ciężkości nad chwytem
        ])
        b = np.r_[passive * 3.0, aref * 30.0, self.weight * target, zero(self.n), zero(k), 10.0 * held, zero(6), self.com * balance]
        # przyspieszenia i siły nie mają ograniczeń: eliminujemy je i zostaje zadanie tylko o napięciach (0..1)
        free, rest = A[:, : m.nv + k], A[:, m.nv + k :]
        q = np.linalg.qr(free)[0]
        rest, b = rest - q @ (q.T @ rest), b - q @ (q.T @ b)
        r_q, r = np.linalg.qr(rest)
        sol = lsq_linear(r, r_q.T @ b, bounds=(np.r_[zero(self.n), -limit], np.r_[np.ones(self.n), limit]), method="bvls",
                         max_iter=300)
        wanted = sol.x[: self.n]
        now = np.bincount(env.group, d.act) / np.bincount(env.group)
        ctrl = np.clip(now + self.lead * (wanted - now), 0, 1)  # mięsień dochodzi z opóźnieniem 100 ms
        return 2 * ctrl - 1


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def run(env, down=1.5, up=1.5, pause=0.2, deep=1.0, verbose=False, tilt=0.0, hip=0.0, shoulder=0.0, steps=400, push=1.0, ramp=0.1, **gains):
    """Sterownik prowadzi cały ruch. Po przekroczeniu 90° mięśnie pchające dostają co najmniej poziom push
    (narastanie przez ramp sekund), dopóki łokcie nie są prawie proste; potem znowu sam sterownik trzyma równowagę."""
    base, control = reference(env, deep), Controller(env, **gains)
    adr = lambda n: env.model.joint(n).qposadr[0]

    def path(s):  # poprawki ścieżki rosnące z głębokością: pochylenie miednicy, biodra, ramię
        q = base(s)
        w = min(s * 3, 1.0)
        q[adr("pelvis_tilt")] += w * tilt
        for side in ("_r", "_l"):
            q[adr("hip_flexion" + side)] += w * hip
            q[adr("shoulder_elv" + side)] += w * shoulder
        return q
    env.reset(seed=0)
    env._start = None
    env._reset_data(noise=0.0)
    dt = env.model.opt.timestep * env.frame_skip

    def s(t):
        return float(smooth(t / down) if t < down + pause else 1 - smooth((t - down - pause) / up))

    actions, worst = [], dict(elbow=0.0, legs=0.0, trunk=0.0)
    info, began = {}, time.time()
    pushing, turned, locked = np.unique(env.group[env.tense]), None, False
    for step in range(steps):
        t = (step + 1) * dt
        q, qd = path(s(t)), (path(s(t + dt)) - path(s(t - dt))) / (2 * dt)
        if turned is None and env.phase:
            turned = t
        a = control.action(q, qd)
        if turned is not None:
            locked = locked or max(env.elbows()) < 20
            if not locked:
                mix = min((t - turned) / ramp, 1.0) if ramp > 0 else 1.0
                a[pushing] = np.maximum(a[pushing], 2 * push * mix - 1)
        _, _, done, _, info = env.step(a)
        actions.append(a)
        worst = dict(elbow=max(worst["elbow"], min(info["elbows"])), legs=max(worst["legs"], info["legs"]),
                     trunk=max(worst["trunk"], info["trunk"]))
        if verbose and (step % 15 == 14 or done):
            print(f"t={t:.2f} cel s={s(t):.2f} łokcie {info['elbows'][0]:.0f} nogi {info['legs']:.0f} tułów {info['trunk']:.0f} "
                  f"faza {info['phase']} held {info['held']} v {info['speed']:.2f} ({time.time() - began:.0f} s)", flush=True)
        if done:
            break
    return np.array(actions, np.float32), info, worst


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name, value in (("down", 1.5), ("up", 1.5), ("pause", 0.2), ("deep", 1.0), ("kp", 120.0), ("weight", 0.3), ("effort", 3.0)):
        parser.add_argument("--" + name, type=float, default=value)
    parser.add_argument("--out", default="runs/dip_demo.npy")
    args = vars(parser.parse_args())
    out = Path(args.pop("out"))
    env = DipEnv()
    print(f"nv {env.model.nv}, mięśnie {env.model.nu}, grupy {env.action_space.shape[0]}", flush=True)
    actions, info, worst = run(env, verbose=True, **args)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, actions)
    print(f"ZALICZONE {info['is_success']}, kroki {len(actions)}, maks zgięcie {worst['elbow']:.0f}°, nogi {worst['legs']:.0f}°, "
          f"tułów {worst['trunk']:.0f}°, swung {info['swung']}, przewrócony {info['fallen']}")
