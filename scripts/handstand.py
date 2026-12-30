#!/usr/bin/env python3
"""Czy ludzik ustoi na rękach: sterownik (bez sieci) w każdym kroku dobiera napięcia mięśni, lewa i prawa osobno,
żeby trzymać pozę z gym_sim/handstand.py i środek ciężkości nad dłońmi. Bez zmęczenia.

python scripts/handstand.py [--seconds 10] [--push 40] [--video film.mp4]
"""
import argparse, re, sys, time
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import lsq_linear

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym_sim.chinup_env import group_name
from gym_sim.handstand import FRICTION, RADIUS, build_model, contact_ids, solve_pose

SKIP = 10  # kroków fizyki na decyzję: 50 Hz


class Handstand:
    def __init__(self, kp=80.0, weight=1.0, effort=0.3, com=10.0, com_kp=40.0, lead=4.0):
        self.kp, self.effort, self.com, self.com_kp, self.lead = kp, effort, com, com_kp, lead
        self.model = m = build_model()
        self.pose = solve_pose(m).qpos.copy()
        names = [group_name(m.actuator(i).name) + ("_L" if re.search(r"_[lL]$", m.actuator(i).name) else "_R") for i in range(m.nu)]
        self.group = np.unique(names, return_inverse=True)[1]
        self.n = self.group.max() + 1
        self.count = np.bincount(self.group)
        self.geoms = contact_ids(m)
        self.weight = np.full(m.nv, weight)
        for j in range(m.njnt):
            if m.joint(j).name.startswith("pelvis"):
                self.weight[m.jnt_dofadr[j]] = 0.2 * weight  # miednicy nie da się napędzać wprost
        self.data = mujoco.MjData(m)

    def reset(self, noise=0.0, seed=0):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.pose
        d.qvel[:] = np.random.default_rng(seed).normal(0, noise, m.nv) if noise else 0
        mujoco.mj_forward(m, d)
        self.target = d.geom_xpos[self.geoms][:, :2].mean(0)
        self.height = float(d.body("pelvis").xpos[2])
        d.act[:] = self.solve()[0][self.group]  # już stoi: mięśnie napięte od początku
        mujoco.mj_forward(m, d)

    def solve(self):
        """Napięcia grup, które dają przyspieszenia prowadzące do pozy. Zwraca (napięcia, błąd równania ruchu [Nm])."""
        m, d = self.model, self.data
        mujoco.mj_forward(m, d)
        moment = np.zeros((m.nu, m.nv))
        mujoco.mju_sparse2dense(moment, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
        gain = np.array([mujoco.mju_muscleGain(d.actuator_length[i], d.actuator_velocity[i], m.actuator_lengthrange[i],
                                               m.actuator_acc0[i], m.actuator_gainprm[i, :9]) for i in range(m.nu)])
        bias = np.array([mujoco.mju_muscleBias(d.actuator_length[i], m.actuator_lengthrange[i], m.actuator_acc0[i],
                                               m.actuator_biasprm[i, :9]) for i in range(m.nu)])
        torque = np.zeros((m.nv, self.n))
        np.add.at(torque.T, self.group, moment * gain[:, None])
        passive = d.qfrc_passive - d.qfrc_bias + moment.T @ bias
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, M, d.qM)
        J = np.zeros((d.nefc, m.nv))
        if d.efc_J.size == d.nefc * m.nv:
            J = d.efc_J.reshape(-1, m.nv).copy()
        else:
            mujoco.mju_sparse2dense(J, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind)
        rows = d.efc_type[: d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        J, aref = J[: d.nefc][rows], d.efc_aref[: d.nefc][rows]
        # kontakty dłoni: siła w każdym punkcie to nieujemna suma czterech krawędzi stożka tarcia
        edges = np.array([[FRICTION, 0, 1], [-FRICTION, 0, 1], [0, FRICTION, 1], [0, -FRICTION, 1]]).T
        C, Jc, hold = [], [], []
        jac = np.zeros((3, m.nv))
        for g in self.geoms:
            point = d.geom_xpos[g] - [0, 0, RADIUS]
            mujoco.mj_jac(m, d, jac, None, point, m.geom_bodyid[g])
            C.append(jac.T @ edges)
            Jc.append(jac.copy())
            error = np.array([0.0, 0.0, min(d.geom_xpos[g][2] - RADIUS, 0.0)])
            hold.append(-40 * (jac @ d.qvel) - 400 * error)
        C, Jc, hold = np.hstack(C), np.vstack(Jc), np.concatenate(hold)
        # staw na granicy zakresu (np. wyprostowany łokieć) może opierać się o kość: moment od granicy bez mięśni
        for j in np.flatnonzero(m.jnt_limited):
            q, (low, high) = d.qpos[m.jnt_qposadr[j]], m.jnt_range[j]
            side = 1.0 if q - low < 0.01 else -1.0 if high - q < 0.01 else 0.0
            if side:
                column = np.zeros((m.nv, 1))
                column[m.jnt_dofadr[j]] = side
                C = np.hstack([C, column])
        com = d.subtree_com[m.body("pelvis").id]
        jcom = np.zeros((3, m.nv))
        mujoco.mj_jacSubtreeCom(m, d, jcom, m.body("pelvis").id)
        balance = self.com_kp * (self.target - com[:2]) - 2 * np.sqrt(self.com_kp) * (jcom[:2] @ d.qvel)
        want = self.kp * (self.pose - d.qpos) - 2 * np.sqrt(self.kp) * d.qvel
        k, c, n, zero = len(J), C.shape[1], self.n, np.zeros
        A = np.vstack([
            np.hstack([M, -J.T, -torque, -C]) * 3.0,                                     # równanie ruchu
            np.hstack([J, zero((k, k + n + c))]) * 30.0,                                 # sprzężenia stawów
            np.hstack([np.diag(self.weight), zero((m.nv, k + n + c))]),                  # trzymanie pozy
            np.hstack([jcom[:2] * self.com, zero((2, k + n + c))]),                      # środek ciężkości nad dłońmi
            np.hstack([Jc, zero((len(Jc), k + n + c))]) * 5.0,                           # dłonie nie odjeżdżają
            np.hstack([zero((n, m.nv + k)), np.eye(n) * self.effort, zero((n, c))]),     # mały wysiłek
            np.hstack([zero((k, m.nv)), np.eye(k) * 1e-3, zero((k, n + c))]),
            np.hstack([zero((c, m.nv + k + n)), np.eye(c) * 1e-3]),
        ])
        b = np.r_[passive * 3.0, aref * 30.0, self.weight * want, self.com * balance, hold * 5.0, zero(n), zero(k), zero(c)]
        free, rest = A[:, : m.nv + k], A[:, m.nv + k :]
        q = np.linalg.qr(free)[0]
        left, right = rest - q @ (q.T @ rest), b - q @ (q.T @ b)
        r_q, r = np.linalg.qr(left)
        sol = lsq_linear(r, r_q.T @ right, bounds=(zero(n + c), np.r_[np.ones(n), np.full(c, np.inf)]), method="bvls", max_iter=600)
        x = np.r_[np.linalg.lstsq(free, b - rest @ sol.x, rcond=None)[0], sol.x]
        self.debug = (x[: m.nv], x[m.nv + k + n :], C, want)
        residual = float(np.abs(A[: m.nv] @ x - b[: m.nv]).max() / 3.0)
        return sol.x[:n], residual

    def step(self, push=None):
        m, d = self.model, self.data
        wanted, residual = self.solve()
        now = np.bincount(self.group, d.act) / self.count
        d.ctrl[:] = np.clip(now + self.lead * (wanted - now), 0, 1)[self.group]  # mięsień dochodzi z opóźnieniem
        pelvis = m.body("pelvis").id
        for _ in range(SKIP):
            d.xfrc_applied[pelvis, 0] = push or 0.0
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        com = d.subtree_com[pelvis]
        up = d.body("pelvis").xpos - d.body("head_neck").xpos
        feet = (d.body("calcn_r").xpos + d.body("calcn_l").xpos) / 2 - d.body("pelvis").xpos
        tilt = [float(np.degrees(np.arccos(np.clip(v[2] / np.linalg.norm(v), -1, 1)))) for v in (up, feet)]
        fallen = (not np.isfinite(d.qpos).all() or d.body("pelvis").xpos[2] < self.height - 0.2
                  or d.body("head_neck").xpos[2] < 0.25 or max(tilt) > 45)
        return {"fallen": bool(fallen), "com": 100 * (com[:2] - self.target), "tilt": tilt, "residual": residual,
                "head": float(d.body("head_neck").xpos[2]), "activation": float(d.act.mean()), "max": float((d.act > 0.95).mean())}


def run(env, seconds, noise=0.0, push=0.0, seed=0, frame=None, verbose=False):
    env.reset(noise, seed)
    began, info = time.time(), None
    for step in range(int(seconds * 50)):
        force = push if 100 <= step < 110 else 0.0  # pchnięcie w biodra w przód przez 0,2 s po 2 s stania
        info = env.step(force)
        if frame:
            frame(step, info)
        if verbose and (step % 50 == 49 or info["fallen"]):
            print(f"t={(step + 1) / 50:.1f}s środek ciężkości {info['com'][0]:+.1f}/{info['com'][1]:+.1f} cm, tułów {info['tilt'][0]:.0f}° "
                  f"nogi {info['tilt'][1]:.0f}° głowa {info['head']:.2f} m, śr. napięcie {info['activation']:.2f}, na maks "
                  f"{100 * info['max']:.0f}% mięśni, błąd {info['residual']:.0f} Nm ({time.time() - began:.0f} s)", flush=True)
        if info["fallen"]:
            break
    return (step + 1) / 50, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--push", type=float, default=0.0, help="siła pchnięcia [N]")
    for name, value in (("kp", 80.0), ("weight", 1.0), ("effort", 0.3), ("com", 10.0), ("com_kp", 40.0), ("lead", 4.0)):
        parser.add_argument("--" + name, type=float, default=value)
    parser.add_argument("--save", action="store_true", help="zapisz pozę i napięcia bazowe dla gym_sim/handstand_env.py")
    args = vars(parser.parse_args())
    if args.pop("save"):
        env = Handstand(effort=3.0)
        env.reset()
        np.savez(Path(__file__).resolve().parents[1] / "gym_sim" / "handstand_stance.npz", qpos=env.pose, act=env.data.act)
        sys.exit(print("zapisane"))
    seconds, noise, push = args.pop("seconds"), args.pop("noise"), args.pop("push")
    stood, info = run(Handstand(**args), seconds, noise, push, verbose=True)
    print(f"{'UPADEK po' if info['fallen'] else 'USTAŁ'} {stood:.1f} s")
