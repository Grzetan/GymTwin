#!/usr/bin/env python3
"""Czy skalibrowany ludzik utrzyma się z brodą nad drążkiem? Symulacja z regulatorem, bez sieci.

W każdym kroku (50 Hz) dobiera pobudzenia 0..1 (te same 150 sterowań co model RL) tak, żeby przyspieszenia stawów
wracały do pozy startowej, przy jak najmniejszym wysiłku. Poza pochodzi z udanego ruchu starego modelu.
Użycie: MUJOCO_GL=disable .venv/bin/python scripts/hold_sim.py 2.34 [sekundy] [mnożnik siły do kontroli regulatora | --sztywne]
"""
import sys
from pathlib import Path

import mujoco, numpy as np
from scipy.optimize import lsq_linear

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from gym_sim.chinup_env import BAR, BAR_TOP, ChinUpEnv

height, seconds = float(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
old = ChinUpEnv(calibrated=False)
env = ChinUpEnv()
if len(sys.argv) > 3 and sys.argv[3] != "--sztywne":  # kontrola regulatora: mnożnik wszystkich mięśni
    env.model.actuator_gainprm[:, 2] *= float(sys.argv[3])
    env.model.actuator_biasprm[:, 2] *= float(sys.argv[3])
m, d = env.model, env.data

# poza: chwila udanego ruchu starego modelu najbliższa zadanej wysokości brody
P = str(ROOT / "models/chinup_nadchwyt") + "/"
norm = VecNormalize.load(P + "best_1kg_norm.pkl", DummyVecEnv([lambda: old]))  # pickle: własny trening
policy = SAC.load(P + "best_1kg.zip", device="cpu")
old.reset(seed=0)
old._reset_data(0.0)
obs, poses = old._obs(), []
for _ in range(250):
    obs, _, done, _, _ = old.step(policy.predict(norm.normalize_obs(obs), deterministic=True)[0])
    poses.append((float(old.chin()[2]), old.data.qpos.copy()))
    if done:
        break
q = min(poses, key=lambda p: abs(p[0] - height))[1].copy()
for j in range(old.model.njnt):
    if old.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
        q[old.model.jnt_qposadr[j]] *= 1.0835


def equality_jacobian():
    J = np.zeros((d.nefc, m.nv))
    if mujoco.mj_isSparse(m):
        mujoco.mju_sparse2dense(J, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind)
    else:
        J[:] = d.efc_J[:d.nefc * m.nv].reshape(d.nefc, m.nv)
    return J


# dłonie na drążku, środek ciężkości pod drążkiem, broda dokładnie na zadanej wysokości
d.qpos[:] = q
root = m.body("Full Body").id
chin = m.site(next(n for n in (m.site(i).name for i in range(m.nsite)) if "chin" in n.lower())).id
for _ in range(100):
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    J, eq = equality_jacobian(), d.efc_type[:d.nefc] == 0
    Jc, Jh = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSubtreeCom(m, d, Jc, root)
    mujoco.mj_jacSite(m, d, Jh, None, chin)
    A = np.vstack([J[eq], Jc[:1], Jh[2:]])
    r = np.r_[d.efc_pos[:d.nefc][eq], d.subtree_com[root][0] - BAR[0], d.site_xpos[chin][2] - height]
    if np.abs(r).max() < 1e-5:
        break
    w = np.ones(m.nv)
    w[:6] = 30
    dq = -(w[:, None] * A.T) @ np.linalg.lstsq((A * w) @ A.T + 1e-9 * np.eye(len(A)), r, rcond=None)[0]
    mujoco.mj_integratePos(m, d.qpos, dq, 1.0)
target = d.qpos.copy()
if "--sztywne" in sys.argv:  # tułów i nogi zablokowane sprężynami: liczy się tylko siła rąk i barków
    arm = ("elv", "shoulder", "elbow", "pro_sup", "flexion", "deviation", "clavic", "scap")
    for j in range(m.njnt):
        name = m.joint(j).name or ""
        hand = m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or any(part in name for part in arm) or name[:2] in ("cm", "mc", "mp", "ip", "md", "pm")
        if not hand:
            m.jnt_stiffness[j] = 1500
            m.qpos_spring[m.jnt_qposadr[j]] = target[m.jnt_qposadr[j]]
            m.dof_damping[m.jnt_dofadr[j]] = 60
G = np.zeros((m.nu, env.action_space.shape[0]))
G[np.arange(m.nu), env.group] = 1
M = np.zeros((m.nv, m.nv))


def activations():
    """Pobudzenia sterowań dające przyspieszenia z powrotem do pozy (najmniejsze kwadraty w granicach 0..1)."""
    act = d.act.copy()
    d.act[:] = 1
    mujoco.mj_forward(m, d)
    f1 = d.actuator_force.copy()
    d.act[:] = 0
    mujoco.mj_forward(m, d)
    f0 = d.actuator_force.copy()
    moment = np.zeros((m.nu, m.nv))
    mujoco.mju_sparse2dense(moment, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
    F = moment.T @ (np.diag(f1 - f0) @ G)
    J, typ = equality_jacobian(), d.efc_type[:d.nefc]
    _, sv, Vt = np.linalg.svd(J[typ == 0])
    N = Vt[(sv > 1e-6 * sv[0]).sum():].T  # ruchy dozwolone przez drążek i sprzężenia stawów
    mujoco.mj_fullM(m, M, d.qM)
    error = np.zeros(m.nv)
    mujoco.mj_differentiatePos(m, error, 1.0, d.qpos, target)
    wanted = N @ (N.T @ (100 * error - 20 * d.qvel))
    need = M @ wanted + d.qfrc_bias - d.qfrc_passive - moment.T @ f0
    limits = J[typ == 3].T
    A = N.T @ np.hstack([F, limits])
    y = N.T @ need
    scale = 1 / np.sqrt(np.einsum("ij,ij->i", N.T, (N.T @ M)) + 0.05)  # palec i biodro w porównywalnych jednostkach
    n = G.shape[1]
    A = np.vstack([A * scale[:, None], np.hstack([0.02 * np.eye(n), np.zeros((n, limits.shape[1]))])])
    y = np.r_[y * scale, np.zeros(n)]
    upper = np.r_[np.ones(n), np.full(limits.shape[1], np.inf)]
    a = lsq_linear(A, y, bounds=(0, upper), method="bvls", max_iter=400).x[:n]
    d.act[:] = act
    return a


d.qvel[:] = 0
d.act[:] = 0
a = activations()
(ROOT / "runs").mkdir(exist_ok=True)
np.savez(ROOT / "runs" / f"hold_pose_{height:.2f}.npz", q=target, a=a)  # start dla hold_train.py
print(f"poza: tułów {env.tilt()[0]:.0f}°, nogi {env.tilt()[1]:.0f}°, łokcie {env.elbow_back() * 100:.0f} cm")
d.act[:] = G @ a
env.elbow_worst = env.tilt_worst = 0.0
heights = []
for step in range(int(seconds * 50)):
    a = activations()
    d.ctrl[:] = G @ a
    mujoco.mj_step(m, d, env.frame_skip)
    heights.append(float(d.site_xpos[chin][2]))
    if step % 25 == 24:
        trunk, legs = env.tilt()
        print(f"{(step + 1) / 50:4.1f} s: broda {heights[-1]:.3f} ({(heights[-1] - BAR_TOP) * 100:+.1f} cm nad górą drążka), "
              f"tułów {trunk:.0f}°, nogi {legs:.0f}°, mięśnie na >95%: {int((G @ a > .95).sum())}, śr. {a.mean():.2f}", flush=True)
    if not np.isfinite(d.qpos).all() or np.abs(d.qvel).max() > 200:
        print("fizyka się rozsypała")
        break
above = np.array(heights) > BAR_TOP
print(f"start {height}: nad drążkiem {above.sum() / 50:.2f} s z {len(heights) / 50:.1f} s, najniżej {min(heights):.3f}, koniec {heights[-1]:.3f}")
np.save(ROOT / "runs" / f"hold_{height:.2f}.npy", d.qpos)
