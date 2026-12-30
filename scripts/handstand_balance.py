#!/usr/bin/env python3
"""Test, co ogranicza stanie na rękach: ciało ze sztywnymi stawami ("posąg"), a w nadgarstkach albo też blokada,
albo stałe napięcie, albo sterowanie mięśniami przedramienia (mocniej, gdy ciało leci w palce). Bez sieci.

python scripts/handstand_balance.py --hand 1.0     (--hand 2: podparcie dwa razy dłuższe w stronę palców)
"""
import argparse, sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym_sim.handstand import RADIUS, build_model, contact_ids, solve_pose

FLEXORS = ("FCR", "FCU", "PL_", "FDS", "FDP", "FPL")
EXTENSORS = ("ECR", "ECU", "EDC", "EDM", "EIP", "EPL", "EPB", "APL")
SECONDS = 10.0

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--hand", type=float, default=1.0)
args = parser.parse_args()

free = build_model(hand_scale=args.hand)
pose = solve_pose(free).qpos.copy()
dependent = {int(free.eq_obj1id[i]) for i in range(free.neq) if free.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT}
body = {free.joint(j).name: float(pose[free.jnt_qposadr[j]] - free.qpos0[free.jnt_qposadr[j]])
        for j in range(free.njnt) if j not in dependent and not free.joint(j).name.startswith("pelvis")}
WRISTS = ("flexion_r", "flexion_l")


def measure(m):
    d = mujoco.MjData(m)
    d.qpos[:] = pose
    mujoco.mj_forward(m, d)
    points = d.geom_xpos[contact_ids(m)]
    com = d.subtree_com[m.body("pelvis").id]
    return d, points, com


def simulate(m, velocity, control=None):
    """velocity: początkowa prędkość ciała w stronę palców [m/s]. Zwraca (sekundy do upadku, największe wychylenie)."""
    d, points, com = measure(m)
    target, start = com[:2].copy(), com[2]
    pelvis = m.body("pelvis").id
    wrist = d.body("hand_r").xpos[[0, 2]].copy()
    # prędkość jak przy obrocie całego ciała wokół nadgarstków
    height = start - wrist[1]
    omega = velocity / height
    d.qvel[m.joint("pelvis_tx").dofadr[0]] = omega * (d.body("pelvis").xpos[2] - wrist[1])
    d.qvel[m.joint("pelvis_tilt").dofadr[0]] = omega
    for side in ("r", "l"):
        d.qvel[m.joint(f"flexion_{side}").dofadr[0]] = -omega if m.jnt_range[m.joint(f"flexion_{side}").id][0] < 0 else 0
    if control:  # mięśnie już napięte na starcie
        control(d, 0.0, 0.0)
        d.act[:] = d.ctrl
    jcom = np.zeros((3, m.nv))
    worst = 0.0
    for step in range(int(SECONDS / m.opt.timestep)):
        if control and step % 10 == 0:
            mujoco.mj_forward(m, d)
            mujoco.mj_jacSubtreeCom(m, d, jcom, pelvis)
            control(d, com[0] - target[0], float(jcom[0] @ d.qvel))
        mujoco.mj_step(m, d)
        if step % 25 == 0:
            lean = float(com[0] - target[0])
            worst = max(worst, abs(lean))
            if abs(lean) > 0.25 or com[2] < start - 0.1 or not np.isfinite(d.qpos).all():
                return step * m.opt.timestep, worst
    return SECONDS, worst


def biggest_push(m, control=None):
    """Największa prędkość początkowa (w palce i w piętę), po której jeszcze stoi 10 s."""
    best = []
    for sign in (1, -1):
        good = 0.0
        for speed in (0.02, 0.05, 0.08, 0.12, 0.16, 0.22, 0.3):
            if simulate(m, sign * speed, control)[0] < SECONDS:
                break
            good = speed
        best.append(good)
    return best


d, points, com = measure(free)
wrist = d.body("hand_r").xpos
right = points[:4]
print(f"H {args.hand}: podparcie przód-tył {100 * np.ptp(points[:, 0]):.1f} cm; od nadgarstka: pięta {100 * (right[:2, 0].mean() - wrist[0]):+.1f}, "
      f"palce {100 * (right[2:, 0].mean() - wrist[0]):+.1f}, środek ciężkości {100 * (com[0] - wrist[0]):+.1f} cm", flush=True)

# 1. posąg: wszystkie stawy zablokowane, także nadgarstki
statue = build_model(hand_scale=args.hand, lock=body)
t, lean = simulate(statue, 0.0)
print(f"H posąg bez pchnięcia: {t:.1f} s, wychylenie {100 * lean:.1f} cm; wytrzymuje pchnięcie (palce, pięta) {biggest_push(statue)} m/s", flush=True)

# 2 i 3. ciało sztywne, nadgarstki na mięśniach
m = build_model(hand_scale=args.hand, lock={k: v for k, v in body.items() if k not in WRISTS})
d, points, com = measure(m)
names = [m.actuator(i).name for i in range(m.nu)]
flex = np.array([n.startswith(FLEXORS) for n in names])
ext = np.array([n.startswith(EXTENSORS) for n in names])
moment = np.zeros((m.nu, m.nv))
mujoco.mju_sparse2dense(moment, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
dof = m.joint("flexion_r").dofadr[0]
force = np.array([mujoco.mju_muscleGain(d.actuator_length[i], 0, m.actuator_lengthrange[i], m.actuator_acc0[i], m.actuator_gainprm[i, :9])
                  for i in range(m.nu)])
passive = np.array([mujoco.mju_muscleBias(d.actuator_length[i], m.actuator_lengthrange[i], m.actuator_acc0[i], m.actuator_biasprm[i, :9])
                    for i in range(m.nu)])
full_flex = float(((force + passive) * moment[:, dof])[flex].sum())
full_ext = float(((force + passive) * moment[:, dof])[ext].sum())
mass = float(m.body_subtreemass[m.body("pelvis").id])
need = mass * 9.81 / 2 * (com[0] - d.body("hand_r").xpos[0])
print(f"H nadgarstek: zginacze na maks {full_flex:+.0f} Nm, prostowniki {full_ext:+.0f} Nm, potrzeba w bezruchu {need:.0f} Nm na rękę", flush=True)

# napięcie bazowe zginaczy: tyle, żeby utrzymać środek ciężkości w bezruchu
base_flex = float(np.clip(need / abs(full_flex), 0, 1))


def constant(d_, error, speed):
    d_.ctrl[flex], d_.ctrl[ext] = base_flex, 0.02


def make(kp, kd):
    def control(d_, error, speed):
        u = kp * error + kd * speed
        d_.ctrl[flex] = np.clip(base_flex + u, 0, 1)
        d_.ctrl[ext] = np.clip(0.02 - u - base_flex, 0, 1)
    return control


print(f"H stałe napięcie w nadgarstkach: {simulate(m, 0.0, constant)[0]:.1f} s", flush=True)
found = []
for kp in (5, 10, 20, 40, 80):
    for kd in (2, 5, 10, 20, 40):
        t, lean = simulate(m, 0.0, make(kp, kd))
        found.append((t, -lean, kp, kd))
found.sort(reverse=True)
t, lean, kp, kd = found[0]
good = [(p, q) for a, _, p, q in found if a >= SECONDS]
print(f"H sterowanie nadgarstkami: najlepiej {t:.1f} s, wychylenie {-100 * lean:.1f} cm (kp {kp}, kd {kd}); ustawień na 10 s: {len(good)} z {len(found)}", flush=True)
if good:
    pushes = max((biggest_push(m, make(p, q)) for p, q in good[:6]), key=sum)
    print(f"H wytrzymuje pchnięcie (palce, pięta): {pushes} m/s", flush=True)
