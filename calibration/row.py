#!/usr/bin/env python3
"""Kalibracja mięśni ciągnących ramię na wiosłowaniu hantlem jedną ręką.

Tułów prawie poziomo i zamrożony, ruch ma jeden stopień swobody: kąt barku. Łokieć zgina się tak, żeby
przedramię wisiało pionowo. W każdej chwili pobudzenia są dobierane tak, żeby ciągnąć jak najmocniej i nie
ruszyć przedramienia z pionu (programowanie liniowe). Zginacze łokcia mają już swój mnożnik z curla.

python calibration/row.py [--kg 50 --reps 8]
"""
import argparse, sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import linprog, minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym_sim.body import HEIGHT, MODEL_HEIGHT, scale_lengths, scale_mass
from gym_sim.chinup_env import MUSCLE_GROUPS, XML, _apply_couplings, _mirror_left_joints

FLEXORS, FLEXOR_FACTOR = MUSCLE_GROUPS["zginacze_lokcia"]
PULLERS = MUSCLE_GROUPS["ciagnace_ramie"][0]
TORSO = 10.0   # tułów tyle stopni powyżej poziomu
END = 10.0     # koniec ruchu: tyle stopni ramienia przed linią tułowia (0 = łokieć równo z plecami)
DT = 0.004


class Row:
    def __init__(self, kg, k, torso=TORSO):
        spec = mujoco.MjSpec.from_file(str(XML))
        scale_lengths(spec, HEIGHT / MODEL_HEIGHT)
        for equality in spec.equalities:
            if equality.type != mujoco.mjtEq.mjEQ_JOINT:
                equality.active = False
        load = spec.body("lunate").add_body(name="load")  # hantel w dłoni
        load.add_geom(name="load", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0], pos=[0, -0.05, 0],
                      mass=kg, contype=0, conaffinity=0, rgba=[0, 0, 0, 0])
        model = spec.compile()
        _mirror_left_joints(model)
        scale_mass(model)
        for muscles, factor in ((FLEXORS, FLEXOR_FACTOR), (PULLERS, k)):
            for name in muscles:
                i = model.actuator(name).id
                model.actuator_gainprm[i, 2] *= factor
                model.actuator_biasprm[i, 2] *= factor
        self.model, self.data = model, mujoco.MjData(model)
        self.muscles = [model.actuator(n).id for n in FLEXORS + PULLERS]
        tilt = np.zeros(4)
        mujoco.mju_axisAngle2Quat(tilt, np.array([0.0, 1.0, 0.0]), np.radians(90 - torso))
        self.root = np.zeros(4)
        mujoco.mju_mulQuat(self.root, tilt, model.qpos0[3:7].copy())
        self.elbow = model.joint("elbow_flexion")
        self.mass = np.zeros((model.nv, model.nv))
        self.table = {}
        self.start = 90 - torso  # ramię wisi pionowo

    def pose(self, shoulder):
        """Kąt barku [stopnie, 0 = ramię wzdłuż tułowia] -> pełne ustawienie z pionowym przedramieniem."""
        key = round(shoulder, 1)
        if key not in self.table:
            m, d = self.model, self.data

            def place(elbow):
                d.qpos[:] = m.qpos0
                d.qpos[3:7] = self.root
                d.qpos[m.joint("elv_angle").qposadr[0]] = np.radians(90)  # ruch w płaszczyźnie przód-tył
                d.qpos[m.joint("shoulder_elv").qposadr[0]] = np.radians(key)
                d.qpos[self.elbow.qposadr[0]] = elbow
                _apply_couplings(m, d)
                mujoco.mj_kinematics(m, d)
                forearm = d.body("lunate").xpos - d.body("ulna").xpos
                return forearm[2] / np.linalg.norm(forearm)  # -1 = pionowo w dół

            elbow = minimize_scalar(place, bounds=(0, np.radians(130)), method="bounded").x
            place(elbow)
            self.table[key] = d.qpos.copy()
        return self.table[key]

    def force(self, shoulder, speed, limit):
        """Uogólniona siła w kierunku ciągnięcia i bezwładność; speed w rad/s, limit = maks. pobudzenie."""
        m, d = self.model, self.data
        q = self.pose(shoulder)
        step = 1.0  # pochodna ustawienia po kącie barku (dodatnia = ciągnięcie, kąt maleje)
        jacobian = np.zeros(m.nv)
        low, high = max(shoulder - step, 0), shoulder + step
        mujoco.mj_differentiatePos(m, jacobian, np.radians(high - low), self.pose(high), self.pose(low))
        d.qpos[:] = q
        d.qvel[:] = jacobian * speed

        def at(activation):
            d.act[:] = 0
            d.act[self.muscles] = activation
            d.ctrl[:] = d.act
            mujoco.mj_forward(m, d)
            return d.qfrc_actuator + d.qfrc_passive - d.qfrc_bias

        base = at(0).copy()
        effect = np.array([at(np.eye(len(self.muscles))[i]) - base for i in range(len(self.muscles))])
        pull, elbow = effect @ jacobian, effect[:, self.elbow.dofadr[0]]
        need = -base[self.elbow.dofadr[0]]  # tyle musi dać łokieć, żeby przedramię zostało pionowe
        need = float(np.clip(need, limit * np.minimum(elbow, 0).sum(), limit * np.maximum(elbow, 0).sum()))
        best = linprog(-pull, A_eq=elbow[None], b_eq=[need], bounds=[(0, limit)] * len(pull), method="highs")
        activation = best.x if best.success else np.zeros(len(pull))
        mujoco.mj_fullM(m, self.mass, d.qM)
        return float(base @ jacobian + pull @ activation), float(jacobian @ self.mass @ jacobian)

    def lift(self, end=END, limit_time=4.0):
        """Czas przyciągnięcia od zwisu ramienia do końca ruchu albo None."""
        shoulder, speed = self.start, 0.0
        for step in range(int(limit_time / DT)):
            force, inertia = self.force(shoulder, speed, max(min(step * DT / 0.2, 1.0), 0.01))
            speed += DT * force / inertia
            shoulder -= np.degrees(DT * speed)
            if shoulder >= self.start:  # nie rusza w dół poniżej zwisu
                shoulder, speed = self.start, max(speed, 0.0)
                if step * DT > 1.0:
                    return None
            if shoulder <= end:
                return (step + 1) * DT
        return None


def calibrate(one_rep_max, end=END, torso=TORSO):
    low, high = 0.3, 6.0
    for _ in range(9):
        middle = (low + high) / 2
        low, high = (low, middle) if Row(one_rep_max, middle, torso).lift(end) else (middle, high)
    return high


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kg", type=float, default=50.0, help="hantel")
    parser.add_argument("--reps", type=int, default=8)
    args = parser.parse_args()
    one_rep_max = args.kg * (1 + args.reps / 30) if args.reps > 1 else args.kg
    k = calibrate(one_rep_max)
    print(f"szacowany maks: {one_rep_max:.1f} kg, mnożnik mięśni ciągnących ramię: {k:.2f}")
    for kg in (args.kg, one_rep_max, one_rep_max * 1.1):
        seconds = Row(kg, k).lift()
        print(f"  {kg:5.1f} kg: " + (f"wchodzi w {seconds:.2f} s" if seconds else "nie wchodzi"))
    for label, options in (("koniec przy 0 st.", dict(end=0)), ("koniec przy 20 st.", dict(end=20)),
                           ("tułów 30 st.", dict(torso=30))):
        print(f"  wrażliwość, {label}: {calibrate(one_rep_max, **options):.2f}")
