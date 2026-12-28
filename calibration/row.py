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
from gym_sim.body import scale_mass
from gym_sim.ms700 import MUSCLE_GROUPS, couplings, load_spec, muscle_ids, scale_strength

FLEXORS, FLEXOR_FACTOR = MUSCLE_GROUPS["zginacze_lokcia"]
PULLERS = MUSCLE_GROUPS["ciagnace_ramie"][0]
TORSO = 10.0   # tułów tyle stopni powyżej poziomu
END = 10.0     # koniec ruchu: tyle stopni ramienia przed linią tułowia (0 = łokieć równo z plecami)
DT = 0.004


class Row:
    def __init__(self, kg, k, torso=TORSO):
        spec, _, hands, _ = load_spec()
        load = spec.body("hand_r").add_body(name="load", pos=hands["hand_r"]["srodek"])  # hantel w dłoni
        load.add_geom(name="load", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0],
                      mass=kg, contype=0, conaffinity=0, rgba=[0, 0, 0, 0])
        model = spec.compile()
        scale_mass(model)
        flexors = muscle_ids(model, FLEXORS, sides=("_r",))
        pullers = muscle_ids(model, PULLERS, sides=("_r",))
        scale_strength(model, flexors, FLEXOR_FACTOR)
        scale_strength(model, pullers, k)
        self.model, self.data = model, mujoco.MjData(model)
        self.muscles = list(flexors) + list(pullers)
        # tułów w przód do TORSO stopni nad poziom (dodatni kierunek tak, żeby głowa poszła w +x)
        self.tilt = self._tilt_sign(90 - torso) * np.radians(90 - torso)
        self.elbow = model.joint("elbow_flexion_r")
        self.mass = np.zeros((model.nv, model.nv))
        self.table = {}
        self.start = 90 - torso  # ramię wisi pionowo

    def _tilt_sign(self, degrees):
        m, d = self.model, self.data
        d.qpos[:] = m.qpos0
        d.qpos[m.joint("pelvis_tilt").qposadr[0]] = np.radians(degrees)
        mujoco.mj_kinematics(m, d)
        return 1.0 if d.body("head_neck").xpos[0] > d.body("pelvis").xpos[0] else -1.0

    def pose(self, shoulder):
        """Kąt barku [stopnie, 0 = ramię wzdłuż tułowia] -> pełne ustawienie z pionowym przedramieniem."""
        key = round(shoulder, 1)
        if key not in self.table:
            m, d = self.model, self.data

            def place(elbow):
                d.qpos[:] = m.qpos0
                d.qpos[m.joint("pelvis_tilt").qposadr[0]] = self.tilt
                d.qpos[m.joint("elv_angle_r").qposadr[0]] = np.radians(90)  # ruch w płaszczyźnie przód-tył
                d.qpos[m.joint("shoulder_elv_r").qposadr[0]] = np.radians(key)
                d.qpos[self.elbow.qposadr[0]] = elbow
                couplings(m, d)
                mujoco.mj_kinematics(m, d)
                forearm = d.body("hand_r").xpos - d.body("ulna_r").xpos
                return forearm[2] / np.linalg.norm(forearm)  # -1 = pionowo w dół

            elbow = minimize_scalar(place, bounds=(0, self.elbow.range[1]), method="bounded").x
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
