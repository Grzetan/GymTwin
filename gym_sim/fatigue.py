"""Zmęczenie mięśni: model trzech stanów (Xia, Frey-Law) w uproszczeniu. Zmęczona część mięśnia (mf) nie daje siły.

d(mf)/dt = F * obciążenie - R * mf, obciążenie = pobudzenie * (1 - mf), czyli siła jako ułamek siły świeżego mięśnia.

F i R [1/s]: Frey-Law, Looft, Heitsman 2012, J Biomech, tab. 1 (PMC3397684), dla dorosłych ogólnie, z prób
izometrycznych. Do zastąpienia wartościami z testów właściciela. Uproszczenia: pomijamy część "spoczynkową" i
dynamikę włączania jednostek; przypisanie mięśni do stawów jest nasze (nogi: wartość ogólna).
"""
import re

import numpy as np

from gym_sim.ms700 import _leg_muscles

RATES = {"barki": (0.01820, 0.00168), "lokiec": (0.00912, 0.00094), "nadgarstek": (0.00980, 0.00064),
         "tulow": (0.00755, 0.00075), "ogolne": (0.00970, 0.00091)}
PREFIXES = {"barki": ("DELT", "SUPSP", "INFSP", "SUBSC", "TMIN", "TMAJ", "PECM", "CORB", "LD", "trap", "levator", "SerrAnt"),
            "lokiec": ("BIC", "BRA", "BRD", "TRI", "ANC"),
            "nadgarstek": ("ECR", "ECU", "FCR", "FCU", "PL", "PT", "PQ", "SUP_", "FD", "ED", "EIP", "EPL", "EPB", "FPL", "APL")}


def regions(model):
    """Dla każdego mięśnia nazwa okolicy z RATES."""
    legs = set(_leg_muscles(model).tolist())
    out = []
    for i in range(model.nu):
        name = re.sub(r"_[rlRL]$", "", model.actuator(i).name) + "_"
        region = next((r for r, tokens in PREFIXES.items() if name.startswith(tokens)), None)
        out.append("ogolne" if i in legs else region or "tulow")
    return out


class Fatigue:
    """Osłabia mięśnie modelu w miejscu. reset() przywraca pełną siłę."""

    def __init__(self, model, rates=RATES):
        self.model = model
        self.base = model.actuator_gainprm[:, 2].copy(), model.actuator_biasprm[:, 2].copy()
        self.F, self.R = np.array([rates[r] for r in regions(model)]).T
        self.reset()

    def reset(self, mf=0.0):
        self.mf = np.full(self.model.nu, mf, float)
        self._apply()

    def step(self, activation, dt):
        self.mf += dt * (self.F * activation * (1 - self.mf) - self.R * self.mf)
        self._apply()

    def _apply(self):
        self.model.actuator_gainprm[:, 2] = self.base[0] * (1 - self.mf)
        self.model.actuator_biasprm[:, 2] = self.base[1] * (1 - self.mf)
