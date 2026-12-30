"""Stanie na rękach na MS-Human-700. Model bez zmian: nic nie jest zablokowane, zakresy stawów oryginalne (także
nadgarstek ±34°). Dłonie stoją na podłodze na zwykłym kontakcie (pięta dłoni i opuszki), mogą się oderwać.
Zębaty wyłączony i siła skalibrowana jak w pozostałych ćwiczeniach.
Dwie zmiany tylko dla tego ćwiczenia (decyzje właściciela): szyja odchyla się do 70° (w modelu 29°), żeby oczy patrzyły
na ziemię, a pobudzenie mięśni narasta w 60 ms (w pozostałych ćwiczeniach 100 ms).
"""
import mujoco
import numpy as np
from scipy.optimize import least_squares

from gym_sim.ms700 import ARM, XML, couplings, finish_model, load_spec

RADIUS = 0.008          # kulka kontaktu [m]
FRICTION = 0.9
NECK_EXTENSION = 70.0   # [stopnie]
ACTIVATION = 0.06       # [s]
HEELS = 0.13            # rozstaw pięt przy nogach razem [m]
# punkty podparcia prawej dłoni w pozie zerowej oryginalnego modelu (świat): pięta dłoni i opuszki zgiętych palców
# (dłoń modelu jest sztywna i ma palce lekko zgięte, stąd baza podparcia krótsza niż u płaskiej dłoni)
SUPPORT = {"pieta_kciuk": (0.026, -0.200, 0.815), "pieta_maly": (-0.014, -0.200, 0.815),
           "palce_kciuk": (0.034, -0.155, 0.759), "palce_maly": (-0.004, -0.150, 0.766)}
SPINE = ("L5_S1_FE", "L4_L5_FE", "L3_L4_FE", "L2_L3_FE", "L1_L2_FE", "T12_L1_FE")


def build_model(strength=None):
    spec, _, _, size = load_spec()
    raw = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(raw)
    mujoco.mj_forward(raw, data)
    spec.worldbody.add_geom(name="hs_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], contype=2, conaffinity=2,
                            friction=[FRICTION, 0.005, 0.0001], rgba=[0, 0, 0, 0])  # niewidoczna: scena modelu ma własną
    # cztery punkty w jednej płaszczyźnie: inaczej sztywna dłoń dotykałaby podłogi tylko dwoma lub trzema
    points = np.array(list(SUPPORT.values()))
    middle = points.mean(0)
    normal = np.linalg.svd(points - middle)[2][-1]
    points = points - np.outer((points - middle) @ normal, normal)
    for side, mirror in (("r", 1), ("l", -1)):
        hand = data.body(f"hand_{side}")
        for name, point in zip(SUPPORT, points):
            local = hand.xmat.reshape(3, 3).T @ (point * [1, mirror, 1] - hand.xpos) * size
            spec.body(f"hand_{side}").add_geom(name=f"{name}_{side}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[RADIUS, 0, 0],
                                               pos=local, mass=0, contype=2, conaffinity=2, condim=3,
                                               friction=[FRICTION, 0.005, 0.0001], rgba=[0.2, 0.2, 0.25, 1])
    model = finish_model(spec, strength, lock_legs=False)
    model.opt.timestep = 0.002
    model.jnt_range[model.joint("T1_head_neck_FE").id][1] = np.radians(NECK_EXTENSION)
    model.actuator_dynprm[:, 0] = ACTIVATION
    return model


def contact_ids(model):
    return [model.geom(f"{name}_{side}").id for side in ("r", "l") for name in SUPPORT]


def solve_pose(model):
    """Poza z kinematyki (symetryczna): punkty dłoni na podłodze, środek ciężkości nad nimi, ciało możliwie pionowo."""
    data = mujoco.MjData(model)
    arm = [(model.joint(n + "_r").id, model.joint(n + "_l").id) for n in ARM]
    leg = [(model.joint(n + "_r").id, model.joint(n + "_l").id) for n in ("hip_flexion", "hip_adduction", "ankle_angle")]
    spine = [model.joint(n).id for n in SPINE if n in [model.joint(j).name for j in range(model.njnt)]]
    neck = model.joint("T1_head_neck_FE").id
    pairs = arm + leg
    lo = np.array([model.jnt_range[r][0] for r, _ in pairs] + [model.jnt_range[j][0] for j in spine] + [model.jnt_range[neck][0]])
    hi = np.array([model.jnt_range[r][1] for r, _ in pairs] + [model.jnt_range[j][1] for j in spine] + [model.jnt_range[neck][1]])
    root = [model.jnt_qposadr[model.joint(n).id] for n in ("pelvis_tx", "pelvis_ty", "pelvis_tilt")]
    geoms = contact_ids(model)
    def place(v):
        data.qpos[:] = model.qpos0
        data.qpos[root] = v[:3]
        x = v[3:]
        for value, pair in zip(x, pairs):
            for j in pair:
                data.qpos[model.jnt_qposadr[j]] = value
        for value, j in zip(x[len(pairs):], spine + [neck]):
            data.qpos[model.jnt_qposadr[j]] = value
        couplings(model, data)
        mujoco.mj_forward(model, data)

    def residual(v):
        place(v)
        points = data.geom_xpos[geoms]
        com = data.subtree_com[model.body("pelvis").id]
        right, left = points[:4], points[4:]
        res = list(300 * (points[:, 2] - RADIUS * 0.9))
        res += list(15 * (com[:2] - points[:, :2].mean(0)))
        res += [4 * (right[:, 1].mean() + 0.22), 4 * (left[:, 1].mean() - 0.22)]  # dłonie na szerokość barków
        forward = right[2:].mean(0) - right[:2].mean(0)
        res += [3 * forward[1] / np.linalg.norm(forward), 3 * min(forward[0] / np.linalg.norm(forward), 0)]  # palce w przód
        pelvis, head = data.body("pelvis").xpos, data.body("head_neck").xpos
        feet = (data.body("calcn_r").xpos + data.body("calcn_l").xpos) / 2
        for low, high in ((head, pelvis), (pelvis, feet)):  # tułów i nogi pionowo, głową w dół
            u = (high - low) / np.linalg.norm(high - low)
            res += list(3 * (u - [0, 0, 1]))
        x = v[3:]
        res.append(2.0 * x[ARM.index("elbow_flexion")])            # ręce proste
        res += list(0.05 * x[: len(ARM)]) [:0]
        res += list(0.3 * x[len(ARM) : len(pairs)])                # nogi naturalnie
        res += list(0.5 * x[len(pairs) : -1])                      # kręgosłup blisko neutralnie
        heels = data.body("calcn_r").xpos - data.body("calcn_l").xpos
        res.append(10 * (abs(heels[1]) - HEELS))                   # nogi razem
        res.append(8 * (x[-1] - model.jnt_range[neck][1]))        # głowa odchylona, wzrok w stronę dłoni
        res.append(0.02 * (x[ARM.index("shoulder_rot")]))
        return np.array(res)

    lb, ub = np.r_[-2.0, -0.5, -4.2, lo], np.r_[2.0, 3.0, 4.2, hi]
    rng = np.random.default_rng(0)
    best = None
    for trial in range(16):
        first = np.r_[0.0, 1.4, np.pi * (1 if trial % 2 else -1), rng.uniform(lo, hi) * 0.3]
        first[3 + ARM.index("shoulder_elv")] = rng.uniform(2.6, 3.0)
        sol = least_squares(residual, np.clip(first, lb, ub), bounds=(lb, ub), max_nfev=150)
        if best is None or sol.cost < best.cost:
            best = sol
    place(best.x)
    return data
