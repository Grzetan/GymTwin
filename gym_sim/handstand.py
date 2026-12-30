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
HAND_TILT = 85.0        # [stopnie] podparcie obrócone względem nadgarstka: staw w zakresie ±34° z modelu daje dłoń
# płasko jak przy ok. 110° wyprostu od zera modelu (nadgarstek w pozie -28°) (poza zakresem ścięgna modelu tracą ramię siły, więc zakresu nie poszerzamy)
# Punkty podparcia tyle pod punktami ze szkieletu: tam kończą się kości dłoni (inaczej wystawały pod ziemię).
HEEL_DROP, FINGER_DROP = 0.037, 0.017   # [m]
COM_FROM_HEEL = 0.03    # [m] środek ciężkości w pozie tyle przed piętą dłoni (mniejszy moment w nadgarstku niż na środku)
ACTIVATION = 0.06       # [s]
HAND_SCALE = 1.0        # dłoń w rozmiarze modelu (decyzja właściciela: mała wystarcza); > 1 wydłuża podparcie
HEELS = 0.13            # rozstaw pięt przy nogach razem [m]
# punkty podparcia prawej dłoni w pozie zerowej oryginalnego modelu (świat): pięta dłoni i opuszki zgiętych palców
# (dłoń modelu jest sztywna i ma palce lekko zgięte, stąd baza podparcia krótsza niż u płaskiej dłoni)
SUPPORT = {"pieta_kciuk": (0.026, -0.200, 0.815), "pieta_maly": (-0.014, -0.200, 0.815),
           "palce_kciuk": (0.034, -0.155, 0.759), "palce_maly": (-0.004, -0.150, 0.766)}
SPINE = ("L5_S1_FE", "L4_L5_FE", "L3_L4_FE", "L2_L3_FE", "L1_L2_FE", "T12_L1_FE")


def build_model(strength=None, hand_scale=HAND_SCALE, lock=None):
    """hand_scale: wydłuża podparcie w stronę palców (1 = sztywna, zgięta dłoń modelu). lock: {staw: kąt} trzymany więzami (testy)."""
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
    heel = points[:2].mean(0)
    finger = points[2:].mean(0) - heel
    finger /= np.linalg.norm(finger)
    points[2:] += np.outer((points[2:] - heel) @ finger * (hand_scale - 1), finger)
    for side, mirror in (("r", 1), ("l", -1)):
        hand = data.body(f"hand_{side}")
        joint = raw.joint(f"flexion_{side}").id
        anchor, axis = data.xanchor[joint].copy(), data.xaxis[joint].copy()
        quat, turn = np.zeros(4), np.zeros(9)
        mujoco.mju_axisAngle2Quat(quat, axis, -np.radians(HAND_TILT))
        mujoco.mju_quat2Mat(turn, quat)
        turn = turn.reshape(3, 3)
        inside = hand.xmat.reshape(3, 3)
        for geom in spec.body(f"hand_{side}").geoms:  # kości dłoni obrócone tak samo (tylko wygląd)
            local_turn = inside.T @ turn @ inside
            pivot = inside.T @ (anchor - hand.xpos) * size
            geom.pos = pivot + local_turn @ (np.array(geom.pos) - pivot)
            old, new = np.zeros(4), np.zeros(4)
            mujoco.mju_mat2Quat(old, local_turn.flatten())
            mujoco.mju_mulQuat(new, old, np.array(geom.quat))
            geom.quat = new
        placed = anchor + (points * [1, mirror, 1] - anchor) @ turn.T
        up = mirror * np.cross(placed[2:].mean(0) - placed[:2].mean(0), placed[[0, 2]].mean(0) - placed[[1, 3]].mean(0))
        up /= np.linalg.norm(up)
        placed -= np.outer(np.repeat([HEEL_DROP, FINGER_DROP], 2) / size, up)
        for name, point in zip(SUPPORT, placed):
            local = inside.T @ (point - hand.xpos) * size
            spec.body(f"hand_{side}").add_geom(name=f"{name}_{side}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[RADIUS, 0, 0],
                                               pos=local, mass=0, contype=2, conaffinity=2, condim=3,
                                               friction=[FRICTION, 0.005, 0.0001], rgba=[0.2, 0.2, 0.25, 1])
    for name, angle in (lock or {}).items():
        spec.add_equality(name=f"hs_lock_{name}", type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT,
                          name1=name, data=np.r_[angle, np.zeros(10)], solref=[0.004, 1], solimp=[0.99, 0.999, 0.001, 0.5, 2])
    if hand_scale > 1:  # sam wygląd: dorysowane przedłużenie dłoni do punktów pod palcami
        for side in ("r", "l"):
            body = spec.body(f"hand_{side}")
            geoms = {g.name: g for g in body.geoms}
            for a, b in (("pieta_kciuk", "palce_kciuk"), ("pieta_maly", "palce_maly")):
                start, end = np.array(geoms[f"{a}_{side}"].pos), np.array(geoms[f"{b}_{side}"].pos)
                body.add_geom(name=f"look_{a}_{side}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[RADIUS, 0, 0],
                              fromto=np.r_[start, end], mass=0, contype=0, conaffinity=0, rgba=[0.87, 0.84, 0.76, 1])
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
        heel = points[[0, 1, 4, 5], :2].mean(0)
        res += list(150 * (com[:2] - heel - [COM_FROM_HEEL, 0]))
        res += [4 * (right[:, 1].mean() + 0.22), 4 * (left[:, 1].mean() - 0.22)]  # dłonie na szerokość barków
        # palce w przód i spód dłoni do ziemi (dla prawej: palce x kciuk w górę, dla lewej w dół)
        for hand, side in ((right, 1), (left, -1)):
            fingers = hand[2:].mean(0) - hand[:2].mean(0)
            thumb = hand[[0, 2]].mean(0) - hand[[1, 3]].mean(0)
            normal = np.cross(fingers, thumb)
            res += list(3 * (fingers / np.linalg.norm(fingers) - [1, 0, 0]))
            res += list(3 * (side * normal / np.linalg.norm(normal) - [0, 0, 1]))
        pelvis, head = data.body("pelvis").xpos, data.body("head_neck").xpos
        feet = (data.body("calcn_r").xpos + data.body("calcn_l").xpos) / 2
        for low, high in ((head, pelvis), (pelvis, feet)):  # tułów i nogi pionowo, głową w dół
            u = (high - low) / np.linalg.norm(high - low)
            res += list(8 * (u - [0, 0, 1]))
        x = v[3:]
        res.append(12.0 * x[ARM.index("elbow_flexion")])           # ręce proste
        arm_line = data.body("ulna_r").xpos - data.body("humerus_r").xpos
        fore_line = data.body("proximal_row_r").xpos - data.body("ulna_r").xpos
        res += list(2 * (arm_line / np.linalg.norm(arm_line))[:1]) + list(2 * (fore_line / np.linalg.norm(fore_line))[:1])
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
    for trial in range(48):
        first = np.r_[0.0, 1.4, np.pi * (1 if trial % 2 else -1), rng.uniform(lo, hi) * 0.3]
        first[3 + ARM.index("shoulder_elv")] = rng.uniform(2.6, 3.0)
        for name in ("shoulder_rot", "pro_sup", "flexion"):  # różne ułożenia dłoni na start
            first[3 + ARM.index(name)] = rng.uniform(lo[ARM.index(name)], hi[ARM.index(name)])
        sol = least_squares(residual, np.clip(first, lb, ub), bounds=(lb, ub), max_nfev=150)
        if best is None or sol.cost < best.cost:
            best = sol
    place(best.x)
    return data
