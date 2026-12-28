"""Chin-up: start w pełnym zwisie, zaliczone gdy broda znajdzie się nad drążkiem.

Model ciała pochodzi z MSK-Bench (416 mięśni), ale zadanie (start, zaczepy dłoni, nagroda) jest nasze,
bo oryginalne MSKBenchChinUp-v0 startuje nad drążkiem i używa nieistniejących nazw stawów.
"""
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import msk_bench
import numpy as np
from scipy.optimize import least_squares

from gym_sim.body import HEIGHT, MODEL_HEIGHT, scale_lengths, scale_mass

XML = Path(msk_bench.__file__).parent / "simhive" / "msk_sim" / "body" / "chin_up.xml"
BAR = np.array([0.35, 0.0, 2.3])
BAR_TOP = BAR[2] + 0.02  # promień drążka 2 cm
TARGET = BAR_TOP + 0.04  # broda musi być 4 cm nad górą drążka (przy 5 cm brakuje zakresu w łokciach i nadgarstkach)
TRUNK_FREE, LEGS_FREE = 30.0, 40.0  # odchylenie od pionu bez kary [stopnie]
UPRIGHT_LIMIT = 45.0  # przy większym odchyleniu broda nad drążkiem się nie liczy
ELBOW_FREE, ELBOW_LIMIT = 0.05, 0.08  # o tyle metrów łokieć może cofnąć się za linię bark-nadgarstek: bez kary / zaliczone
STRENGTH = 3.0  # mnożnik dla ciała sprzed kalibracji (calibrated=False)
# Siła kalibrowana osobno dla każdej grupy, z osobnego testu (calibration/README.md): (mięśnie, mnożnik).
# Mięśnie spoza grup dostają średnią z mnożników grup (ustalenie właściciela).
MUSCLE_GROUPS = {
    "zginacze_lokcia": (("BIClong", "BICshort", "BRA", "BRD"), 1.23),  # strict barbell curl 40 kg x6
    "ciagnace_ramie": (("LAT1", "LAT2", "LAT3", "TMAJ", "PECM2", "PECM3", "DELT3", "TRIlong"), 1.34),  # wiosłowanie hantlem 50 kg x8
}
ELBOW_FLEXORS = MUSCLE_GROUPS["zginacze_lokcia"][0]
OTHER_STRENGTH = float(np.mean([factor for _, factor in MUSCLE_GROUPS.values()]))
MAX_SPEED = 200.0  # [rad/s lub m/s]; w normalnym ruchu kilkanaście
GRIP = 0.22  # połowa rozstawu nadgarstków [m]
WRAP = 0.029  # odległość środków stawów palców od osi drążka przy zawiniętym chwycie [m]
CHIN = "chin"
# (prawa, lewa) nazwy stawów ręki
ARM = [("elv_angle", "elv_angle_l"), ("shoulder_elv", "shoulder_elv_l"), ("shoulder_rot", "shoulder_lot"),
       ("elbow_flexion", "elbow_flexion_l"), ("pro_sup", "pro_sup_l"), ("flexion", "flexion_l")]


def _chin_offset():
    """Punkt brody w układzie głowy: najbardziej wysunięty w przód i w dół wierzchołek żuchwy."""
    m = mujoco.MjModel.from_xml_path(str(XML))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "hat_jaw")
    k = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
    world = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    head = m.body("head").id
    middle = world[np.abs(world[:, 1] - d.xpos[head][1]) < 0.01]
    point = middle[np.argmax(middle[:, 0] - middle[:, 2])]  # twarz jest w stronę +x
    return (point - d.xpos[head]) @ d.xmat[head].reshape(3, 3)


def left_name(model, obj, name):
    """Nazwa lewego odpowiednika (x -> x_l, x_r -> x_l, x_r2 -> x_l2, shoulder_rot -> shoulder_lot) albo None."""
    candidates = [name + "_l", "shoulder_lot" if name == "shoulder_rot" else None]
    if name.endswith("_r"):
        candidates.append(name[:-2] + "_l")
    if name[-3:-1] == "_r":
        candidates.append(name[:-3] + "_l" + name[-1])
    return next((c for c in candidates if c and mujoco.mj_name2id(model, obj, c) >= 0), None)


def _mirror_left_joints(model):
    """MSK-Bench: osie stawów lewej ręki nie są odbite (poza łokciem), więc ta sama wartość stawu
    wykręca lewą rękę w poprzek ciała. Odwraca każdą lewą oś, która nie jest lustrem prawej."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    joint = mujoco.mjtObj.mjOBJ_JOINT
    for right in range(model.njnt):
        name = left_name(model, joint, mujoco.mj_id2name(model, joint, right))
        if name is None:
            continue
        left = model.joint(name).id
        mirrored = data.xaxis[right] * [-1, 1, -1]  # obrót w lustrze płaszczyzny x-z
        if model.jnt_type[right] == mujoco.mjtJoint.mjJNT_HINGE and mirrored @ data.xaxis[left] < -0.9:
            model.jnt_axis[left] *= -1


def build_model(knee_kg=1.0, strength=None, calibrated=True):
    """calibrated: ciało 183 cm / 92 kg i skalibrowane grupy z MUSCLE_GROUPS; False: model jak w models/chinup_nadchwyt."""
    if strength is None:
        strength = OTHER_STRENGTH if calibrated else STRENGTH
    spec = mujoco.MjSpec.from_file(str(XML))
    size = HEIGHT / MODEL_HEIGHT if calibrated else 1.0
    if calibrated:
        scale_lengths(spec, size)
    for tibia in ("tibia_r", "tibia_l"):  # ciężar po połowie na każde kolano
        if knee_kg > 0:
            weight = spec.body(tibia).add_body(name=f"load_{tibia}", pos=[0.06 * size, -0.03 * size, 0])
            weight.add_geom(name=f"weight_{tibia}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.045 * knee_kg ** (1 / 4), 0, 0],
                            mass=knee_kg / 2, contype=0, conaffinity=0, rgba=[0.1, 0.3, 0.9, 1])
    for equality in spec.equalities:  # oryginalne weld blokują obrót dłoni wokół drążka
        if equality.type == mujoco.mjtEq.mjEQ_WELD:
            equality.active = False
    for hand in ("lunate", "lunate_l"):
        for point in (0, 1):
            spec.add_equality(name=f"grip_{hand}_{point}", type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_BODY,
                              name1=hand, name2="HighBar", active=False)
    spec.body("head").add_site(name=CHIN, pos=_chin_offset() * size, size=[0.012, 0, 0], rgba=[1, 0.1, 0.1, 1])
    model = spec.compile()
    _mirror_left_joints(model)
    for right, left in ARM:  # domyślne limity są miękkie: nadgarstki wykręcały się daleko poza zakres
        for name in (right, left):
            joint = model.joint(name).id
            model.jnt_solref[joint] = 0.005, 1
            model.jnt_solimp[joint][:3] = 0.99, 0.999, 0.01
    if strength != 1.0:  # mnożnik maksymalnej siły izometrycznej wszystkich mięśni
        for i in range(model.nu):
            model.actuator_gainprm[i, 2] *= strength
            model.actuator_biasprm[i, 2] *= strength
    if calibrated:
        scale_mass(model)
        for muscles, factor in MUSCLE_GROUPS.values():  # skalibrowana grupa ma własny mnożnik zamiast ogólnego
            for name in muscles:
                for side in ("", "_l"):
                    i = model.actuator(name + side).id
                    model.actuator_gainprm[i, 2] *= factor / strength
                    model.actuator_biasprm[i, 2] *= factor / strength
    return model


def _apply_couplings(model, data):
    for i in range(model.neq):
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and model.eq_obj2id[i] >= 0:
            a, b = model.eq_obj1id[i], model.eq_obj2id[i]
            x = data.qpos[model.jnt_qposadr[b]] - model.qpos0[model.jnt_qposadr[b]]
            data.qpos[model.jnt_qposadr[a]] = model.qpos0[model.jnt_qposadr[a]] + np.polyval(model.eq_data[i][:5][::-1], x)


def _solve_grip_pose(model, data, wrap=False):
    """Ręce wyprostowane nad głową, nadchwyt, łokcie zginają się przed ciało, środek ciężkości pod drążkiem."""
    ids = [(model.joint(r).id, model.joint(l).id) for r, l in ARM]
    lo = np.array([model.jnt_range[r][0] for r, _ in ids])
    hi = np.array([model.jnt_range[r][1] for r, _ in ids])

    elbow = [r for r, _ in ARM].index("elbow_flexion")

    def place(v):
        data.qpos[:] = model.qpos0
        data.qpos[:3] = v[0], 0, v[1]
        tilt = np.zeros(4)
        mujoco.mju_axisAngle2Quat(tilt, np.array([0.0, 1.0, 0.0]), v[2])
        mujoco.mju_mulQuat(data.qpos[3:7], tilt, model.qpos0[3:7].copy())
        for value, pair in zip(v[3:], ids):
            for j in pair:
                data.qpos[model.jnt_qposadr[j]] = value
        _apply_couplings(model, data)
        mujoco.mj_forward(model, data)

    def residual(v):
        place(v)
        res = []
        for side, sign in (("", -1), ("_l", 1)):
            if wrap:  # drążek u nasady palców, po stronie dłoni (od przodu), nadgarstek prawie prosty pod kostkami
                res += list(20 * (data.body("proxph3" + side).xpos - (BAR + [-WRAP, sign * GRIP, -0.008])))
                res += list(2 * data.xaxis[model.joint("mcp3_flexion" + side).id][[0, 2]])  # palce prostopadle do drążka
                res += list(10 * (data.body("lunate" + side).xpos - (BAR + [-WRAP - 0.005, sign * GRIP, -0.07])) * [0.5, 1, 0.3])
            else:
                res += list(10 * (data.body("lunate" + side).xpos - (BAR + [0, sign * GRIP, -0.06])))
            # kciuk do środka (nadchwyt)
            res.append(8 * (sign * (data.body("distal_thumb" + side).xpos[1] - data.body("distph5" + side).xpos[1]) + 0.08))
        res.append(3 * (v[3 + elbow] - 0.05))  # łokcie proste
        res.append(10 * (data.subtree_com[model.body("Full Body").id][0] - BAR[0]))
        res.append(0.3 * v[2])
        res += list(0.03 * v[3:])
        # przy zgięciu łokcia dłoń ma iść do tyłu względem barku, czyli łokieć przed ciało, jak u człowieka
        hand = data.body("lunate").xpos.copy()
        bent = v.copy()
        bent[3 + elbow] += 0.5
        place(bent)
        res.append(5 * (data.body("lunate").xpos[0] - hand[0] + 0.12))
        place(v)
        return np.array(res)

    lb, ub = np.r_[-0.5, 0.2, -0.6, lo], np.r_[1.0, 2.0, 0.6, hi]
    rng = np.random.default_rng(0)
    best = None
    for _ in range(30):
        sol = least_squares(residual, np.r_[0.3, 1.0, 0, rng.uniform(lo, hi)], bounds=(lb, ub), max_nfev=150)
        if best is None or sol.cost < best.cost:
            best = sol
    place(best.x)


def _wrap_fingers(model, data):
    """Zawija palce i kciuk wokół drążka i blokuje je w tej pozie (tylko wygląd: dłonie i tak trzymają więzy).
    Mięśnie palców zostają w sterowaniu, bo przechodzą przez nadgarstek."""
    joint = mujoco.mjtObj.mjOBJ_JOINT
    chains = [([f"mcp{i}_flexion", f"pm{i}_flexion", f"md{i}_flexion"], [f"midph{i}", f"distph{i}"]) for i in (2, 3, 4, 5)]
    chains.append((["cmc_abduction", "cmc_flexion", "mp_flexion", "ip_flexion"], ["proximal_thumb", "distal_thumb"]))
    for joints, bodies in chains:
        ids = [model.joint(name).id for name in joints]
        adr = [model.jnt_qposadr[j] for j in ids]
        lo, hi = model.jnt_range[ids].T.copy()
        last = bodies[-1]
        thumb = last == "distal_thumb"

        def residual(angles):
            data.qpos[adr] = angles
            mujoco.mj_kinematics(model, data)
            points = [data.body(name).xpos.copy() for name in bodies]
            points.append(points[-1] + 0.6 * (points[-1] - points[-2]))  # opuszek
            res = [(np.hypot(*(point - BAR)[[0, 2]]) - (WRAP if not thumb else WRAP - 0.003)) * 30 for point in points]
            tip = points[-1] - BAR
            # palce idą górą na przód i w dół, kciuk dołem na przód (chwyt zamknięty)
            res += [20 * (tip[0] - 0.022), 20 * (tip[2] - (-0.022 if thumb else 0.008))]
            if not thumb:
                res.append(20 * max(BAR[2] + WRAP - points[0][2], 0))
            else:  # kciuk dookoła drążka, pod palcem wskazującym, a nie wzdłuż drążka
                res.append(8 * (points[-1][1] - data.body("proxph2").xpos[1]))
            return np.r_[res, 0.05 * angles]

        sol = least_squares(residual, np.clip(0.6 * np.ones(len(adr)), lo, hi), bounds=(lo, hi))
        for name, address, value in zip(joints, adr, sol.x):
            for full in (name, left_name(model, joint, name)):
                j = model.joint(full).id
                data.qpos[model.jnt_qposadr[j]] = value
                model.jnt_limited[j] = 1
                model.jnt_range[j] = value - 0.005, value + 0.005
                model.jnt_solref[j] = 0.005, 1
                model.jnt_solimp[j][:3] = 0.99, 0.999, 0.01
    mujoco.mj_forward(model, data)


def _attach_hands(model, data):
    """Przyczepia dłonie do drążka w pozie zwisu. Każda dłoń ma dwa punkty na osi drążka, więc nie może się
    zsunąć ani odkręcić, ale może się obracać wokół drążka jak przy prawdziwym chwycie."""
    bar = model.body("HighBar").id
    for hand, sign in (("lunate", -1), ("lunate_l", 1)):
        body = model.body(hand).id
        for point, offset in ((0, -0.04), (1, 0.04)):
            i = model.equality(f"grip_{hand}_{point}").id
            world = BAR + [0, sign * GRIP + offset, 0]
            model.eq_data[i][:6] = np.r_[data.xmat[body].reshape(3, 3).T @ (world - data.xpos[body]), world - data.xpos[bar]]
            model.eq_solref[i] = 0.004, 1  # sztywno: domyślne więzy rozciągają się pod ciężarem ciała
            model.eq_solimp[i][:3] = 0.99, 0.999, 0.001
            data.eq_active[i] = 1
            model.eq_active0[i] = 1


def hang_state(model, wrap=False):
    """Spoczynkowy pełny zwis: poza z kinematyki, potem 4 s bezwładnego zwisu z wytłumieniem bujania."""
    data = mujoco.MjData(model)
    _solve_grip_pose(model, data, wrap)
    if wrap:
        _wrap_fingers(model, data)
    _attach_hands(model, data)
    data.qvel[:] = 0
    data.ctrl[:] = 0
    arm = [model.joint(name).id for pair in ARM for name in pair]
    stiffness, spring = model.jnt_stiffness.copy(), model.qpos_spring.copy()
    model.jnt_stiffness[arm] = 500  # na czas układania sprężyny trzymają ręce w pozie chwytu
    model.qpos_spring[model.jnt_qposadr[arm]] = data.qpos[model.jnt_qposadr[arm]]
    for step in range(2000):
        mujoco.mj_step(model, data)
        if step % 50 == 49 and step < 1800:
            data.qvel[:] = 0
    model.jnt_stiffness[:], model.qpos_spring[:] = stiffness, spring
    return data.qpos.copy()


# po jednym mięśniu z każdej grupy DynSyn barków, rąk i dłoni (i najszerszego): te grupy rozbijamy
UPPER_MARKERS = ("DELT1", "SUPSP", "LAT1", "PECM1", "CORB", "TRIlong", "BIClong", "ECRL", "FCR", "PT", "FDS5", "EDC5",
                 "EPL", "RI2", "LU_LB2")


def muscle_groups(model, split_upper=False):
    """Dla każdego mięśnia numer sterującego nim wyjścia: grupy DynSyn z MSK-Bench, lewa strona = prawa.

    split_upper: mięśnie górnej części ciała osobno (także lewa i prawa). Z grupami ludzik potrzebował ok. 2x więcej
    siły, żeby się podciągnąć (scripts/hold_test.py)."""
    config = Path(msk_bench.__file__).parents[1] / "rl_paradigms/msgym/configs/msk_bench_chin_up.json"
    group = np.zeros(model.nu, int)
    for number, members in enumerate(json.loads(config.read_text())["agent_kwargs"]["policy_kwargs"]["dynsyn"]):
        group[members] = number
    actuator = mujoco.mjtObj.mjOBJ_ACTUATOR
    for right in range(model.nu):
        left = left_name(model, actuator, mujoco.mj_id2name(model, actuator, right))
        if left:
            group[model.actuator(left).id] = group[right]
    if split_upper:
        upper = np.isin(group, [group[model.actuator(name).id] for name in UPPER_MARKERS])
        group[upper] = group.max() + 1 + np.arange(upper.sum())
    return np.unique(group, return_inverse=True)[1]


class ChinUpEnv(gym.Env):
    """Akcja w [-1, 1]: po jednym pobudzeniu (0..1) na grupę mięśni, symetrycznie; 50 decyzji na sekundę.

    Nagroda: co krok -1 (broda na wysokości zwisu) ... 0 (broda przy drążku), +10 za zaliczenie i koniec próby.
    Bez kar za technikę. Ponieważ nagroda za krok nigdy nie jest dodatnia, opłaca się zaliczyć jak najszybciej.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}
    frame_skip = 10
    success_bonus = 10.0

    def __init__(self, knee_kg=1.0, strength=None, render_mode=None, upright=True, calibrated=True,
                 target=TARGET, split_upper=None):
        self.target = target  # wysokość brody [m], od której próba jest zaliczona
        self.model = build_model(knee_kg, strength, calibrated)
        self.hang_qpos = hang_state(self.model, wrap=calibrated)  # przy okazji ustawia zaczepy w self.model
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.upright = upright  # False: dowolna technika, także zamach
        self._renderer = None
        # domyślnie razem z kalibracją; modele sprzed skalowania były trenowane na grupach
        self.group = muscle_groups(self.model, calibrated if split_upper is None else split_upper)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.group.max() + 1,), np.float32)
        self._reset_data(noise=0.0)
        self.hang_chin_z = float(self.chin()[2])
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, self._obs().shape, np.float32)

    def chin(self):
        return self.data.site(CHIN).xpos

    def tilt(self):
        """Odchylenie od pionu [stopnie]: tułów (miednica->głowa) i nogi (pięty->miednica)."""
        d = self.data
        pelvis = d.body("pelvis").xpos
        feet = (d.body("calcn_r").xpos + d.body("calcn_l").xpos) / 2
        return tuple(float(np.degrees(np.arccos(np.clip(v[2] / np.linalg.norm(v), -1, 1))))
                     for v in (d.body("head").xpos - pelvis, pelvis - feet))

    def elbow_back(self):
        """O ile metrów bardziej cofnięty łokieć jest za linią bark-nadgarstek (u człowieka idzie przed ciało)."""
        worst = 0.0
        for side in ("", "_l"):
            shoulder, elbow, wrist = (self.data.body(name + side).xpos for name in ("humerus", "ulna", "lunate"))
            line = (wrist - shoulder) / np.linalg.norm(wrist - shoulder)
            off = (elbow - shoulder) - ((elbow - shoulder) @ line) * line
            worst = max(worst, -float(off[0]))
        return worst

    def _reset_data(self, noise):
        self.elbow_worst = 0.0
        self.tilt_worst = 0.0
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.hang_qpos
        if noise:
            self.data.qvel[:] = self.np_random.normal(0, noise, self.model.nv)
        mujoco.mj_forward(self.model, self.data)

    def _obs(self):
        d, dt = self.data, self.model.opt.timestep * self.frame_skip
        activation = np.bincount(self.group, d.act) / np.bincount(self.group)
        return np.concatenate([d.qpos[2:], d.qvel * dt, activation, BAR - self.chin(), [d.qpos[0] - BAR[0]]]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_data(noise=0.01)
        return self._obs(), {}

    def step(self, action):
        self.data.ctrl[:] = (np.clip(action, -1, 1)[self.group] + 1) / 2
        mujoco.mj_step(self.model, self.data, self.frame_skip)
        chin_z = float(self.chin()[2])
        trunk, legs = self.tilt()
        elbow = self.elbow_back()
        self.elbow_worst = max(self.elbow_worst, elbow)
        self.tilt_worst = max(self.tilt_worst, trunk, legs)
        # rozsypana fizyka (ostrzeżenie MuJoCo albo absurdalne prędkości) to nigdy nie jest zaliczenie
        unstable = (not np.isfinite(self.data.qpos).all() or any(w.number for w in self.data.warning)
                    or float(np.abs(self.data.qvel).max()) > MAX_SPEED)
        if unstable:
            chin_z = self.hang_chin_z
        success = not unstable and chin_z > self.target and self.elbow_worst <= ELBOW_LIMIT and (not self.upright or self.tilt_worst <= UPRIGHT_LIMIT)  # strict: pion przez całą próbę
        reward = -float(np.clip((self.target - chin_z) / (self.target - self.hang_chin_z), 0, 1))
        if self.upright:  # 1 punkt kary za każde 30 stopni ponad swobodny zakres
            reward -= (max(trunk - TRUNK_FREE, 0) + max(legs - LEGS_FREE, 0)) / 30
        reward -= max(elbow - ELBOW_FREE, 0) / 0.1  # 1 punkt za każde 10 cm ponad swobodny zakres
        if success:
            reward += self.success_bonus
        elif unstable:
            reward = -250.0  # tyle co cała zmarnowana próba, żeby nie opłacało się psuć fizyki
        return self._obs(), reward, bool(success or unstable), False, {"is_success": bool(success), "chin_z": chin_z, "trunk": trunk, "legs": legs, "elbow": elbow}

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 720, 540)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.3, 0, 1.5]
        camera.distance, camera.elevation, camera.azimuth = 3.6, -5, 130
        option = mujoco.MjvOption()
        option.tendongroup[:] = 1
        self._renderer.update_scene(self.data, camera, option)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


gym.register("GymSimChinUp-v0", entry_point="gym_sim.chinup_env:ChinUpEnv", max_episode_steps=250)
