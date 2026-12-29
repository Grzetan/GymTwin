"""Dip na poręczach na MS-Human-700: start w podporze na górze, zejście do głębokości, wyjście i utrzymanie wyprostu.

Chwyt neutralny, dłonie przyczepione do poręczy, nadgarstki zablokowane prosto (decyzja właściciela), nogi wolne (steruje nimi sieć), ciężar przy kostkach. Mięsień zębaty wyłączony jak w chin-upie: tu przez sprzężoną
łopatkę sam dawałby ok. 60% pracy wypchnięcia. Siła mięśni pchających NIE jest skalibrowana (calibration/README.md).
"""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from scipy.optimize import least_squares

from gym_sim.chinup_env import MAX_SPEED, ChinUpEnv, muscle_groups
from gym_sim.ms700 import ARM, XML, add_grips, add_load, couplings, finish_model, load_spec, muscle_ids

HEIGHT_BARS = 1.6      # wysokość osi poręczy [m]
WIDTH = 0.28           # połowa rozstawu poręczy [m] (środki 56 cm od siebie)
RADIUS = 0.022
DEPTH = 0.02           # poza "dół" (kinematyka): środek barku tyle poniżej łokcia [m]
BEND = 105.0           # zgięcie łokci w okolicy dołu, tylko do nagrody; dół liczy się z wysokości barków (deep)
LOCKOUT = 5.0          # zaliczona góra: zgięcie obu łokci poniżej tyle [stopnie]
HOLD = 25              # przez tyle kroków z rzędu (0,5 s)
LEG_LIMIT = 30.0       # nogi dalej od pionu kończą próbę jako niezaliczoną [stopnie]
FALL_TRUNK = 60.0      # przewrócenie: tułów dalej od pionu [stopnie] albo barki dużo poniżej pozy "dół"
FALL_DROP = 0.15       # [m]
# Koniec próby po przewróceniu, machnięciu nogami albo rozsypaniu fizyki. Tylko trochę więcej niż koszt stania w miejscu
# (gamma 0.99 i -1 za krok to ok. -100), żeby próbowanie się opłacało. Przy -250 sieć wolała nie zaczynać zejścia.
FAILURE = -110.0
# Trening zaostrza nogi etapami: (granica [stopnie], waga kary). Sprawdzian i film: ostatni etap.
LEG_STAGES = ((60.0, 0.25), (50.0, 0.5), (40.0, 0.75), (LEG_LIMIT, 1.0))
# Dłoń na poręczy trzyma w jednym punkcie, a obrotowi przeciwstawia się tylko z ograniczonym momentem: ok. 450 N na dłoń
# i środek nacisku najwyżej ok. 5 cm od środka chwytu. Bez limitu ciało "opierało się o niewidzialną ścianę" (250 Nm).
GRIP_TORQUE = 25.0     # [Nm] na dłoń, wokół osi poprzecznej (przechył w przód i w tył)
GRIP_YAW = 15.0        # [Nm] na dłoń, wokół pionu
GRIP_ROLL = 60.0       # [Nm] na dłoń, wokół osi poręczy: dłoń się nie przetacza na boki
GRIP_STIFF = 200.0     # [Nm/rad]
GRIP_DAMP = 2.0        # [Nm s/rad]
ROLL_STIFF, ROLL_DAMP = 600.0, 6.0  # sztywniej wokół osi poręczy (nie pomaga w balansie przód-tył)
BALANCE = 0.08         # góra się liczy, gdy środek ciężkości jest w poziomie najwyżej tyle od chwytu [m]
HOLD_SPEED = 0.5       # i przy prędkości środka ciężkości poniżej [m/s]; lekkie kołysanie nóg jest w porządku
# W podporze człowiek jest już napięty; bez tego ciało opada, zanim mięśnie się włączą (100 ms).
TENSE = ("TRIlong", "TRIlat", "TRImed", "PECM1", "PECM2", "PECM3", "DELT1", "CORB", "LD", "trap", "FCR", "FCU")
TENSE_LEVEL = 0.5
# Trening od przykładu: sieć dodaje poprawki do zapisanych napięć (akcja = przykład[t] + skala * wyjście sieci),
# a nagroda co krok to bliskość zapisanego ruchu. Skala rośnie z ciężarem: przy 1 kg przykład wystarcza prawie sam.
RESIDUAL, RESIDUAL_KG, RESIDUAL_MAX = 0.15, 0.01, 0.8
TRACKED = ("elv_angle", "shoulder_elv", "shoulder_rot", "elbow_flexion", "pro_sup")
SUCCESS_DEMO, FAILURE_DEMO = 100.0, -10.0  # sukces musi być wart więcej niż dalsze zbieranie punktów za śledzenie
AFTER_DEMO = 75  # tyle kroków po końcu przykładu trwa próba (potem ucięta)


def _add_bars(spec):
    """Poręcze w scenie. Zwraca pozę zerową oryginalnego modelu (do policzenia punktów na goleniach)."""
    xml_model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(xml_model)
    mujoco.mj_forward(xml_model, data)
    bars = spec.worldbody.add_body(name="DipBars", pos=[0, 0, HEIGHT_BARS])
    for side, y in (("r", -WIDTH), ("l", WIDTH)):
        bars.add_geom(name=f"bar_{side}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[RADIUS, 0.35, 0], pos=[0, y, 0],
                      zaxis=[1, 0, 0], contype=0, conaffinity=0, rgba=[0.5, 0.5, 0.55, 1])
        bars.add_geom(name=f"post_{side}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.025, HEIGHT_BARS / 2, 0],
                      pos=[0.33, y, -HEIGHT_BARS / 2], contype=0, conaffinity=0, rgba=[0.35, 0.35, 0.4, 1])
    return data


def build_dip_model(ankle_kg=1.0, strength=None):
    spec, _, hands, size = load_spec()
    raw = _add_bars(spec)
    points, plate = [], None
    for side in ("r", "l"):
        tibia, talus = raw.body(f"tibia_{side}"), raw.body(f"talus_{side}")
        rotation = tibia.xmat.reshape(3, 3)
        points.append(rotation.T @ (talus.xpos - tibia.xpos) * size)
        if side == "r":
            center = talus.xpos * size * [1, 0, 1] + [0.09, 0, 0.06]  # przed kostkami, w linii środka ciała
            plate = (rotation.T @ (center - tibia.xpos * size), rotation.T @ np.array([1.0, 0, 0]))
    add_load(spec, ankle_kg, points)
    add_grips(spec, "DipBars")
    if ankle_kg > 0:
        radius = min(0.085 + 0.02 * np.sqrt(ankle_kg), 0.225)
        for name, r, half, color in (("plate", radius, 0.018, [0.08, 0.08, 0.09, 1]),
                                     ("plate_hub", radius * 0.3, 0.022, [0.55, 0.56, 0.6, 1])):
            spec.body("tibia_r").add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, half, 0],
                                          pos=plate[0], zaxis=plate[1], mass=0, contype=0, conaffinity=0, rgba=color)
    for side in ("r", "l"):  # nadgarstki prosto
        for joint in ("flexion", "deviation"):
            spec.add_equality(name=f"lock_{joint}_{side}", type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT,
                              name1=f"{joint}_{side}", data=np.r_[0.0, np.zeros(10)], solref=[0.004, 1],
                              solimp=[0.99, 0.999, 0.001, 0.5, 2])
    return finish_model(spec, strength, lock_legs=False), hands


def solve_pose(model, hands, bottom, like=None, depth=None, bend_to=None):
    """Poza z kinematyki: dłonie na poręczach, środek ciężkości nad chwytem; dół albo wyprost.

    like: poza, której skręt ramienia i przedramienia trzymać (przy prostym łokciu są dla dłoni zamienne)."""
    data = mujoco.MjData(model)
    ids = [(model.joint(n + "_r").id, model.joint(n + "_l").id) for n in ARM]
    lo = np.array([model.jnt_range[r][0] for r, _ in ids])
    hi = np.array([model.jnt_range[r][1] for r, _ in ids])
    elbow = ARM.index("elbow_flexion")
    for joint in ("flexion", "deviation"):  # zablokowane
        lo[ARM.index(joint)], hi[ARM.index(joint)] = -0.005, 0.005
    root = [model.jnt_qposadr[model.joint(n).id] for n in ("pelvis_tx", "pelvis_ty", "pelvis_tilt")]
    lean_target = np.radians(25.0 if bottom else 8.0)  # tułów pochylony w przód
    if depth is not None:  # poza pośrednia: część drogi od podporu (0) do dołu (1), łokieć zadany
        lean_target = np.radians(8.0 + 17.0 * depth)

    def place(v):
        data.qpos[:] = model.qpos0
        data.qpos[root] = v[:3]
        for side in ("_r", "_l"):
            data.qpos[model.jnt_qposadr[model.joint("hip_flexion" + side).id]] = v[-1]
        for value, pair in zip(v[3:-1], ids):
            for j in pair:
                data.qpos[model.jnt_qposadr[j]] = value
        couplings(model, data)
        mujoco.mj_forward(model, data)

    def world(hand, key):
        body = data.body(hand)
        return body.xpos + body.xmat.reshape(3, 3) @ hands[hand][key]

    def residual(v):
        place(v)
        res = []
        for hand, sign in (("hand_r", -1), ("hand_l", 1)):
            grip = np.array([0.0, sign * WIDTH, HEIGHT_BARS])
            center = world(hand, "srodek")
            res += list(20 * (center - grip))
            res += list(8 * (world(hand, "klykcie") - center - [0, sign * 0.035, -0.006]))  # kłykcie na zewnątrz
            res += list(8 * (world(hand, "opuszek") - center - [0.017, -sign * 0.032, -0.015]))
            res += list(8 * (world(hand, "wskazujacy") - world(hand, "maly") - [0.045, 0, 0]))  # kciuk z przodu
        shoulder, bend = data.body("humerus_r").xpos, data.body("ulna_r").xpos
        trunk = data.body("head_neck").xpos - data.body("pelvis").xpos
        res.append(4 * (np.arctan2(trunk[0], trunk[2]) - lean_target))
        res.append(8 * data.subtree_com[model.body("pelvis").id][0])
        res.append(3 * (abs(bend[1]) - WIDTH - 0.02))  # łokcie nie rozjeżdżają się na boki
        if depth is not None:
            res.append(6 * (v[3 + elbow] - np.radians(3 + (bend_to - 3) * depth)))
        elif bottom:
            res.append(20 * (shoulder[2] - (bend[2] - DEPTH)))
        else:
            res.append(3 * (v[3 + elbow] - np.radians(3)))
        res += list(0.02 * v[3:-1])
        legs = data.body("pelvis").xpos - (data.body("calcn_r").xpos + data.body("calcn_l").xpos) / 2
        res.append(4 * np.arctan2(legs[0], legs[2]))  # nogi wiszą pionowo (zgięcie w biodrach)
        if depth is not None:  # dłoń nie przetacza się ani nie skręca; lekko pochylić w przód i w tył może
            for hand in ("hand_r", "hand_l"):
                error = data.body(hand).xmat.reshape(3, 3) @ like.body(hand).xmat.reshape(3, 3).T
                angle = 0.5 * np.array([error[2, 1] - error[1, 2], error[0, 2] - error[2, 0], error[1, 0] - error[0, 1]])
                res += list(angle * [6.0, 1.0, 6.0])
        if like is not None and depth is None:
            for name in ("shoulder_rot", "pro_sup"):
                res.append(1.5 * (v[3 + ARM.index(name)] - like.qpos[model.joint(name + "_r").qposadr[0]]))
        return np.array(res)

    hip = model.jnt_range[model.joint("hip_flexion_r").id]
    lb, ub = np.r_[-1.0, -0.8, -0.9, lo, hip[0]], np.r_[1.0, 2.0, 0.9, hi, hip[1]]
    rng = np.random.default_rng(0)
    best = None
    for _ in range(8):
        first = np.r_[0.0, 0.8, 0.0, rng.uniform(lo, hi), 0.3]
        sol = least_squares(residual, np.clip(first, lb, ub), bounds=(lb, ub), max_nfev=120)
        if best is None or sol.cost < best.cost:
            best = sol
    place(best.x)
    return data


def attach_hands(model, data):
    """Dwa punkty na osi każdej poręczy (wzdłuż x)."""
    bars = model.body("DipBars").id
    for hand, sign in (("hand_r", -1), ("hand_l", 1)):
        body = data.body(hand)
        model.eq_active0[model.equality(f"grip_{hand}_1").id] = 0
        data.eq_active[model.equality(f"grip_{hand}_1").id] = 0
        for point, offset in ((0, 0.0),):
            i = model.equality(f"grip_{hand}_{point}").id
            target = np.array([offset, sign * WIDTH, HEIGHT_BARS])
            model.eq_data[i][:6] = np.r_[body.xmat.reshape(3, 3).T @ (target - body.xpos), target - data.xpos[bars]]
            model.eq_solref[i] = 0.004, 1
            model.eq_solimp[i][:3] = 0.99, 0.999, 0.001
            model.eq_active0[i] = 1
            data.eq_active[i] = 1


class DipEnv(ChinUpEnv):
    """Akcje jak w chin-upie (grupy mięśni, lewa = prawa, 50 Hz).

    Powtórzenie ma dwie fazy: 0 = zejście (aż oba barki będą nie wyżej niż łokcie), 1 = wyjście do wyprostu
    (łokcie < 5°). Nogi ponad 30° od pionu kończą próbę.
    Szybkie zejście jest w porządku (decyzje właściciela), przewrócenie też kończy próbę.
    Nagroda: co krok postęp - 1, gdzie postęp to 0..0,5 w zejściu i 0,5..1 w wyjściu; +10 za utrzymany wyprost.
    """

    def __init__(self, ankle_kg=1.0, strength=None, render_mode=None, random_start=False, leg_limit=LEG_LIMIT, demo=None):
        # random_start (tylko trening): część prób zaczyna się w dole albo w połowie zejścia, żeby sieć poznała
        # wypychanie, zanim sama nauczy się schodzić. Sprawdzian i film zawsze zaczynają się od góry.
        self.random_start = random_start
        self.leg_limit = leg_limit  # luźniej tylko w treningu; sprawdzian i film mają LEG_LIMIT
        self.leg_weight = 1.0
        self._start = None
        self.model, hands = build_dip_model(ankle_kg, strength)
        bottom = solve_pose(self.model, hands, bottom=True)
        top = solve_pose(self.model, hands, bottom=False, like=bottom)
        self.top_qpos, self.top_z = top.qpos.copy(), float(self._shoulder_z(top))
        self.bottom_qpos, self.bottom_z = bottom.qpos.copy(), float(self._shoulder_z(bottom))
        attach_hands(self.model, top)
        self.top_gap = float(top.body("humerus_r").xpos[2] - top.body("ulna_r").xpos[2])
        self.grip_rest = {h: top.body(h).xmat.reshape(3, 3).copy() for h in ("hand_r", "hand_l")}
        self.start_qpos = self.top_qpos
        self.waypoints = [self.top_qpos]
        previous = top
        bend_to = float(np.degrees(bottom.qpos[self.model.joint("elbow_flexion_r").qposadr[0]]))
        for depth in np.linspace(0, 1, 9)[1:]:
            previous = solve_pose(self.model, hands, bottom=True, like=top, depth=float(depth), bend_to=bend_to)
            self.waypoints.append(previous.qpos.copy())
        self.bottom_bend = bend_to
        # przy prostych nadgarstkach dłoń lekko buja się na poręczy razem z przedramieniem: to jej naturalne ułożenie
        data = mujoco.MjData(self.model)
        self.grip_path = []
        for q in self.waypoints:
            data.qpos[:] = q
            mujoco.mj_forward(self.model, data)
            turn = data.body("hand_r").xmat.reshape(3, 3) @ self.grip_rest["hand_r"].T
            self.grip_path.append((q[self.model.joint("elbow_flexion_r").qposadr[0]], np.arctan2(turn[0, 2] - turn[2, 0], turn[0, 0] + turn[2, 2])))
        self.bottom_z = float(self._shoulder_z(previous))
        self.data = mujoco.MjData(self.model)
        self.render_mode, self._renderer = render_mode, None
        self.group = muscle_groups(self.model)
        self.tense = muscle_ids(self.model, TENSE)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.group.max() + 1,), np.float32)
        # przykład: napięcia (.npy) i stany ciała z jego odtworzenia przy 1 kg (_stany.npz), wspólne dla ciężarów
        self.demo, self.states, self.t = None, None, 0
        if demo:
            self.demo = np.load(demo)
            stored = Path(demo).with_name(Path(demo).stem + "_stany.npz")
            self.states = dict(np.load(stored)) if stored.exists() else None
            self.residual = min(RESIDUAL + RESIDUAL_KG * (ankle_kg - 1), RESIDUAL_MAX)
            names = [n + s for n in TRACKED for s in ("_r", "_l")] + ["pelvis_tilt"]
            self.track = np.array([self.model.joint(n).qposadr[0] for n in names])
            self.root = np.array([self.model.joint(n).qposadr[0] for n in ("pelvis_tx", "pelvis_ty")])
            data = mujoco.MjData(self.model)  # położenie środka ciężkości w przykładzie
            self.demo_com = []
            for q in self.states["qpos"]:
                data.qpos[:] = q
                mujoco.mj_kinematics(self.model, data)
                mujoco.mj_comPos(self.model, data)
                self.demo_com.append(float(data.subtree_com[self.model.body("pelvis").id][0]))
        self._reset_data(noise=0.0)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, self._obs().shape, np.float32)

    @staticmethod
    def _shoulder_z(data):
        return (data.body("humerus_r").xpos[2] + data.body("humerus_l").xpos[2]) / 2

    def elbows(self):
        """Zgięcie łokci [stopnie]."""
        return [float(np.degrees(self.data.qpos[self.model.joint("elbow_flexion" + s).qposadr[0]])) for s in ("_r", "_l")]

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        self._start = None
        if self.random_start and self.states is not None:
            if self.np_random.random() < 0.5:  # połowa prób od góry, reszta z dowolnego miejsca przykładu
                self._start = int(self.np_random.integers(1, len(self.states["qpos"]) - 5))
        elif self.random_start:
            pick = self.np_random.random()
            if pick < 0.10:
                self._start = len(self.waypoints) - 1              # na dole: tylko wypchnąć
            elif pick < 0.30:
                self._start = int(self.np_random.integers(3, 6))
            elif pick < 0.65:
                self._start = int(self.np_random.integers(1, 3))   # tuż przy górze: tu jeszcze nie rusza
        self._reset_data(noise=0.01)
        return self._obs(), {}

    def grip_target(self, hand):
        """Ułożenie dłoni, od którego chwyt stawia opór: zależy od ugięcia łokci (tabela z póz pośrednich)."""
        bend = np.radians(np.mean(self.elbows()))
        pitch = np.interp(bend, *zip(*self.grip_path))
        c, s = np.cos(pitch), np.sin(pitch)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ self.grip_rest[hand]

    def grip_torques(self):
        """Moment, którym poręcz (przez zaciśniętą dłoń) przeciwstawia się obrotowi dłoni; z limitem."""
        d, velocity = self.data, np.zeros(6)
        for hand in self.grip_rest:
            body = self.model.body(hand).id
            error = d.xmat[body].reshape(3, 3) @ self.grip_target(hand).T  # obrót od naturalnego ułożenia
            angle = 0.5 * np.array([error[2, 1] - error[1, 2], error[0, 2] - error[2, 0], error[1, 0] - error[0, 1]])
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
            torque = -np.array([ROLL_STIFF, GRIP_STIFF, GRIP_STIFF]) * angle - np.array([ROLL_DAMP, GRIP_DAMP, GRIP_DAMP]) * velocity[:3]
            d.xfrc_applied[body, 3] = np.clip(torque[0], -GRIP_ROLL, GRIP_ROLL)
            d.xfrc_applied[body, 4] = np.clip(torque[1], -GRIP_TORQUE, GRIP_TORQUE)
            d.xfrc_applied[body, 5] = np.clip(torque[2], -GRIP_YAW, GRIP_YAW)

    def balance(self):
        """O ile środek ciężkości jest przed chwytem [m]."""
        return float(self.data.subtree_com[self.model.body("pelvis").id][0])

    def set_legs(self, limit, weight):
        self.leg_limit, self.leg_weight = limit, weight

    def gap(self):
        """O ile staw barkowy jest wyżej niż łokieć, z gorszej strony [m]."""
        return max(float(self.data.body("humerus" + s).xpos[2] - self.data.body("ulna" + s).xpos[2]) for s in ("_r", "_l"))

    def deep(self):
        """Dół: oba stawy barkowe na wysokości łokci lub niżej."""
        return self.gap() <= 0

    def _reset_data(self, noise):
        self.held, self.tilt_worst, self.phase = 0, 0.0, 0
        mujoco.mj_resetData(self.model, self.data)
        self.t = 0
        if self.states is not None and self._start is not None:
            k = self.t = self._start
            self.data.qpos[:], self.data.qvel[:] = self.states["qpos"][k], self.states["qvel"][k]
            self.data.act[:] = self.states["act"][k]
            self.held, self.phase = int(self.states["held"][k]), int(self.states["phase"][k])
        else:
            self.data.qpos[:] = self.start_qpos if self._start is None else self.waypoints[self._start]
            if self._start == len(self.waypoints) - 1:
                self.phase = 1
            self.data.act[self.tense] = TENSE_LEVEL
        if noise:
            self.data.qvel[:] += self.np_random.normal(0, noise, self.model.nv)
        mujoco.mj_forward(self.model, self.data)

    def _obs(self):
        d, dt = self.data, self.model.opt.timestep * self.frame_skip
        activation = np.bincount(self.group, d.act) / np.bincount(self.group)
        com = d.subtree_com[self.model.body("pelvis").id]
        extra = np.r_[com - [0, 0, HEIGHT_BARS], self.held / HOLD, self.phase]
        if self.demo is not None:  # gdzie jesteśmy w przykładzie
            x = self.t / len(self.demo)
            extra = np.r_[extra, x, np.sin(2 * np.pi * x), np.cos(2 * np.pi * x)]
        return np.concatenate([d.qpos, d.qvel * dt, activation, extra]).astype(np.float32)

    def step(self, action):
        if self.demo is not None:
            action = self.demo[min(self.t, len(self.demo) - 1)] + self.residual * np.asarray(action)
            self.t += 1
        self.data.ctrl[:] = (np.clip(action, -1, 1)[self.group] + 1) / 2
        pelvis = self.model.body("pelvis").id
        before = self.data.subtree_com[pelvis].copy()
        for _ in range(self.frame_skip):
            self.grip_torques()
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        speed = float(np.linalg.norm(self.data.subtree_com[pelvis] - before) / (self.model.opt.timestep * self.frame_skip))
        unstable = (not np.isfinite(self.data.qpos).all() or any(w.number for w in self.data.warning)
                    or float(np.abs(self.data.qvel).max()) > MAX_SPEED)
        trunk, legs = self.tilt()
        self.tilt_worst = max(self.tilt_worst, trunk, legs)
        z = self.bottom_z if unstable else float(self._shoulder_z(self.data))
        if not unstable and self.deep():
            self.phase = 1
        locked = not unstable and self.phase == 1 and max(self.elbows()) < LOCKOUT and abs(self.balance()) < BALANCE
        self.held = self.held + 1 if locked and speed < HOLD_SPEED else 0
        fallen = not unstable and (trunk > FALL_TRUNK or z < self.bottom_z - FALL_DROP)
        swung = not unstable and legs > self.leg_limit
        success = not fallen and not swung and self.held >= HOLD
        if self.phase:  # postęp z łokcia, który jest dalej od celu
            progress = 0.5 + 0.5 * float(np.clip((BEND - max(self.elbows())) / (BEND - LOCKOUT), 0, 1))
        else:
            progress = 0.5 * float(np.clip(min(self.elbows()) / BEND, 0, 1))
        reward = progress - 1.0
        reward -= max(trunk - 30, 0) / 30 + self.leg_weight * max(legs - 20, 0) / 20  # łagodne ostrzeżenie przed granicą nóg
        if self.phase and not locked:
            reward -= 0.1  # góra bez wyprostu to jeszcze nie góra
        if self.demo is not None and not unstable:
            k = min(self.t, len(self.states["qpos"]) - 1)
            q = self.states["qpos"][k]
            pose = np.exp(-np.mean((self.data.qpos[self.track] - q[self.track]) ** 2) / 0.05)
            root = np.exp(-np.sum((self.data.qpos[self.root] - q[self.root]) ** 2) / 0.005)
            balance = np.exp(-(self.balance() - self.demo_com[k]) ** 2 / 0.002)
            reward = 0.4 * pose + 0.3 * root + 0.3 * balance
        if success:
            reward += SUCCESS_DEMO if self.demo is not None else self.success_bonus
        elif unstable or fallen or swung:
            reward = FAILURE_DEMO if self.demo is not None else FAILURE
        done = bool(success or unstable or fallen or swung)
        late = not done and self.demo is not None and self.t >= len(self.demo) + AFTER_DEMO
        return self._obs(), reward, done, late, {
            "progress": 0.0 if unstable else progress, "fallen": bool(fallen), "swung": bool(swung),
            "is_success": bool(success), "shoulder_z": z, "elbows": self.elbows(), "held": self.held,
            "trunk": trunk, "legs": legs, "speed": speed, "phase": self.phase}

    def render(self, azimuth=130, elevation=-10):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 720, 540)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0, 0, 1.35]
        camera.distance, camera.elevation, camera.azimuth = 3.2, elevation, azimuth
        option = mujoco.MjvOption()
        option.tendongroup[:] = 1
        self._renderer.update_scene(self.data, camera, option)
        return self._renderer.render()


gym.register("GymSimDip-v0", entry_point="gym_sim.dip_env:DipEnv", max_episode_steps=400)
