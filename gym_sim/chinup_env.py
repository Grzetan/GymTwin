"""Chin-up na MS-Human-700: start w pełnym zwisie, zaliczone gdy broda znajdzie się nad drążkiem.

Model ciała: gym_sim/ms700.py. Model sam wymyśla technikę (bez naśladowania nagrania).
"""
import re

import gymnasium as gym
import mujoco
import numpy as np

from gym_sim.ms700 import BAR, BAR_TOP, build_model, hang_state

TARGET = BAR_TOP + 0.04  # broda musi być 4 cm nad górą drążka
TRUNK_FREE, LEGS_FREE = 30.0, 40.0  # odchylenie od pionu bez kary [stopnie]
UPRIGHT_LIMIT = 45.0  # przy większym odchyleniu broda nad drążkiem się nie liczy
ELBOW_FREE, ELBOW_LIMIT = 0.05, 0.08  # o tyle metrów łokieć może cofnąć się za linię bark-nadgarstek: bez kary / zaliczone
CHIN_BEHIND = 0.15  # o tyle metrów w poziomie broda może być za drążkiem, żeby próba się liczyła
MAX_SPEED = 200.0  # [rad/s lub m/s]; w normalnym ruchu kilkanaście

# Mięśnie ręki i obręczy barkowej: sterowane osobno dla lewej i prawej strony (początki nazw).
UPPER = ("LD", "DELT", "SUPSP", "INFSP", "SUBSC", "TMIN", "TMAJ", "PECM", "CORB", "TRI", "ANC", "SUP", "BIC", "BRA",
         "BRD", "ECR", "ECU", "FCR", "FCU", "PL", "PT", "PQ", "trap", "levator", "SerrAnt", "FD", "ED", "EIP", "EPL",
         "EPB", "FPL", "APL")


def group_name(name):
    """Nazwa wyjścia sterującego mięśniem. Pasma jednego mięśnia idą razem; nogi, tułów i szyja: lewa = prawa."""
    base = re.sub(r"_[rlRL]$", "", name)
    side = name[len(base):].lower() or "_r"
    if base.startswith(UPPER):
        if base.startswith(("DELT", "PECM")):  # trzy części to osobne mięśnie
            key = base
        elif base.startswith("LD"):  # najszerszy: część piersiowa, lędźwiowo-biodrowa i żebrowa
            key = "LD_T" if base.startswith("LD_T") else "LD_R" if base.startswith("LD_R") else "LD_L"
        elif base.startswith(("FDS", "FDP", "FPL")):
            key = "zginacze_palcow"
        elif base.startswith(("EDC", "EDM", "EIP", "EPL", "EPB", "APL")):
            key = "prostowniki_palcow"
        elif base.startswith("trap"):
            key = "_".join(base.split("_")[:2])
        elif base.startswith("SerrAnt"):
            key = "SerrAnt"
        else:
            key = base
        return key + side
    if base.startswith(("IL_", "EO", "IO", "ExtIC", "IntIC", "Ps_", "LTpT", "LTpL", "QL", "MF", "multifidus")):
        return re.match(r"[A-Za-z]+", base).group()
    return re.sub(r"(_T\d.*|_c\d.*|_m\d.*|\d)$", "", base)


def muscle_groups(model):
    """Dla każdego mięśnia numer sterującego nim wyjścia."""
    return np.unique([group_name(model.actuator(i).name) for i in range(model.nu)], return_inverse=True)[1]


class ChinUpEnv(gym.Env):
    """Akcja w [-1, 1]: po jednym pobudzeniu (0..1) na grupę mięśni, symetrycznie; 50 decyzji na sekundę.

    Nagroda: co krok -1 (broda na wysokości zwisu) ... 0 (broda przy drążku), +10 za zaliczenie i koniec próby.
    Bez kar za technikę. Ponieważ nagroda za krok nigdy nie jest dodatnia, opłaca się zaliczyć jak najszybciej.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}
    frame_skip = 10
    success_bonus = 10.0

    def __init__(self, knee_kg=1.0, strength=None, render_mode=None, upright=True, target=TARGET):
        self.target = target  # wysokość brody [m], od której próba jest zaliczona
        self.model, hands = build_model(knee_kg, strength)
        self.hang_qpos = hang_state(self.model, hands)  # przy okazji ustawia zaczepy w self.model
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.upright = upright  # False: dowolna technika, także zamach
        self._renderer = None
        self.group = muscle_groups(self.model)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.group.max() + 1,), np.float32)
        self._reset_data(noise=0.0)
        self.hang_chin_z = float(self.chin()[2])
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, self._obs().shape, np.float32)

    def chin(self):
        return self.data.site("chin").xpos

    def tilt(self):
        """Odchylenie od pionu [stopnie]: tułów (miednica->głowa) i nogi (pięty->miednica)."""
        d = self.data
        pelvis = d.body("pelvis").xpos
        feet = (d.body("calcn_r").xpos + d.body("calcn_l").xpos) / 2
        return tuple(float(np.degrees(np.arccos(np.clip(v[2] / np.linalg.norm(v), -1, 1))))
                     for v in (d.body("head_neck").xpos - pelvis, pelvis - feet))

    def chin_behind(self):
        """O ile metrów za dużo broda jest za drążkiem (0: w granicy CHIN_BEHIND)."""
        return max(float(BAR[0] - self.chin()[0]) - CHIN_BEHIND, 0.0)

    def elbow_back(self):
        """O ile metrów bardziej cofnięty łokieć jest za linią bark-nadgarstek (u człowieka idzie przed ciało)."""
        worst = 0.0
        for side in ("_r", "_l"):
            shoulder, elbow, wrist = (self.data.body(name + side).xpos for name in ("humerus", "ulna", "hand"))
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
        return np.concatenate([d.qpos, d.qvel * dt, activation, BAR - self.chin()]).astype(np.float32)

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
        behind = self.chin_behind()
        success = not unstable and behind == 0.0 and chin_z > self.target and self.elbow_worst <= ELBOW_LIMIT and (not self.upright or self.tilt_worst <= UPRIGHT_LIMIT)  # strict: pion przez całą próbę
        missing = float(np.clip((self.target - chin_z) / (self.target - self.hang_chin_z), 0, 1))
        reward = -missing
        # broda za daleko za drążkiem: kara rośnie z wysokością, ale na tyle mała, że ciągnięcie w górę zawsze się opłaca
        reward -= (1 - missing) * behind / 0.25
        if self.upright:  # 1 punkt kary za każde 30 stopni ponad swobodny zakres
            reward -= (max(trunk - TRUNK_FREE, 0) + max(legs - LEGS_FREE, 0)) / 30
        reward -= max(elbow - ELBOW_FREE, 0) / 0.1  # 1 punkt za każde 10 cm ponad swobodny zakres
        if success:
            reward += self.success_bonus
        elif unstable:
            reward = -250.0  # tyle co cała zmarnowana próba, żeby nie opłacało się psuć fizyki
        return self._obs(), reward, bool(success or unstable), False, {"is_success": bool(success), "chin_z": chin_z, "trunk": trunk, "legs": legs, "elbow": elbow, "behind": behind}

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
