"""Stanie na rękach (GymSimHandstand-v0). Start w gotowej pozie, cel: ustać jak najdłużej i jak najprościej.

Koniec próby: coś poza dłońmi dotyka ziemi, tułów lub nogi ponad 30° od pionu, dłonie w powietrzu, nogi rozjechane.
Akcja w [-1, 1] (lewa = prawa): poprawka do napięć, które trzymają pozę w bezruchu (0 = dokładnie one). Przy
osłabionych mięśniach napięcie bazowe rośnie o tyle, żeby siła była ta sama (o ile starcza).
Odruch na rozciąganie (jak rdzeniowy u człowieka, bez opóźnienia): mięsień wydłużany ponad długość ze startu
napina się mocniej. Bez niego i bez sieci ludzik przewraca się po 0,4 s, z nim po ok. 1,2 s.
Odruch równowagi w nadgarstkach (napisany ręcznie, nie wyuczony): środek ciężkości ucieka w palce = mocniej zginacze.
Ten sam sterownik utrzymał "posąg" (scripts/handstand_balance.py). Sieć dokłada poprawki, także do nadgarstków.
Rusztowanie (assist, tylko w treningu): sprężyny w stawach poza nadgarstkami ciągną do pozy startowej; 1 = pełne,
0 = brak. Trening zmniejsza je etapami do zera (scripts/train_handstand.py); gotowa sieć stoi bez pomocy.
live_fatigue: zamiast stałego losowego osłabienia mięśnie męczą się w trakcie próby (do filmu i pomiaru czasu).
Osłabienie: w każdej próbie losowe dla każdej okolicy (gym_sim/fatigue.py), od 0 do max_weak; sieć je widzi.
"""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from gym_sim.chinup_env import MAX_SPEED, muscle_groups
from gym_sim.fatigue import RATES, Fatigue, regions
from gym_sim.handstand import RADIUS, build_model, contact_ids

STANCE = Path(__file__).with_name("handstand_stance.npz")  # poza i napięcia: scripts/handstand.py --save
BALANCE_KP, BALANCE_KD = 30.0, 10.0  # odruch równowagi: [1/m], [s/m]
FLEXORS = ("FCR", "FCU", "PL_", "FDS", "FDP", "FPL")
EXTENSORS = ("ECR", "ECU", "EDC", "EDM", "EIP", "EPL", "EPB", "APL")
MAX_TILT = 30.0        # [stopnie]
REFLEX_LENGTH, REFLEX_SPEED = 15.0, 1.0
MAX_APART = 0.35       # pięty dalej od siebie = koniec [m]
MAX_KNEE = 45.0        # [stopnie]
FOREARM_SLACK = 0.025  # końce kości przedramienia przy nadgarstku sięgają ok. 1,7 cm pod dłoń (tam u człowieka jest jej pięta)
FLOOR_GAP = 0.005      # niżej = dotyka ziemi [m]
SECONDS = 10.0         # długość próby w treningu
ASSIST_STIFFNESS, ASSIST_DAMPING = 600.0, 30.0  # [Nm/rad], [Nm s/rad] przy assist = 1
# (rusztowanie, największe losowe osłabienie): najpierw znika pomoc w stawach, potem rośnie osłabienie
STAGES = ((1.0, 0.0), (0.6, 0.0), (0.4, 0.0), (0.25, 0.0), (0.15, 0.0), (0.08, 0.0), (0.04, 0.0),
          (0.03, 0.0), (0.02, 0.0), (0.012, 0.0), (0.006, 0.0), (0.0, 0.0),
          (0.0, 0.15), (0.0, 0.3), (0.0, 0.5))


class HandstandEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}
    frame_skip = 10

    def __init__(self, max_weak=0.0, seconds=SECONDS, render_mode=None, live_fatigue=False, assist=0.0):
        self.model = m = build_model()
        self.data = mujoco.MjData(m)
        self.render_mode, self._renderer = render_mode, None
        self.max_weak, self.steps_max = max_weak, int(seconds * 50)
        self.live_fatigue = live_fatigue
        self.width = m.actuator_lengthrange[:, 1] - m.actuator_lengthrange[:, 0]
        stance = np.load(STANCE)
        self.pose, self.stance_act = stance["qpos"], stance["act"]
        self.group = muscle_groups(m)
        self.count = np.bincount(self.group)
        self.fatigue = Fatigue(m)
        muscles = [m.actuator(i).name for i in range(m.nu)]
        self.sway = (np.array([n.startswith(FLEXORS) for n in muscles], float)
                     - np.array([n.startswith(EXTENSORS) for n in muscles], float))
        names = list(RATES)
        self.region = np.array([names.index(r) for r in regions(m)])
        self.hands = contact_ids(m)
        hand_bodies = {m.body(n + s).id for n in ("hand", "proximal_row") for s in ("_r", "_l")}  # dłoń z kośćmi nadgarstka
        self.body_geoms = np.array([g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                                    and int(m.geom_bodyid[g]) not in hand_bodies])
        forearm = {m.body(n + s).id for n in ("radius", "ulna") for s in ("_r", "_l")}
        self.slack = np.array([FOREARM_SLACK if int(m.geom_bodyid[g]) in forearm else 0.0 for g in self.body_geoms])
        dependent = {int(m.eq_obj1id[i]) for i in range(m.neq) if m.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT}
        self.assisted = np.array([j for j in range(m.njnt) if j not in dependent
                                  and not m.joint(j).name.startswith(("pelvis", "flexion_"))])
        m.qpos_spring[m.jnt_qposadr[self.assisted]] = self.pose[m.jnt_qposadr[self.assisted]]
        self.stiffness, self.damping = m.jnt_stiffness.copy(), m.dof_damping.copy()
        self.set_assist(assist)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.group.max() + 1,), np.float32)
        self._reset_data(0.0, np.zeros(len(RATES)))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, self._obs().shape, np.float32)

    def set_stage(self, index):
        assist, self.max_weak = STAGES[index]
        self.set_assist(assist)

    def set_assist(self, value):
        m, j = self.model, self.assisted
        self.assist = float(value)
        m.jnt_stiffness[:], m.dof_damping[:] = self.stiffness, self.damping
        m.jnt_stiffness[j] += self.assist * ASSIST_STIFFNESS
        m.dof_damping[m.jnt_dofadr[j]] += self.assist * ASSIST_DAMPING

    def _reset_data(self, noise, weak):
        m, d = self.model, self.data
        self.weak = np.asarray(weak, float)
        self.fatigue.reset(self.weak[self.region])
        self.base = np.clip(self.stance_act / (1 - self.fatigue.mf), 0, 1)
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.pose
        if noise:
            d.qvel[:] = self.np_random.normal(0, noise, m.nv)
        d.act[:] = self.base
        mujoco.mj_forward(m, d)
        self.support = d.geom_xpos[self.hands][:, :2].mean(0)
        self.length = d.actuator_length.copy()
        self.target = self._offset()
        self.steps = 0

    def _offset(self):
        """Środek ciężkości względem dłoni w stronę palców [m]."""
        d = self.data
        return float(d.subtree_com[self.model.body("pelvis").id][0] - d.body("hand_r").xpos[0])

    def balance(self):
        m, d = self.model, self.data
        jcom = np.zeros((3, m.nv))
        mujoco.mj_jacSubtreeCom(m, d, jcom, m.body("pelvis").id)
        u = BALANCE_KP * (self._offset() - self.target) + BALANCE_KD * float(jcom[0] @ d.qvel)
        return self.sway * u / np.maximum(1 - self.fatigue.mf, 0.05)  # zmęczony mięsień trzeba napiąć mocniej

    def lowest(self):
        """Najniższy punkt ciała poza dłońmi [m]. Prostopadłościan wokół kości tylko odsiewa dalekie; dla bliskich
        liczą się wierzchołki siatki (sam prostopadłościan dawał fałszywy "dotyk" przedramieniem, ok. 1 cm za wcześnie)."""
        m, d, g = self.model, self.data, self.body_geoms
        rotation = d.geom_xmat[g].reshape(-1, 3, 3)
        box = m.geom_aabb[g]
        center = d.geom_xpos[g, 2] + np.einsum("ij,ij->i", rotation[:, 2], box[:, :3])
        low = center - np.einsum("ij,ij->i", np.abs(rotation[:, 2]), box[:, 3:])
        for i in np.flatnonzero(low + self.slack < FLOOR_GAP):
            mesh = m.geom_dataid[g[i]]
            first, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
            low[i] = d.geom_xpos[g[i], 2] + float((m.mesh_vert[first:first + count] @ rotation[i][2]).min())
        return float((low + self.slack).min())

    def posture(self):
        d = self.data
        pelvis, head = d.body("pelvis").xpos, d.body("head_neck").xpos
        right, left = d.body("calcn_r").xpos, d.body("calcn_l").xpos

        def tilt(v):
            return float(np.degrees(np.arccos(np.clip(v[2] / np.linalg.norm(v), -1, 1))))

        def angle(name):
            return float(np.degrees(d.qpos[self.model.joint(name).qposadr[0]]))

        return {"trunk": tilt(pelvis - head), "legs": tilt((right + left) / 2 - pelvis),
                "apart": float(np.linalg.norm(right - left)),
                "knee": max(angle("knee_angle_r"), angle("knee_angle_l")),
                "elbow": max(angle("elbow_flexion_r"), angle("elbow_flexion_l"))}

    def _obs(self):
        d, m = self.data, self.model
        pelvis = m.body("pelvis").id
        com = d.subtree_com[pelvis]
        jcom = np.zeros((3, m.nv))
        mujoco.mj_jacSubtreeCom(m, d, jcom, pelvis)
        activation = np.bincount(self.group, d.act) / self.count
        gaps = d.geom_xpos[self.hands][:, 2] - RADIUS
        lines = [d.body(a).xpos - d.body(b).xpos for a, b in (("pelvis", "head_neck"), ("calcn_r", "pelvis"), ("calcn_l", "pelvis"))]
        return np.concatenate([d.qpos, d.qvel * 0.1, activation, 10 * (com[:2] - self.support), jcom[:2] @ d.qvel * 3,
                               100 * gaps, *lines, self.weak, [self.assist]]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_data(0.03, self.np_random.uniform(0, self.max_weak, len(RATES)))
        return self._obs(), {}

    def step(self, action):
        d = self.data
        u = np.clip(action, -1, 1)[self.group]
        command = self.base + np.where(u > 0, u * (1 - self.base), u * self.base) + self.balance()
        for _ in range(self.frame_skip):
            reflex = (REFLEX_LENGTH * (d.actuator_length - self.length) + REFLEX_SPEED * d.actuator_velocity) / self.width
            d.ctrl[:] = np.clip(command + reflex, 0, 1)
            mujoco.mj_step(self.model, d)
        if self.live_fatigue:
            self.fatigue.step(d.act, self.frame_skip * self.model.opt.timestep)
            used = [self.stance_act * (self.region == i) for i in range(len(RATES))]  # okolica: głównie pracujące mięśnie
            self.weak = np.array([float(a @ self.fatigue.mf / max(a.sum(), 1e-9)) for a in used])
            self.base = np.clip(self.stance_act / (1 - self.fatigue.mf), 0, 1)
        mujoco.mj_forward(self.model, d)
        self.steps += 1
        p = self.posture()
        unstable = (not np.isfinite(d.qpos).all() or any(w.number for w in d.warning)
                    or float(np.abs(d.qvel).max()) > MAX_SPEED)
        reason = ("fizyka" if unstable else
                  "dotyk" if self.lowest() < FLOOR_GAP else
                  "pochylenie" if max(p["trunk"], p["legs"]) > MAX_TILT else
                  "dłonie" if d.geom_xpos[self.hands][:, 2].min() > RADIUS + 0.03 else
                  "nogi" if p["apart"] > MAX_APART or p["knee"] > MAX_KNEE else "")
        # zawsze dodatnia, więc im dłużej stoi, tym lepiej; najwięcej za pion jak świeca
        upright = 1 - min((p["trunk"] + p["legs"]) / 2, MAX_TILT) / MAX_TILT
        together = max(0.0, 1 - max(p["apart"] - 0.15, 0) / 0.2) * max(0.0, 1 - p["knee"] / MAX_KNEE)
        straight_arms = max(0.0, 1 - p["elbow"] / 45)
        reward = 0.3 + 0.5 * upright ** 2 + 0.1 * together + 0.1 * straight_arms - 0.1 * float(np.square(d.act).mean())
        done = bool(reason)
        cut = not done and self.steps >= self.steps_max
        info = dict(p, is_success=cut, progress=self.steps / self.steps_max, reason=reason, stood=self.steps / 50)
        return self._obs(), 0.0 if done else reward, done, cut, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 960, 540)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [self.support[0], 0, 1.0]
        camera.distance, camera.elevation, camera.azimuth = 3.4, -6, 110
        option = mujoco.MjvOption()
        option.tendongroup[:] = 1
        self._renderer.update_scene(self.data, camera, option)
        self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0  # odbicie wyglądało jak zapadnięcie
        return self._renderer.render()


gym.register("GymSimHandstand-v0", entry_point=HandstandEnv)
