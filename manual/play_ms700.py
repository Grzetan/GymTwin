#!/usr/bin/env python3
"""To samo co play.py, ale na modelu MS-Human-700 (700 mięśni). Tylko do ręcznych prób i porównania.

Ciało przeskalowane do 183 cm / 92 kg. Siły NIE są skalibrowane: te same mnożniki co w naszym modelu.
Dłoń jest sztywna (brak stawów palców), drążek siedzi w jej haku, trzymany więzami jak w play.py.
Użycie: .venv/bin/python manual/play_ms700.py            # okno
        .venv/bin/python manual/play_ms700.py --check    # bez okna: zwis, klawisze, zestawy M i K
"""
import argparse
import re
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "manual"), str(ROOT / "scripts")]
import play
from get_ms700 import download
from gym_sim.body import HEIGHT, scale_lengths, scale_mass
from gym_sim.chinup_env import BAR, BAR_TOP, GRIP, MUSCLE_GROUPS, OTHER_STRENGTH

MODEL_HEIGHT = 1.729  # z siatek kości w pozie zerowej
ARM = ("elv_angle", "shoulder_elv", "shoulder_rot", "elbow_flexion", "pro_sup", "deviation", "flexion")
# punkty w pozie zerowej (świat, prawa ręka), przeliczane potem do układu dłoni
CHIN_WORLD = np.array([0.03, 0.0, 1.522])
HOOK = {"srodek": (0.015, -0.178, 0.785), "klykcie": (0.017, -0.212, 0.779),
        "palec": (0.029, -0.165, 0.758), "opuszek": (0.032, -0.146, 0.770),
        "maly": (-0.009, -0.199, 0.787), "wskazujacy": (0.034, -0.210, 0.780)}

# nazwy mięśni, które w MS-700 są inne niż w naszym modelu; reszta klawiszy bez zmian
RENAMED = {"2": ("LD",), "H": ("FDSL", "FDSR", "FDSM", "FDSI", "FDPL", "FDPR", "FDPM", "FDPI", "FPL"),
           "J": ("EDCL", "EDCR", "EDCM", "EDCI", "EDM", "EIP", "EPL", "EPB"),
           "C": ("Ps", "IL", "LTpT", "LTpL", "QL", "MF"), "V": ("iliacus", "Ps")}
EXTRA = [("L", "czworoboczny", ("trap",)), (";", "dzwigacz lopatki", ("levator_scap",)), ("'", "zebaty przedni", ("SerrAnt",))]
CONTROLS = [(k, label, RENAMED.get(k, tokens)) for k, label, tokens in play.CONTROLS] + EXTRA
PRESETS = [
    ("M", "WSZYSTKIE miesnie", None),
    ("K", "ciagniecie jak w play.py (klawisze 1-6)",
     ("BIClong", "BICshort", "BRA", "BRD", "LD", "TMAJ", "DELT3")),
]


def base_name(name):
    return re.sub(r"_[rlRL]$", "", name)


def matches(name, token):
    base = base_name(name)
    return base == token or (base.startswith(token) and base[len(token)] in "0123456789_")


def actuator_ids(model, tokens):
    ids = [i for i in range(model.nu) if any(matches(model.actuator(i).name, t) for t in tokens)]
    missing = [t for t in tokens if not any(matches(model.actuator(i).name, t) for i in ids)]
    if missing:
        raise RuntimeError(f"brak mięśni: {missing}")
    return np.array(ids, int)


def build_keymap(model):
    keys = {}
    for key, label, tokens in CONTROLS + PRESETS:
        ids = np.arange(model.nu) if tokens is None else actuator_ids(model, tokens)
        keys[ord(key)] = {"key": key, "label": label, "ids": ids}
    return keys


def couplings(model, data):
    """Ustawia stawy sprzężone (łopatka, obojczyk) za stawami, od których zależą."""
    for i in range(model.neq):
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and model.eq_obj2id[i] >= 0:
            a, b = model.eq_obj1id[i], model.eq_obj2id[i]
            x = data.qpos[model.jnt_qposadr[b]] - model.qpos0[model.jnt_qposadr[b]]
            data.qpos[model.jnt_qposadr[a]] = model.qpos0[model.jnt_qposadr[a]] + np.polyval(model.eq_data[i][:5][::-1], x)


def local_points(model, data, body, points):
    b = data.body(body)
    return {k: b.xmat.reshape(3, 3).T @ (np.array(v) - b.xpos) for k, v in points.items()}


def build_model(xml, knee_kg=1.0, strength=1.0):
    size = HEIGHT / MODEL_HEIGHT
    # punkty dłoni i brody odczytane z nieprzeskalowanego modelu, w układach ciał
    raw = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(raw)
    mujoco.mj_forward(raw, d)
    chin = local_points(raw, d, "head_neck", {"c": CHIN_WORLD})["c"] * size
    hands = {}
    for hand, mirror in (("hand_r", 1), ("hand_l", -1)):
        pts = {k: np.array(v) * [1, mirror, 1] for k, v in HOOK.items()}
        hands[hand] = {k: v * size for k, v in local_points(raw, d, hand, pts).items()}

    spec = mujoco.MjSpec.from_file(str(xml))
    scale_lengths(spec, size, "pelvis")
    bar = spec.worldbody.add_body(name="HighBar", pos=BAR)
    bar.add_geom(name="bar", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[BAR_TOP - BAR[2], 0.6, 0],
                 quat=[0.7071068, 0.7071068, 0, 0], contype=0, conaffinity=0, rgba=[0.5, 0.5, 0.55, 1])
    for tibia in ("tibia_r", "tibia_l"):
        if knee_kg > 0:
            weight = spec.body(tibia).add_body(name=f"load_{tibia}", pos=[0.06 * size, 0, 0])
            weight.add_geom(name=f"weight_{tibia}", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                            size=[0.045 * knee_kg ** (1 / 4), 0, 0], mass=knee_kg / 2, contype=0, conaffinity=0,
                            rgba=[0.1, 0.3, 0.9, 1])
    for hand in ("hand_r", "hand_l"):
        for point in (0, 1):
            spec.add_equality(name=f"grip_{hand}_{point}", type=mujoco.mjtEq.mjEQ_CONNECT,
                              objtype=mujoco.mjtObj.mjOBJ_BODY, name1=hand, name2="HighBar", active=False)
    spec.body("head_neck").add_site(name="chin", pos=chin, size=[0.012, 0, 0], rgba=[1, 0.1, 0.1, 1])
    model = spec.compile()
    scale_mass(model, root_name="pelvis")

    for name in ARM:  # sztywne limity rąk, jak w naszym modelu
        for side in ("_r", "_l"):
            j = model.joint(name + side).id
            model.jnt_solref[j] = 0.005, 1
            model.jnt_solimp[j][:3] = 0.99, 0.999, 0.01
    factors = np.full(model.nu, OTHER_STRENGTH * strength)
    for muscles, factor in MUSCLE_GROUPS.values():  # nasze grupy przełożone na nazwy MS-700
        names = [m for n in muscles for m in (("LD",) if n.startswith("LAT") else (n,))]
        factors[actuator_ids(model, names)] = factor * strength
    model.actuator_gainprm[:, 2] *= factors
    model.actuator_biasprm[:, 2] *= factors
    return model, hands


def solve_hang(model, hands):
    """Zwis nadchwytem: kłykcie za drążkiem, palce górą na przód, środek ciężkości pod drążkiem."""
    data = mujoco.MjData(model)
    ids = [(model.joint(n + "_r").id, model.joint(n + "_l").id) for n in ARM]
    lo = np.array([model.jnt_range[r][0] for r, _ in ids])
    hi = np.array([model.jnt_range[r][1] for r, _ in ids])
    elbow = ARM.index("elbow_flexion")
    slide = [model.jnt_qposadr[model.joint(n).id] for n in ("pelvis_tx", "pelvis_ty", "pelvis_tilt")]

    def place(v):
        data.qpos[:] = model.qpos0
        data.qpos[slide] = v[:3]
        for value, pair in zip(v[3:], ids):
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
            grip = BAR + [0, sign * GRIP, 0]
            res += list(20 * (world(hand, "srodek") - grip))
            res += list(8 * (world(hand, "klykcie") - grip - [-0.035, 0, 0.006]))
            res += list(8 * (world(hand, "opuszek") - grip - [0.033, 0, 0.012]))
            # palec wskazujący po wewnętrznej stronie (nadchwyt)
            res += list(8 * (world(hand, "wskazujacy") - world(hand, "maly") - [0, -sign * 0.045, 0]))
        res.append(3 * (v[3 + elbow] - 0.05))
        com = data.subtree_com[model.body("pelvis").id]
        res += [10 * (com[0] - BAR[0]), 10 * com[1]]
        res.append(0.3 * v[2])
        res += list(0.03 * v[3:])
        return np.array(res)

    start = np.zeros(3)
    lb = np.r_[-1.0, -0.5, -0.6, lo]
    ub = np.r_[1.0, 1.5, 0.6, hi]
    rng = np.random.default_rng(0)
    best = None
    for _ in range(20):
        first = np.r_[start, rng.uniform(lo, hi)]
        first[:2] = 0.3, 0.3
        sol = least_squares(residual, np.clip(first, lb, ub), bounds=(lb, ub), max_nfev=150)
        if best is None or sol.cost < best.cost:
            best = sol
    place(best.x)
    return data, best.cost


class Env:
    """Tyle interfejsu ChinUpEnv, ile potrzebuje okno z play.py."""

    def __init__(self, knee_kg=1.0, strength=1.0):
        self.model, hands = build_model(download(), knee_kg, strength)
        model = self.model
        data, self.fit_cost = solve_hang(model, hands)
        for hand, sign in (("hand_r", -1), ("hand_l", 1)):
            body, bar = data.body(hand), model.body("HighBar").id
            for point, offset in ((0, -0.03), (1, 0.03)):
                i = model.equality(f"grip_{hand}_{point}").id
                target = BAR + [0, sign * GRIP + offset, 0]
                model.eq_data[i][:6] = np.r_[body.xmat.reshape(3, 3).T @ (target - body.xpos), target - data.xpos[bar]]
                model.eq_solref[i] = 0.004, 1
                model.eq_solimp[i][:3] = 0.99, 0.999, 0.001
                data.eq_active[i] = 1
                model.eq_active0[i] = 1
        arm = [model.joint(n + s).id for n in ARM for s in ("_r", "_l")]
        stiffness, spring = model.jnt_stiffness.copy(), model.qpos_spring.copy()
        model.jnt_stiffness[arm] = 500
        model.qpos_spring[model.jnt_qposadr[arm]] = data.qpos[model.jnt_qposadr[arm]]
        for step in range(2000):
            mujoco.mj_step(model, data)
            if step % 50 == 49 and step < 1800:
                data.qvel[:] = 0
        model.jnt_stiffness[:], model.qpos_spring[:] = stiffness, spring
        self.hang_qpos = data.qpos.copy()
        self.data = data
        self._reset_data()
        self.hang_chin_z = float(self.chin()[2])

    def _reset_data(self, noise=0.0):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.hang_qpos
        mujoco.mj_forward(self.model, self.data)

    def chin(self):
        return self.data.site("chin").xpos

    def tilt(self):
        """Odchylenie od pionu w stopniach: tułów (miednica -> głowa) i nogi (miednica -> kostki)."""
        d = self.data
        trunk = d.body("head_neck").xpos - d.body("pelvis").xpos
        legs = (d.body("calcn_r").xpos + d.body("calcn_l").xpos) / 2 - d.body("pelvis").xpos
        angle = lambda v, up: float(np.degrees(np.arccos(np.clip(up * v[2] / np.linalg.norm(v), -1, 1))))
        return angle(trunk, 1), angle(legs, -1)


def run_check(env, keymap, picture):
    model, data = env.model, env.data
    print(f"dopasowanie chwytu (mniej = lepiej): {env.fit_cost:.4f}, broda w zwisie {env.hang_chin_z:.3f} m, "
          f"mięśni {model.nu}, masa {model.body_mass.sum():.1f} kg")
    frames = []
    renderer = mujoco.Renderer(model, 640, 480) if picture else None

    def shot(distance=3.6, lookat=(0.3, 0, 1.5), azimuth=90):
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, distance, azimuth, -5
        renderer.update_scene(data, cam)
        frames.append(renderer.render())

    play.reset_hang(env)
    if picture:
        shot()
        shot(azimuth=180)
        shot(0.7, (BAR[0], -GRIP, BAR[2] - 0.03), 90)
    for label, active in (("bez mięśni", {}), ("M", {ord("M"): True}), ("K", {ord("K"): True})):
        play.reset_hang(env)
        highest = env.hang_chin_z
        for _ in range(1500):
            play.apply_ctrl(data, keymap, active)
            mujoco.mj_step(model, data)
            if play.unstable(data):
                print(f"{label}: fizyka się rozsypała")
                break
            highest = max(highest, float(env.chin()[2]))
        q = lambda n: np.degrees(data.qpos[model.jnt_qposadr[model.joint(n + '_r').id]])
        trunk, legs = env.tilt()
        print(f"{label}: po 3 s broda {100 * (env.chin()[2] - BAR_TOP):+.0f} cm (najwyżej {100 * (highest - BAR_TOP):+.0f}), "
              f"tułów {trunk:.0f}°, łokieć {q('elbow_flexion'):.0f}°, rotacja barku {q('shoulder_rot'):.0f}°, "
              f"uniesienie {q('shoulder_elv'):.0f}°")
        if picture:
            shot()
    if picture:
        import imageio.v3 as iio
        iio.imwrite(picture, np.hstack(frames))


def main():
    parser = argparse.ArgumentParser(description="Ręczne sterowanie MS-Human-700 w zwisie na drążku")
    parser.add_argument("--knee-kg", type=float, default=1.0)
    parser.add_argument("--strength", type=float, default=1.0, help="dodatkowy mnożnik siły wszystkich mięśni")
    parser.add_argument("--check", action="store_true", help="test bez okna")
    parser.add_argument("--picture", help="z --check: zapisz obrazek")
    args = parser.parse_args()
    print("Układam zwis...", flush=True)
    env = Env(args.knee_kg, args.strength)
    keymap = build_keymap(env.model)
    if args.check:
        run_check(env, keymap, args.picture)
    else:
        play.print_help(PRESETS + CONTROLS)
        play.run_viewer(env, keymap)


if __name__ == "__main__":
    main()
