"""Model ciała MS-Human-700 (700 mięśni, BAAI, Apache-2.0): pobieranie, skalowanie, drążek i zwis.

Pobierane są tylko pliki XML i siatki (bez kodu), z przypiętej wersji, do external/ms-human-700.
"""
import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from gym_sim.body import HEIGHT, MODEL_HEIGHT, scale_lengths, scale_mass

REPO, SHA = "BAAI/MS-Human-700", "58e19b7ffa8ad9cef4b90698596e2c761193a7ff"
OUT = (Path(__file__).resolve().parents[1] / "external" / "ms-human-700").resolve()
PREFIX = "msgym/MS-Human-700/"
XML = OUT / PREFIX / "MS-Human-700.xml"

BAR = np.array([0.35, 0.0, 2.3])
BAR_TOP = BAR[2] + 0.02  # promień drążka 2 cm
GRIP = 0.325             # połowa rozstawu dłoni [m]
# Czas narastania pobudzenia mięśni [s]. W modelu było 10 ms (pełna siła po ok. 0,03 s). 100 ms daje ok. 0,33 s do 90%:
# to nie fizjologia włókna, tylko przybliżenie wolniejszego rozwijania siły przez człowieka (2026-12-28).
ACTIVATION_TIME = 0.1
ARM = ("elv_angle", "shoulder_elv", "shoulder_rot", "elbow_flexion", "pro_sup", "deviation", "flexion")
# punkty w pozie zerowej oryginalnego modelu (świat; dłonie: prawa), przeliczane do układów ciał
CHIN_WORLD = np.array([0.03, 0.0, 1.522])
HOOK = {"srodek": (0.015, -0.178, 0.785), "klykcie": (0.017, -0.212, 0.779),
        "palec": (0.029, -0.165, 0.758), "opuszek": (0.032, -0.146, 0.770),
        "maly": (-0.009, -0.199, 0.787), "wskazujacy": (0.034, -0.210, 0.780)}

# Siła kalibrowana osobno dla każdej grupy, z osobnego testu (calibration/README.md): (mięśnie, mnożnik).
# Mięśnie spoza grup dostają średnią z mnożników grup (ustalenie właściciela).
MUSCLE_GROUPS = {
    "zginacze_lokcia": (("BIClong", "BICshort", "BRA", "BRD"), 1.91),  # curl na modlitewniku 35 kg x8
    "plecy": (("LD", "TMAJ", "PECM2", "PECM3", "TRIlong", "DELT2", "DELT3", "INFSP", "TMIN"), 1.72),  # pullover 40 kg x6
}
# Wyłączone (decyzja właściciela 2026-12-28): mięsień zębaty w tym modelu przez sprzężoną łopatkę ściąga ramię w dół
# (80-100 Nm na stronę), a u człowieka pomaga je unosić.
DISABLED = ("SerrAnt",)
# Nogi nieruchome, proste (decyzja właściciela 2026-12-28): stawy trzymane więzami w 0°, mięśnie samych nóg wyłączone.


def _lock_legs(spec, model_xml):
    """Więzy na stawach nóg (biodra, kolana, stopy). Stawy zależne od innych (np. przesuw kolana) idą za nimi."""
    raw = mujoco.MjModel.from_xml_path(str(model_xml))
    dependent = {raw.eq_obj1id[i] for i in range(raw.neq) if raw.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT}
    for j in range(raw.njnt):
        if j not in dependent and _in_leg(raw, raw.jnt_bodyid[j]):
            name = raw.joint(j).name
            spec.add_equality(name=f"lock_{name}", type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT,
                              name1=name, data=np.r_[0.0, np.zeros(10)], solref=[0.004, 1],
                              solimp=[0.99, 0.999, 0.001, 0.5, 2])


def _in_leg(model, body):
    femurs = {model.body("femur_r").id, model.body("femur_l").id}
    while body:
        if body in femurs:
            return True
        body = model.body_parentid[body]
    return False


def _leg_muscles(model):
    """Mięśnie, których cały przebieg jest na miednicy i nogach (lędźwiowy sięga kręgosłupa, więc zostaje)."""
    pelvis = model.body("pelvis").id
    ids = []
    for i in range(model.nu):
        t = model.actuator_trnid[i, 0]
        path = range(model.tendon_adr[t], model.tendon_adr[t] + model.tendon_num[t])
        bodies = [model.site_bodyid[model.wrap_objid[w]] for w in path if model.wrap_type[w] == mujoco.mjtWrap.mjWRAP_SITE]
        if any(_in_leg(model, b) for b in bodies) and all(b == pelvis or _in_leg(model, b) for b in bodies):
            ids.append(i)
    return np.array(ids, int)


def other_strength():
    return float(np.mean([factor for _, factor in MUSCLE_GROUPS.values()]))


def _get(name):
    path = (OUT / name).resolve()
    assert path.is_relative_to(OUT)
    if path.exists():
        return
    url = f"https://huggingface.co/{REPO}/resolve/{SHA}/{urllib.parse.quote(name)}"
    data = urllib.request.urlopen(url, timeout=60).read()
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    part.replace(path)


def download():
    done = OUT / ".complete"
    if done.exists():
        return XML
    print("Pobieram MS-Human-700 (raz, ok. 25 MB)...", flush=True)
    info = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{SHA}", timeout=30).read())
    names = [s["rfilename"] for s in info["siblings"]
             if s["rfilename"].startswith(PREFIX) and s["rfilename"].lower().endswith((".xml", ".stl", ".obj", ".msh", ".png"))]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(_get, names))
    done.touch()
    return XML


def muscle_ids(model, tokens, sides=("_r", "_l")):
    """Aktuatory o podanych nazwach (token = cała nazwa albo początek przed numerem lub _), po wybranych stronach."""
    ids = []
    for token in tokens:
        found = []
        for i in range(model.nu):
            name = model.actuator(i).name
            side = name[-2:].lower() if re.search(r"_[rlRL]$", name) else "_r"
            base = re.sub(r"_[rlRL]$", "", name)
            if side in sides and (base == token or (base.startswith(token) and base[len(token)] in "0123456789_")):
                found.append(i)
        if not found:
            raise RuntimeError(f"brak mięśni: {token}")
        ids += found
    return np.array(sorted(set(ids)), int)


def scale_strength(model, ids, factor):
    model.actuator_gainprm[ids, 2] *= factor
    model.actuator_biasprm[ids, 2] *= factor


def _local_points(data, body, points):
    b = data.body(body)
    return {k: b.xmat.reshape(3, 3).T @ (np.array(v) - b.xpos) for k, v in points.items()}


def load_spec():
    """(spec przeskalowany do wzrostu właściciela, punkt brody w układzie głowy, punkty dłoni, skala)."""
    xml = download()
    size = HEIGHT / MODEL_HEIGHT
    raw = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(raw)
    mujoco.mj_forward(raw, d)
    chin = _local_points(d, "head_neck", {"c": CHIN_WORLD})["c"] * size
    hands = {}
    for hand, mirror in (("hand_r", 1), ("hand_l", -1)):
        points = {k: np.array(v) * [1, mirror, 1] for k, v in HOOK.items()}
        hands[hand] = {k: v * size for k, v in _local_points(d, hand, points).items()}
    spec = mujoco.MjSpec.from_file(str(xml))
    scale_lengths(spec, size)
    return spec, chin, hands, size


def add_load(spec, kg, points):
    """Ciężar po połowie na każdą goleń, w podanych punktach (układ goleni). Niewidoczne kule, żeby nie zasłaniały."""
    for tibia, pos in zip(("tibia_r", "tibia_l"), points):
        if kg > 0:
            weight = spec.body(tibia).add_body(name=f"load_{tibia}", pos=pos)
            weight.add_geom(name=f"weight_{tibia}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0],
                            mass=kg / 2, contype=0, conaffinity=0, rgba=[0, 0, 0, 0])


def add_grips(spec, bar):
    """Po dwa zaczepy dłoni do przyrządu (ustawiane później, patrz attach_hands)."""
    for hand in ("hand_r", "hand_l"):
        for point in (0, 1):
            spec.add_equality(name=f"grip_{hand}_{point}", type=mujoco.mjtEq.mjEQ_CONNECT,
                              objtype=mujoco.mjtObj.mjOBJ_BODY, name1=hand, name2=bar, active=False)


def finish_model(spec, strength=None, lock_legs=True):
    """Wspólne dla ćwiczeń: nogi (domyślnie nieruchome), skalowanie masy, sztywne limity rąk, siła i narastanie."""
    if lock_legs:
        _lock_legs(spec, XML)
    model = spec.compile()
    scale_mass(model)
    for name in ARM:  # sztywne limity stawów ręki
        for side in ("_r", "_l"):
            j = model.joint(name + side).id
            model.jnt_solref[j] = 0.005, 1
            model.jnt_solimp[j][:3] = 0.99, 0.999, 0.01
    factors = np.full(model.nu, other_strength() if strength is None else strength)
    for muscles, factor in MUSCLE_GROUPS.values():
        factors[muscle_ids(model, muscles)] = factor
    factors[muscle_ids(model, DISABLED)] = 0.0
    if lock_legs:
        factors[_leg_muscles(model)] = 0.0
    scale_strength(model, slice(None), factors)
    model.actuator_dynprm[:, 0] = ACTIVATION_TIME
    return model


def build_model(knee_kg=1.0, strength=None):
    """Ciało 183 cm / 92 kg, drążek, ciężar przy kolanach. strength: mnożnik mięśni spoza skalibrowanych grup."""
    spec, chin, hands, size = load_spec()
    bar = spec.worldbody.add_body(name="HighBar", pos=BAR)
    bar.add_geom(name="bar", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[BAR_TOP - BAR[2], 0.6, 0],
                 quat=[0.7071068, 0.7071068, 0, 0], contype=0, conaffinity=0, rgba=[0.5, 0.5, 0.55, 1])
    add_load(spec, knee_kg, [[0.06 * size, 0, 0]] * 2)
    add_grips(spec, "HighBar")
    if knee_kg > 0:
        _add_plate(spec, knee_kg)
    spec.body("head_neck").add_site(name="chin", pos=chin, size=[0.012, 0, 0], rgba=[1, 0.1, 0.1, 1])
    return finish_model(spec, strength), hands


def _add_plate(spec, kg):
    """Wygląd ciężaru: jeden talerz przed kolanami. Masę niosą niewidoczne kule po połowie na każdej nodze
    (talerz sam nic nie waży); jest przymocowany do prawej goleni, a przy lewa = prawa nogi idą razem."""
    raw = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(raw)
    mujoco.mj_forward(raw, data)
    size = HEIGHT / MODEL_HEIGHT
    knee = data.body("tibia_r")
    rotation = knee.xmat.reshape(3, 3)
    radius = min(0.085 + 0.02 * np.sqrt(kg), 0.225)  # 1 kg: 21 cm średnicy, 40 kg: 42 cm
    center = knee.xpos * size * [1, 0, 1] + [0.11, 0, -0.04]  # w linii środka ciała, tuż przed kolanami
    local = rotation.T @ (center - knee.xpos * size)
    axis = rotation.T @ np.array([1.0, 0, 0])  # talerz płaską stroną do przodu
    for name, r, half, color in (("plate", radius, 0.018, [0.08, 0.08, 0.09, 1]),
                                 ("plate_hub", radius * 0.3, 0.022, [0.55, 0.56, 0.6, 1]),
                                 ("plate_hole", radius * 0.13, 0.024, [0.02, 0.02, 0.02, 1])):
        spec.body("tibia_r").add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, half, 0], pos=local,
                                      zaxis=axis, mass=0, contype=0, conaffinity=0, rgba=color)


def couplings(model, data):
    """Ustawia stawy sprzężone (łopatka, obojczyk) za stawami, od których zależą."""
    for i in range(model.neq):
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and model.eq_obj2id[i] >= 0:
            a, b = model.eq_obj1id[i], model.eq_obj2id[i]
            x = data.qpos[model.jnt_qposadr[b]] - model.qpos0[model.jnt_qposadr[b]]
            data.qpos[model.jnt_qposadr[a]] = model.qpos0[model.jnt_qposadr[a]] + np.polyval(model.eq_data[i][:5][::-1], x)


def _solve_grip_pose(model, hands):
    """Zwis nadchwytem: kłykcie za drążkiem, palce górą na przód, środek ciężkości pod drążkiem."""
    data = mujoco.MjData(model)
    ids = [(model.joint(n + "_r").id, model.joint(n + "_l").id) for n in ARM]
    lo = np.array([model.jnt_range[r][0] for r, _ in ids])
    hi = np.array([model.jnt_range[r][1] for r, _ in ids])
    elbow = ARM.index("elbow_flexion")
    # nazwy z OpenSim: tx w przód, ty w górę
    root = [model.jnt_qposadr[model.joint(n).id] for n in ("pelvis_tx", "pelvis_ty", "pelvis_tilt")]

    def place(v):
        data.qpos[:] = model.qpos0
        data.qpos[root] = v[:3]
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

    lb, ub = np.r_[-1.0, -0.5, -0.6, lo], np.r_[1.0, 1.5, 0.6, hi]
    rng = np.random.default_rng(0)
    best = None
    for _ in range(20):
        first = np.r_[0.3, 0.3, 0.0, rng.uniform(lo, hi)]
        sol = least_squares(residual, np.clip(first, lb, ub), bounds=(lb, ub), max_nfev=150)
        if best is None or sol.cost < best.cost:
            best = sol
    place(best.x)
    return data


def _attach_hands(model, data):
    """Każda dłoń ma dwa punkty na osi drążka: nie może się zsunąć, ale może się obracać wokół drążka."""
    bar = model.body("HighBar").id
    for hand, sign in (("hand_r", -1), ("hand_l", 1)):
        body = data.body(hand)
        for point, offset in ((0, -0.03), (1, 0.03)):
            i = model.equality(f"grip_{hand}_{point}").id
            target = BAR + [0, sign * GRIP + offset, 0]
            model.eq_data[i][:6] = np.r_[body.xmat.reshape(3, 3).T @ (target - body.xpos), target - data.xpos[bar]]
            model.eq_solref[i] = 0.004, 1
            model.eq_solimp[i][:3] = 0.99, 0.999, 0.001
            data.eq_active[i] = 1
            model.eq_active0[i] = 1


def hang_state(model, hands):
    """Pełny zwis: poza z kinematyki, potem 4 s bezwładnego zwisu z wytłumieniem bujania. Ustawia zaczepy w model."""
    data = _solve_grip_pose(model, hands)
    _attach_hands(model, data)
    data.qvel[:] = 0
    data.ctrl[:] = 0
    arm = [model.joint(n + s).id for n in ARM for s in ("_r", "_l")]
    stiffness, spring = model.jnt_stiffness.copy(), model.qpos_spring.copy()
    model.jnt_stiffness[arm] = 500  # na czas układania sprężyny trzymają ręce w pozie chwytu
    model.qpos_spring[model.jnt_qposadr[arm]] = data.qpos[model.jnt_qposadr[arm]]
    for step in range(2000):
        mujoco.mj_step(model, data)
        if step % 50 == 49 and step < 1800:
            data.qvel[:] = 0
    model.jnt_stiffness[:], model.qpos_spring[:] = stiffness, spring
    return data.qpos.copy()
