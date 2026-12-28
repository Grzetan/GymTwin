#!/usr/bin/env python3
"""Kalibracja siły na izolacjach z wolnym ciężarem.

Każde ćwiczenie to ruch o jednym stopniu swobody (s od 0 do 1); reszta ciała jest zamrożona. Pobudzane są te
mięśnie z kalibrowanych grup, które w danym miejscu pomagają. Mnożnik to najmniejsza liczba, przy której szacowany
maks na 1 powtórzenie (Epley) da się utrzymać w każdym punkcie ruchu (bez rozpędu).

  modlitewnik -> zginacze łokcia
  pullover    -> plecy i tył barku
  focze wiosło -> tylko sprawdzian: model nie ma niezależnej łopatki, więc ten test żąda za dużo (patrz README)

python calibration/calibrate.py [--pictures runs/kalibracja]
"""
import argparse, sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import brentq, least_squares, linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym_sim.body import scale_mass
from gym_sim.ms700 import DISABLED, couplings, load_spec, muscle_ids, scale_strength

# Wyniki właściciela (2026-12-28), wszystkie RIR 0: (ciężar łącznie [kg], powtórzenia)
CURL = (35.0, 8)        # biceps curl na modlitewniku, sztanga
PULLOVER = (40.0, 6)    # pullover jednym hantlem trzymanym oburącz
ROW = (80.0, 6)         # focze wiosło szerokim chwytem, sztanga

FOREARM = 0.33                    # łokieć -> środek chwytu u właściciela [m]
PREACHER = 50.0                   # nachylenie ramienia do podłogi [st.]
CURL_TOP = 115.0                  # góra curla: zgięcie łokcia [st.] (założenie)
PULL_FROM, PULL_TO = 175.0, 90.0  # pullover: od ręki za głową (w poziomie) do pionu
PULL_ELBOW = 20.0                 # stałe ugięcie łokcia w pulloverze (założenie)
ROW_GRIP = 0.80                   # rozstaw dłoni w wiośle [m] (założenie)
ROW_GAP = 0.08                    # sztanga zatrzymuje się tyle przed klatką

GROUPS = {
    "zginacze_lokcia": ("BIClong", "BICshort", "BRA", "BRD"),
    "plecy": ("LD", "TMAJ", "PECM2", "PECM3", "TRIlong", "DELT2", "DELT3", "INFSP", "TMIN"),
}
HELPERS = ("trap",)  # pomaga w testach, ale nie jest z nich kalibrowany (dostaje średnią)
SIDES = ("_r", "_l")


def one_rep_max(kg, reps):
    return kg * (1 + reps / 30) if reps > 1 else kg


def build(load_per_hand, factors, other):
    """Model z ciężarem w każdej dłoni; factors: {grupa: mnożnik}, mięśnie spoza nich dostają `other`."""
    spec, _, hands, _ = load_spec()
    for side in SIDES:
        load = spec.body("hand" + side).add_body(name=f"load{side}", pos=hands["hand" + side]["srodek"])
        load.add_geom(name=f"load{side}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0],
                      mass=load_per_hand, contype=0, conaffinity=0, rgba=[0, 0, 0, 0])
    model = spec.compile()
    scale_mass(model)
    k = np.full(model.nu, other)
    for group, factor in factors.items():
        k[muscle_ids(model, GROUPS[group])] = factor
    k[muscle_ids(model, DISABLED)] = 0.0
    scale_strength(model, slice(None), k)
    return model


def joint(model, name, side="_r"):
    return model.joint(name + side).qposadr[0]


def set_arms(model, data, **angles):
    """Ustawia obie ręce tak samo (kąty w radianach)."""
    for side in SIDES:
        for name, value in angles.items():
            data.qpos[joint(model, name, side)] = value


def pronation(model, palm_up):
    """pro_sup, przy którym dłoń stojącego ludzika z łokciem w 90° jest w podchwycie albo nachwycie."""
    data = mujoco.MjData(model)
    thumb = next(g for g in range(model.ngeom) if model.geom(g).name == "hand_thumbdist")

    def thumb_out(angle):
        data.qpos[:] = model.qpos0
        data.qpos[joint(model, "elbow_flexion")] = np.radians(90)
        data.qpos[joint(model, "pro_sup")] = angle
        mujoco.mj_forward(model, data)
        return -data.geom_xpos[thumb][1]

    angles = np.linspace(*model.joint("pro_sup_r").range, 37)
    return (max if palm_up else min)(angles, key=thumb_out)


def lying(model, face_up):
    """pelvis_tilt kładący tułów poziomo, twarzą do góry albo do dołu."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    front = data.body("pelvis").xmat.reshape(3, 3).T @ [1, 0, 0]  # przód ciała w układzie miednicy
    for tilt in (np.pi / 2, -np.pi / 2):
        data.qpos[joint(model, "pelvis_tilt", "")] = tilt
        mujoco.mj_forward(model, data)
        if ((data.body("pelvis").xmat.reshape(3, 3) @ front)[2] > 0) == face_up:
            return tilt
    raise RuntimeError("nie umiem położyć ludzika")


class Exercise:
    """Ruch o jednym stopniu swobody: pose(s) daje pełne ustawienie ciała."""
    constrained = ()  # stawy, w których moment musi się zgadzać (poza kierunkiem ruchu)
    end = 1.0         # tyle drogi liczy się w teście

    def __init__(self, model):
        self.model, self.data = model, mujoco.MjData(model)
        tokens = [token for group in GROUPS.values() for token in group] + list(HELPERS)
        self.muscles = muscle_ids(model, tokens, sides=("_r",))
        self.mirror = muscle_ids(model, tokens, sides=("_l",))
        self.cache = {}

    def q(self, s):
        key = round(float(s), 4)
        if key not in self.cache:
            self.cache[key] = self.pose(key)
        return self.cache[key]

    def margin(self, s):
        """Zapas siły wzdłuż ruchu (dodatni = można iść dalej) i pobudzenia prawej strony, które go dają."""
        m, d = self.model, self.data
        low, high = max(s - 0.01, 0.0), min(s + 0.01, 1.0)
        direction = np.zeros(m.nv)
        mujoco.mj_differentiatePos(m, direction, high - low, self.q(low), self.q(high))
        d.qpos[:] = self.q(s)
        d.qvel[:] = 0

        def forces(activation):
            d.act[:] = 0
            d.act[self.muscles] = activation
            d.act[self.mirror] = activation
            d.ctrl[:] = d.act
            mujoco.mj_forward(m, d)
            return d.qfrc_actuator + d.qfrc_passive - d.qfrc_bias

        base = forces(0.0).copy()
        effect = np.array([forces(np.eye(len(self.muscles))[i]) - base for i in range(len(self.muscles))])
        pull = effect @ direction
        rows, need = [], []
        for name in self.constrained:
            dof = m.joint(name + "_r").dofadr[0]
            row = effect[:, dof]
            rows.append(row)
            need.append(np.clip(-base[dof], np.minimum(row, 0).sum(), np.maximum(row, 0).sum()))
        best = linprog(-pull, A_eq=np.array(rows) if rows else None, b_eq=need if rows else None,
                       bounds=[(0, 1)] * len(pull), method="highs")
        activation = best.x if best.success else np.zeros(len(pull))
        return float(base @ direction + pull @ activation), activation

    def weakest(self):
        return min((self.margin(s)[0], s) for s in np.linspace(0, self.end, 21))


class Preacher(Exercise):
    def __init__(self, model):
        super().__init__(model)
        self.supinated = pronation(model, palm_up=True)
        m, d = model, self.data

        def below_horizontal(flex):  # nachylenie ramienia (bark-łokieć) do podłogi
            d.qpos[:] = m.qpos0
            set_arms(m, d, elv_angle=np.radians(90), shoulder_elv=flex)
            couplings(m, d)
            mujoco.mj_kinematics(m, d)
            arm = d.body("ulna_r").xpos - d.body("humerus_r").xpos
            return np.degrees(np.arctan2(-arm[2], np.hypot(arm[0], arm[1])))

        self.flex = brentq(lambda f: below_horizontal(f) - PREACHER, np.radians(5), np.radians(85))

    def pose(self, s):
        m, d = self.model, self.data
        d.qpos[:] = m.qpos0
        set_arms(m, d, elv_angle=np.radians(90), shoulder_elv=self.flex,
                 pro_sup=self.supinated, elbow_flexion=np.radians(CURL_TOP * s))
        couplings(m, d)
        return d.qpos.copy()


class Pullover(Exercise):
    def __init__(self, model):
        super().__init__(model)
        self.tilt = lying(model, face_up=True)

    def pose(self, s):
        m, d = self.model, self.data
        d.qpos[:] = m.qpos0
        d.qpos[joint(m, "pelvis_tilt", "")] = self.tilt
        set_arms(m, d, elv_angle=np.radians(90), shoulder_elv=np.radians(PULL_FROM + (PULL_TO - PULL_FROM) * s),
                 elbow_flexion=np.radians(PULL_ELBOW))
        couplings(m, d)
        return d.qpos.copy()


class SealRow(Exercise):
    constrained = ("elbow_flexion",)  # przedramię pod sztangą: łokieć musi to utrzymać
    IK = ("elv_angle", "shoulder_elv", "shoulder_rot", "elbow_flexion")

    def __init__(self, model):
        super().__init__(model)
        self.tilt = lying(model, face_up=False)
        self.pronated = pronation(model, palm_up=False)
        _, _, hands, _ = load_spec()
        self.hook = hands["hand_r"]["srodek"]
        d = self.data
        d.qpos[:] = model.qpos0
        mujoco.mj_forward(model, d)
        self.shoulder = d.body("humerus_r").xpos.copy()  # w pozie stojącej: x = przód, z = w stronę głowy
        self.z = self.shoulder[2] - 0.10                 # sztanga pod dolną częścią klatki
        self.chest = self._chest_front()
        reach = np.linalg.norm(d.body("hand_r").xpos - self.shoulder)
        out = ROW_GRIP / 2 - abs(self.shoulder[1])
        start = self.shoulder[0] + np.sqrt(max(reach ** 2 - out ** 2 - 0.10 ** 2, 0.01)) * 0.99
        self.x = (start, self.chest + ROW_GAP)
        self.bounds = np.array([model.joint(n + "_r").range for n in self.IK]).T
        self.guess = np.radians([20.0, 90.0, 0.0, 20.0])
        for s in np.linspace(0, 1, 41):  # po kolei, żeby rozwiązanie zmieniało się płynnie
            self.q(s)
        # Test liczy drogę do chwili, gdy łokieć dochodzi do linii barku. Dalej człowiek ściąga łopatki, a w tym
        # modelu łopatka nie rusza się niezależnie od ramienia.
        def elbow_below_shoulder(x):  # leżąc na brzuchu: przód ciała (x) to dół
            self.pose(x)
            return self.data.body("ulna_r").xpos[0] - self.data.body("humerus_r").xpos[0]

        self.guess = np.radians([20.0, 90.0, 0.0, 20.0])
        for x in np.linspace(0, 0.4, 9):
            self.pose(x)
        self.end = brentq(elbow_below_shoulder, 0.4, 1.0, xtol=1e-3)
        self.guess = np.radians([20.0, 90.0, 0.0, 20.0])
        for x in np.linspace(0, 1, 41):
            self.q(x)

    def _chest_front(self):
        """Najdalej wysunięty do przodu punkt klatki piersiowej na wysokości sztangi (poza stojąca)."""
        m, d = self.model, self.data
        front = -1.0
        for g in range(m.ngeom):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh = m.geom_dataid[g]
            start = m.mesh_vertadr[mesh]
            v = m.mesh_vert[start:start + m.mesh_vertnum[mesh]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            near = (np.abs(v[:, 2] - self.z) < 0.08) & (np.abs(v[:, 1]) < 0.12)
            if near.any():
                front = max(front, v[near, 0].max())
        return front

    def pose(self, s):
        m, d = self.model, self.data
        target = np.array([self.x[0] + (self.x[1] - self.x[0]) * s, -ROW_GRIP / 2, self.z])

        def place(v):
            d.qpos[:] = m.qpos0
            set_arms(m, d, pro_sup=self.pronated, **dict(zip(self.IK, v)))
            couplings(m, d)
            mujoco.mj_kinematics(m, d)

        previous = self.guess.copy()

        def residual(v):
            place(v)
            hand = d.body("hand_r")
            grip = hand.xpos + hand.xmat.reshape(3, 3) @ self.hook
            forearm = hand.xpos - d.body("ulna_r").xpos
            forearm = forearm / np.linalg.norm(forearm)
            return np.r_[20 * (grip - target), 0.6 * (forearm - [1, 0, 0]), 0.05 * (v - previous)]

        lo, hi = self.bounds
        self.guess = least_squares(residual, np.clip(previous, lo, hi), bounds=(lo, hi), diff_step=1e-6).x
        place(self.guess)
        hand = d.body("hand_r")
        self.error = np.linalg.norm(hand.xpos + hand.xmat.reshape(3, 3) @ self.hook - target)
        qpos = d.qpos.copy()
        qpos[joint(m, "pelvis_tilt", "")] = self.tilt
        return qpos


def fit(exercise_class, group, total_kg, factors, other, low=0.2, high=8.0):
    """Najmniejszy mnożnik grupy, przy którym ciężar (łącznie total_kg) przechodzi cały ruch."""
    def lifts(k):
        return exercise_class(build(total_kg / 2, {**factors, group: k}, other)).weakest()[0] >= 0

    if lifts(low):
        return low, "za słaby test: wchodzi nawet przy najmniejszym mnożniku"
    if not lifts(high):
        return high, "nie wchodzi nawet przy największym mnożniku"
    for _ in range(9):
        middle = (low + high) / 2
        low, high = (low, middle) if lifts(middle) else (middle, high)
    return high, ""


CURL_TEST = ("zginacze_lokcia", Preacher, CURL, "modlitewnik")
PULL_TEST = ("plecy", Pullover, PULLOVER, "pullover")
ROW_TEST = ("plecy", SealRow, ROW, "focze wiosło")


def calibrate(rounds=3):
    """Mnożniki obu grup. Pozostałe mięśnie dostają ich średnią, więc testy wpływają na siebie: kilka rund."""
    factors = {"zginacze_lokcia": 2.0, "plecy": 2.0}
    for number in range(rounds):
        for group, exercise, (kg, reps), label in (CURL_TEST, PULL_TEST):
            other = float(np.mean(list(factors.values())))
            factors[group], note = fit(exercise, group, one_rep_max(kg, reps), factors, other)
            print(f"runda {number + 1}: {label}: x{factors[group]:.2f} {note}", flush=True)
    return factors


def capacity(exercise, factors, other):
    """Największy ciężar łącznie [kg], który przechodzi test przy zadanych mnożnikach."""
    low, high = 10.0, 250.0
    for _ in range(9):
        middle = (low + high) / 2
        ok = exercise(build(middle / 2, factors, other)).weakest()[0] >= 0
        low, high = (middle, high) if ok else (low, middle)
    return low


def draw(path, exercise, total_kg, title):
    """Trzy stop-klatki: początek, środek, koniec (widok z boku i pod kątem)."""
    from PIL import Image, ImageDraw, ImageFont
    model, data = exercise.model, mujoco.MjData(exercise.model)
    renderer = mujoco.Renderer(model, 440, 560)
    option = mujoco.MjvOption()
    option.tendongroup[:] = 1
    font = ImageFont.truetype("DejaVuSans.ttf", 24)
    rows = []
    for azimuth, elevation in ((90, -3), (135, -20)):
        images = []
        middle = (exercise.end, "łokieć przy barku") if isinstance(exercise, SealRow) else (0.5, "środek")
        for s, stage in ((0.0, "początek"), middle, (1.0, "koniec")):
            data.qpos[:] = exercise.q(s)
            activation = exercise.margin(s)[1]
            data.act[:] = 0
            data.act[exercise.muscles] = activation
            data.act[exercise.mirror] = activation
            mujoco.mj_forward(model, data)
            camera = mujoco.MjvCamera()
            chest, hand = data.body("thoracic1" if "thoracic1" in _names(model) else "head_neck").xpos, data.body("hand_r").xpos
            camera.lookat[:] = 0.55 * chest + 0.45 * np.array([hand[0], 0, hand[2]])
            camera.distance, camera.azimuth, camera.elevation = 2.4, azimuth, elevation
            renderer.update_scene(data, camera, option)
            _props(renderer.scene, data, exercise, total_kg)
            image = Image.fromarray(renderer.render())
            ImageDraw.Draw(image).text((10, 8), f"{title}: {stage}" if azimuth == 90 else stage, fill=(20, 20, 20), font=font)
            images.append(np.asarray(image))
        rows.append(np.hstack(images))
    Image.fromarray(np.vstack(rows)).save(path)


def _names(model):
    return {model.body(i).name for i in range(model.nbody)}


def _capsule(scene, a, b, radius, rgba):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CYLINDER, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                        np.array(rgba, np.float32))
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CYLINDER, radius, np.asarray(a, float), np.asarray(b, float))
    scene.ngeom += 1


def _props(scene, data, exercise, total_kg):
    """Sztanga albo hantel i oparcie (tylko do obrazka)."""
    left, right = data.geom("load_l").xpos.copy(), data.geom("load_r").xpos.copy()
    middle, axis = (left + right) / 2, (left - right) / np.linalg.norm(left - right)
    steel, plate, pad = [0.7, 0.7, 0.72, 1], [0.1, 0.1, 0.12, 0.3], [0.15, 0.25, 0.45, 1]  # talerze przezroczyste: widać ręce
    if isinstance(exercise, Pullover):
        up = np.array([0, 0, 1.0])
        _capsule(scene, middle - 0.14 * up, middle + 0.14 * up, 0.016, steel)
        for sign in (-1, 1):
            _capsule(scene, middle + sign * 0.10 * up, middle + sign * 0.18 * up, 0.10, plate)
    else:
        _capsule(scene, middle - 0.85 * axis, middle + 0.85 * axis, 0.014, steel)
        for sign in (-1, 1):
            _capsule(scene, middle + sign * 0.66 * axis, middle + sign * 0.74 * axis, 0.06 + total_kg * 0.0018, plate)
    chest = data.body("head_neck").xpos
    if isinstance(exercise, Preacher):
        shoulder, elbow = data.body("humerus_r").xpos, data.body("ulna_r").xpos
        along = (elbow - shoulder) / np.linalg.norm(elbow - shoulder)
        under = np.cross([0, 1, 0], along)
        under *= -np.sign(under[2])
        for y in (-0.19, -0.06, 0.06, 0.19):
            start = np.array([shoulder[0], y, shoulder[2]]) + 0.07 * under
            _capsule(scene, start + 0.08 * along, start + 0.36 * along, 0.035, pad)
    else:
        pelvis = data.body("pelvis").xpos
        height = pelvis[2] + (-0.17 if isinstance(exercise, Pullover) else -0.16)
        head_x = chest[0]
        _capsule(scene, [pelvis[0] - 0.05, 0, height], [head_x + 0.05, 0, height], 0.07, pad)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pictures", help="katalog na stop-klatki")
    args = parser.parse_args()
    factors = calibrate()
    other = float(np.mean(list(factors.values())))
    print("\nMNOŻNIKI:", {k: round(v, 2) for k, v in factors.items()}, f"| pozostałe mięśnie: {other:.2f}")
    for group, exercise, (kg, reps), label in (CURL_TEST, PULL_TEST, ROW_TEST):
        best = one_rep_max(kg, reps)
        e = exercise(build(best / 2, factors, other))
        print(f"{label}: {kg:g} kg x{reps} -> maks ok. {best:.1f} kg; model utrzymuje do {capacity(exercise, factors, other):.0f} kg")
        if isinstance(e, SealRow):
            errors = [(e.pose(x), e.error)[1] for x in np.linspace(0, 1, 11)]
            own, note = fit(SealRow, group, best, factors, other)
            print(f"  liczone do linii barku; samo wiosło wymagałoby x{own:.2f} {note}; błąd dłoni do {100 * max(errors):.1f} cm")
        if args.pictures:
            Path(args.pictures).mkdir(parents=True, exist_ok=True)
            draw(Path(args.pictures) / f"{label.replace(' ', '_')}.png", e, best, label)


if __name__ == "__main__":
    main()
