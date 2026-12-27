#!/usr/bin/env python3
"""Kalibracja siły zginaczy łokcia na strict barbell curl i film.

Wszystko jest zablokowane poza łokciami (liczone jako układ o jednym stopniu swobody), zginacze dostają 100%.
Szukany jest mnożnik ich siły, przy którym szacowany maks (Epley) ledwo wchodzi.

python calibration/curl.py [--kg 40 --reps 6] [--video runs/curl.mp4]
"""
import argparse, sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym_sim.body import HEIGHT, MODEL_HEIGHT, scale_lengths, scale_mass
from gym_sim.chinup_env import ELBOW_FLEXORS, XML, _mirror_left_joints

FOREARM = 0.33       # łokieć -> środek chwytu u właściciela (183 cm) [m]
SUPINATION = -80.0   # podchwyt na sztandze [stopnie pro_sup]
TOP = np.radians(115)  # góra ruchu; wyżej mnożnik rośnie (125 stopni: 1,44, 105: 1,25)
DT = 0.002
SIDES = ("", "_l")


def build(kg, k):
    """Model z połową sztangi w każdej dłoni i zginaczami łokcia pomnożonymi przez k (reszta x1)."""
    spec = mujoco.MjSpec.from_file(str(XML))
    scale_lengths(spec, HEIGHT / MODEL_HEIGHT)
    for equality in spec.equalities:
        if equality.type != mujoco.mjtEq.mjEQ_JOINT:
            equality.active = False
    probe = spec.compile()
    d = mujoco.MjData(probe)
    pose(probe, d, np.radians(90))
    for side in SIDES:  # punkt chwytu: w stronę śródręcza, FOREARM od łokcia
        elbow, hand, palm = (d.body(name + side).xpos for name in ("ulna", "lunate", "thirdmc"))
        grip = elbow + FOREARM * (palm - elbow) / np.linalg.norm(palm - elbow)
        local = d.body("lunate" + side).xmat.reshape(3, 3).T @ (grip - hand)
        load = spec.body("lunate" + side).add_body(name=f"load{side}", pos=local)
        load.add_geom(name=f"load{side}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0],
                      mass=kg / 2, contype=0, conaffinity=0, rgba=[0, 0, 0, 0])
    model = spec.compile()
    _mirror_left_joints(model)
    scale_mass(model)
    for name in ELBOW_FLEXORS:
        for side in SIDES:
            i = model.actuator(name + side).id
            model.actuator_gainprm[i, 2] *= k
            model.actuator_biasprm[i, 2] *= k
    return model


def pose(model, data, angle):
    """Stanie z rękami przy tułowiu, podchwyt, zadany kąt łokci."""
    data.qpos[:] = model.qpos0
    for side in SIDES:
        data.qpos[model.joint("pro_sup" + side).qposadr[0]] = np.radians(SUPINATION)
        data.qpos[model.joint("elbow_flexion" + side).qposadr[0]] = angle
    mujoco.mj_forward(model, data)


class Curl:
    def __init__(self, kg, k):
        self.model = build(kg, k)
        self.data = mujoco.MjData(self.model)
        self.q = [self.model.joint("elbow_flexion" + s).qposadr[0] for s in SIDES]
        self.v = [self.model.joint("elbow_flexion" + s).dofadr[0] for s in SIDES]
        self.flexors = [self.model.actuator(n + s).id for n in ELBOW_FLEXORS for s in SIDES]
        self.mass = np.zeros((self.model.nv, self.model.nv))
        self.angle, self.speed = 0.0, 0.0
        pose(self.model, self.data, 0.0)

    def torque(self, angle, speed, activation):
        """Wypadkowy moment na prawym łokciu (mięśnie + bierne - grawitacja) i jego bezwładność."""
        m, d = self.model, self.data
        d.qpos[self.q] = angle
        d.qvel[:] = 0
        d.qvel[self.v] = speed
        d.act[:] = 0
        d.act[self.flexors] = activation
        d.ctrl[:] = d.act
        mujoco.mj_forward(m, d)
        mujoco.mj_fullM(m, self.mass, d.qM)
        i = self.v[0]
        return d.qfrc_actuator[i] + d.qfrc_passive[i] - d.qfrc_bias[i], self.mass[i, i]

    def step(self, activation):
        torque, inertia = self.torque(self.angle, self.speed, activation)
        self.speed += DT * torque / inertia
        self.angle += DT * self.speed
        if not 0 <= self.angle <= TOP:
            self.angle, self.speed = float(np.clip(self.angle, 0, TOP)), 0.0


def lift(kg, k, limit=5.0):
    """Czas podniesienia od wyprostu do TOP przy pełnym pobudzeniu albo None, jeśli nie wchodzi."""
    curl = Curl(kg, k)
    for step in range(int(limit / DT)):
        curl.step(min(step * DT / 0.2, 1.0))  # napięcie narasta w 0,2 s
        if curl.angle >= TOP - 1e-6:
            return (step + 1) * DT
    return None


def calibrate(one_rep_max):
    low, high = 0.3, 4.0
    for _ in range(12):
        middle = (low + high) / 2
        low, high = (low, middle) if lift(one_rep_max, middle) else (middle, high)
    return high


def record(path, loads, k, seconds=7.0, fps=25):
    """Panele obok siebie: pełne pobudzenie w górę, chwila na górze, kontrolowane opuszczenie."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    panels = []
    for label, kg in loads:
        curl = Curl(kg, k)
        model = curl.model
        for g in range(model.ngeom):  # drążek i jego słupki nie są tu potrzebne
            if "HighBar" in (model.body(model.geom_bodyid[g]).name or ""):
                model.geom_rgba[g, 3] = 0
        panels.append(dict(label=label, kg=kg, curl=curl, renderer=mujoco.Renderer(model, 640, 420),
                           activation=0.0, top_at=None))
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 2.3, -5, 125
    option = mujoco.MjvOption()
    option.tendongroup[:] = 1
    try:  # domyślna czcionka PIL nie ma polskich liter
        font = ImageFont.truetype("DejaVuSans.ttf", 28)
    except OSError:
        font = ImageFont.load_default(size=28)
    writer = imageio.get_writer(path, fps=fps)
    per_frame = int(round(1 / fps / DT))
    for frame in range(int(seconds * fps)):
        images = []
        for p in panels:
            curl = p["curl"]
            for sub in range(per_frame):
                t = frame / fps + sub * DT
                if p["top_at"] is None:
                    p["activation"] = float(np.clip((t - 0.4) / 0.2, 0, 1))  # start po 0,4 s
                    if t >= 3.9:  # nie weszło: odpuszcza
                        p["top_at"] = t - 0.5
                elif t > p["top_at"] + 0.5:  # opuszczanie ok. 70 stopni/s
                    wanted = -1.2 if curl.angle > 0.15 else -0.3
                    p["activation"] = float(np.clip(p["activation"] + DT * 3.0 * (wanted - curl.speed), 0, 1))
                curl.step(p["activation"])
                if p["top_at"] is None and curl.angle >= TOP - 1e-6:
                    p["top_at"] = t
            curl.torque(curl.angle, curl.speed, p["activation"])
            d, renderer = curl.data, p["renderer"]
            camera.lookat[:] = d.body("Full Body").xpos + [0.1, 0, 0.05]
            camera.lookat[2] = (d.body("head").xpos[2] + d.body("calcn_r").xpos[2]) / 2
            renderer.update_scene(d, camera, option)
            draw_barbell(renderer.scene, d, p["kg"])
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.text((14, 10), p["label"], fill=(255, 255, 255), font=font)
            draw.text((14, 44), f"łokieć {np.degrees(curl.angle):.0f}°", fill=(255, 255, 255), font=font)
            images.append(np.asarray(image))
        writer.append_data(np.hstack(images))
    writer.close()


def draw_barbell(scene, data, kg):
    ends = [data.geom(f"load{side}").xpos.copy() for side in SIDES]
    axis = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
    z = axis
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    rotation = np.column_stack([x, np.cross(z, x), z]).flatten()
    middle = (ends[0] + ends[1]) / 2

    def cylinder(center, radius, half, rgba):
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([radius, half, 0]),
                            center, rotation, np.array(rgba, np.float32))
        scene.ngeom += 1

    cylinder(middle, 0.014, 0.75, [0.7, 0.7, 0.72, 1])
    for side in (-1, 1):
        cylinder(middle + side * 0.62 * axis, 0.07 + kg * 0.0015, 0.04, [0.12, 0.12, 0.14, 1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kg", type=float, default=40.0, help="ciężar sztangi łącznie")
    parser.add_argument("--reps", type=int, default=6, help="powtórzenia do upadku")
    parser.add_argument("--video")
    args = parser.parse_args()
    one_rep_max = args.kg * (1 + args.reps / 30) if args.reps > 1 else args.kg
    k = calibrate(one_rep_max)
    print(f"szacowany maks: {one_rep_max:.1f} kg, mnożnik siły zginaczy: {k:.2f}")
    for kg in (args.kg, one_rep_max, one_rep_max * 1.05, one_rep_max * 1.1):
        seconds = lift(kg, k)
        print(f"  {kg:5.1f} kg: " + (f"wchodzi w {seconds:.2f} s" if seconds else "nie wchodzi"))
    curl = Curl(one_rep_max, k)
    margin = {a: curl.torque(np.radians(a), 0.0, 1.0)[0] for a in range(10, 121, 10)}
    print("  zapas momentu przy maksie [Nm na rękę]:", {a: round(float(t)) for a, t in margin.items()})
    if args.video:
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        loads = [(f"{args.kg:.0f} kg", args.kg), (f"{one_rep_max:.0f} kg (maks)", one_rep_max),
                 (f"{one_rep_max * 1.1:.0f} kg (za dużo)", one_rep_max * 1.1)]
        record(args.video, loads, k)
        print(args.video)
