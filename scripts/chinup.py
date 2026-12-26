"""Pozy chin-upa (dół i góra) z dodatkowym ciężarem na pasie. To ustawione pozy, nie wytrenowany ruch.

MUJOCO_GL=egl python scripts/chinup.py --kg 20
"""
import argparse
from pathlib import Path

import imageio.v3 as iio
import mujoco
import msk_bench
import numpy as np
from scipy.optimize import least_squares

BAR = np.array([0.35, 0.0, 2.3])
GRIP = 0.22  # połowa rozstawu nadgarstków [m]
# (prawa, lewa) nazwy stawów ręki
ARM = [("elv_angle", "elv_angle_l"), ("shoulder_elv", "shoulder_elv_l"), ("shoulder_rot", "shoulder_lot"),
       ("elbow_flexion", "elbow_flexion_l"), ("pro_sup", "pro_sup_l"), ("flexion", "flexion_l")]


def load(kg):
    path = Path(msk_bench.__file__).parent / "simhive" / "msk_sim" / "body" / "chin_up.xml"
    xml = path.read_text()
    if kg > 0:
        plate = ('<geom name="added_weight" type="cylinder" size="0.14 0.025" pos="0.12 0 -0.25" '
                 f'euler="0 1.5708 0" mass="{kg}" rgba="0.1 0.3 0.9 1" contype="0" conaffinity="0"/>')
        marker = '<include file="../leg/assets/leg_chain.xml"/>'
        assert marker in xml
        xml = xml.replace(marker, marker + plate)
        path = path.with_name("chin_up_weighted.xml")  # obok oryginału: ścieżki względne
        path.write_text(xml)
    return mujoco.MjModel.from_xml_path(str(path))


def apply_couplings(model, data):
    """Stawy sprzężone (np. łopatka) ustawiane według równań z modelu."""
    for i in range(model.neq):
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and model.eq_obj2id[i] >= 0:
            a, b = model.eq_obj1id[i], model.eq_obj2id[i]
            x = data.qpos[model.jnt_qposadr[b]] - model.qpos0[model.jnt_qposadr[b]]
            coef = model.eq_data[i][:5]
            data.qpos[model.jnt_qposadr[a]] = model.qpos0[model.jnt_qposadr[a]] + np.polyval(coef[::-1], x)


def solve_pose(model, data, elbow, head_target):
    ids = [(model.joint(r).id, model.joint(l).id) for r, l in ARM]
    lo = np.array([model.jnt_range[r][0] for r, _ in ids])
    hi = np.array([model.jnt_range[r][1] for r, _ in ids])

    def place(v):
        data.qpos[:] = model.qpos0
        data.qpos[:3] = v[0], 0, v[1]
        for value, pair in zip(v[2:], ids):
            for j in pair:
                data.qpos[model.jnt_qposadr[j]] = value
        apply_couplings(model, data)
        mujoco.mj_forward(model, data)

    def residual(v):
        place(v)
        res = []
        for side, sign in (("", -1), ("_l", 1)):
            wrist = data.body("lunate" + side).xpos
            res += list(10 * (wrist - (BAR + [0, sign * GRIP, -0.03])))
            thumb = data.body("distal_thumb" + side).xpos
            little = data.body("distph5" + side).xpos
            res.append(3 * (sign * (thumb[1] - little[1]) - 0.08))  # podchwyt: kciuk na zewnątrz
        res.append(3 * (v[2 + 3] - elbow))
        res += list(2 * (data.body("head").xpos[[0, 2]] - head_target))
        res += list(0.05 * v[2:])
        return np.array(res)

    lb = np.r_[-0.5, 0.5, lo]
    ub = np.r_[1.0, 2.5, hi]
    best = None
    rng = np.random.default_rng(0)
    for _ in range(12):
        start = np.r_[0.3, 1.3, rng.uniform(lo, hi)]
        sol = least_squares(residual, start, bounds=(lb, ub), max_nfev=150)
        if best is None or sol.cost < best.cost:
            best = sol
    place(best.x)
    errors = [np.linalg.norm(data.body("lunate" + s).xpos - (BAR + [0, g * GRIP, -0.03])) for s, g in (("", -1), ("_l", 1))]
    print(f"błąd nadgarstków [cm]: {np.round(np.array(errors) * 100, 1)}, głowa z={data.body('head').xpos[2]:.2f}, łokieć={best.x[5]:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kg", type=float, default=0.0, help="dodatkowy ciężar w kg")
    args = parser.parse_args()
    model = load(args.kg)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.3, 0, 1.45]
    camera.distance, camera.elevation = 3.6, -5
    option = mujoco.MjvOption()
    option.tendongroup[:] = 1
    renderer = mujoco.Renderer(model, 480, 360)
    rows = []
    for elbow, head in ((0.15, np.array([0.3, 1.95])), (2.2, np.array([0.25, 2.42]))):
        solve_pose(model, data, elbow, head)
        frames = []
        for azimuth in (180, 110):
            camera.azimuth = azimuth
            renderer.update_scene(data, camera, option)
            frames.append(renderer.render())
        rows.append(np.hstack(frames))
    iio.imwrite(Path(__file__).resolve().parents[1] / "docs" / "chinup.png", np.vstack(rows))
    renderer.close()
