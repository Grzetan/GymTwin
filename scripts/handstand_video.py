#!/usr/bin/env python3
"""Film ze stania na rękach bez sieci: stawy zablokowane, balansują tylko mięśnie nadgarstków (sterownik jak w
handstand_balance.py), co kilka sekund lekkie szturchnięcie w biodra, zmęczenie mięśni wg gym_sim/fatigue.py.

MUJOCO_GL=egl python scripts/handstand_video.py [--push 30] [--every 6] [--seconds 150] [--no-fatigue] [--no-video]
"""
import argparse, subprocess, sys, tempfile
from multiprocessing import get_context
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gym_sim.fatigue import Fatigue
from gym_sim.handstand import build_model, solve_pose

FLEXORS = ("FCR", "FCU", "PL_", "FDS", "FDP", "FPL")
EXTENSORS = ("ECR", "ECU", "EDC", "EDM", "EIP", "EPL", "EPB", "APL")
KP, KD = 30, 10  # łagodniej niż w teście równowagi: wytrzymuje mocniejsze szturchnięcia i widać kołysanie
FPS, WIDTH, HEIGHT = 20, 720, 1280
PUSH_TIME = 0.2  # [s]


def statue():
    """Model z zablokowanym wszystkim poza nadgarstkami oraz poza."""
    free = build_model()
    pose = solve_pose(free).qpos.copy()
    dependent = {int(free.eq_obj1id[i]) for i in range(free.neq) if free.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT}
    lock = {free.joint(j).name: float(pose[free.jnt_qposadr[j]] - free.qpos0[free.jnt_qposadr[j]])
            for j in range(free.njnt)
            if j not in dependent and not free.joint(j).name.startswith(("pelvis", "flexion_"))}
    model = build_model(lock=lock)
    model.vis.quality.offsamples = 0  # bez wygładzania i cieni: render na procesorze jest kilka razy szybszy
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    return model, pose


def simulate(m, pose, seconds, force, every, fatigue, seed=0, kp=KP, kd=KD):
    """Zwraca klatki (qpos, pobudzenia, zmęczenie, wychylenie, siła szturchnięcia) i czas upadku albo None."""
    d = mujoco.MjData(m)
    d.qpos[:] = pose
    mujoco.mj_forward(m, d)
    pelvis = m.body("pelvis").id
    com = d.subtree_com[pelvis]
    hand = d.body("hand_r").xpos
    target, start = float(com[0] - hand[0]), float(com[2])  # względem dłoni: po szturchnięciu mogą się przesunąć
    names = [m.actuator(i).name for i in range(m.nu)]
    flex = np.array([n.startswith(FLEXORS) for n in names])
    ext = np.array([n.startswith(EXTENSORS) for n in names])

    moment = np.zeros((m.nu, m.nv))
    mujoco.mju_sparse2dense(moment, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
    full = sum(moment[i, m.joint("flexion_r").dofadr[0]]
               * (mujoco.mju_muscleGain(d.actuator_length[i], 0, m.actuator_lengthrange[i], m.actuator_acc0[i], m.actuator_gainprm[i, :9])
                  + mujoco.mju_muscleBias(d.actuator_length[i], m.actuator_lengthrange[i], m.actuator_acc0[i], m.actuator_biasprm[i, :9]))
               for i in np.flatnonzero(flex))
    need = m.body_subtreemass[pelvis] * 9.81 / 2 * (com[0] - d.body("hand_r").xpos[0])
    base = float(np.clip(need / abs(full), 0, 1))

    tired, rng, jcom = Fatigue(m), np.random.default_rng(seed), np.zeros((3, m.nv))
    d.ctrl[flex] = base
    d.act[:] = d.ctrl
    frames, push, until, fell = [], 0.0, -1.0, None
    per_frame = round(1 / FPS / m.opt.timestep)
    for step in range(int(seconds / m.opt.timestep)):
        t = step * m.opt.timestep
        if step % 10 == 0:
            mujoco.mj_forward(m, d)
            mujoco.mj_jacSubtreeCom(m, d, jcom, pelvis)
            u = kp * (com[0] - hand[0] - target) + kd * float(jcom[0] @ d.qvel)
            k = 1 / np.maximum(1 - tired.mf, 0.05)  # sterownik wie o zmęczeniu i napina mocniej
            d.ctrl[flex] = np.clip((base + u) * k[flex], 0, 1)
            d.ctrl[ext] = np.clip((0.02 - u - base) * k[ext], 0, 1)
            if fatigue:
                tired.step(d.act, 10 * m.opt.timestep)
        if fell is None and every and step and step % round(every / m.opt.timestep) == 0:
            push, until = float(rng.choice([-1, 1])) * force, t + PUSH_TIME
        d.xfrc_applied[pelvis, 0] = push if t < until else 0.0
        mujoco.mj_step(m, d)
        lean = float(com[0] - hand[0] - target)
        if fell is None and (abs(lean) > 0.25 or com[2] < start - 0.1 or not np.isfinite(d.qpos).all()):
            fell = t
        if step % per_frame == 0:
            frames.append((d.qpos.copy(), d.act.copy(), float(tired.mf[flex].max()), lean, float(d.xfrc_applied[pelvis, 0])))
        if fell is not None and t > fell + 1.0:
            break
    tired.reset()
    return frames, fell


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def render(job):
    path, frames, first, fell = job
    m, _ = statue()
    d = mujoco.MjData(m)
    tendons = m.actuator_trnid[:, 0]
    option = mujoco.MjvOption()
    option.tendongroup[:] = 1
    wide, close = mujoco.MjvCamera(), mujoco.MjvCamera()
    d.qpos[:] = frames[0][0]
    mujoco.mj_forward(m, d)
    hand = d.body("hand_r").xpos.copy()
    wide.lookat[:], wide.distance, wide.elevation, wide.azimuth = [hand[0], 0, 1.12], 4.0, -4, 100
    close.lookat[:], close.distance, close.elevation, close.azimuth = [hand[0] + 0.02, hand[1], 0.14], 0.8, -8, 100
    big, small = mujoco.Renderer(m, HEIGHT, WIDTH), mujoco.Renderer(m, 320, 320)
    large = font(58)
    with imageio.get_writer(path, fps=FPS, quality=8, macro_block_size=16) as writer:
        for index, (qpos, act, mf, lean, push) in enumerate(frames, first):
            d.qpos[:] = qpos
            mujoco.mj_forward(m, d)
            a = np.clip(act * 1.6, 0, 1)[:, None]
            m.tendon_rgba[tendons] = (1 - a) * [0.72, 0.58, 0.6, 1] + a * [1.0, 0.05, 0.05, 1]
            pictures = []
            for renderer, camera in ((big, wide), (small, close)):
                renderer.update_scene(d, camera, option)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                pictures.append(Image.fromarray(renderer.render()))
            image, inset = pictures
            corner = (16, 420)  # zbliżenie dłoni po lewej, obok sylwetki
            image.paste(inset.resize((260, 260)), corner)
            draw = ImageDraw.Draw(image)
            draw.rectangle([corner[0], corner[1], corner[0] + 260, corner[1] + 260], outline=(30, 30, 30), width=4)
            t = index / FPS
            shown = t if fell is None else min(t, fell)
            draw.text((28, 24), f"{int(shown // 60)}:{shown % 60:04.1f}", font=large, fill=(20, 20, 20))
            # szturchnięcie pokazane strzałką przy biodrach (bez napisów: w kadrze jest tylko timer)
            recent = next((f[4] for f in reversed(frames[max(0, index - first - FPS // 2): index - first + 1]) if f[4]), 0.0)
            if recent:
                side = 1 if recent > 0 else -1
                tip, y = WIDTH // 2 - side * 110, 640
                draw.line([tip - side * 130, y, tip - side * 30, y], fill=(200, 30, 30), width=18)
                draw.polygon([(tip, y), (tip - side * 45, y - 30), (tip - side * 45, y + 30)], fill=(200, 30, 30))
            writer.append_data(np.asarray(image))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=150)
    parser.add_argument("--push", type=float, default=50.0, help="siła szturchnięcia w biodra [N], przez 0,2 s")
    parser.add_argument("--every", type=float, default=6.0, help="co ile sekund")
    parser.add_argument("--no-fatigue", action="store_true")
    parser.add_argument("--kp", type=float, default=KP)
    parser.add_argument("--kd", type=float, default=KD)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default=str(ROOT / "demos" / "handstand_balans.mp4"))
    args = parser.parse_args()
    model, pose = statue()
    frames, fell = simulate(model, pose, args.seconds, args.push, args.every, not args.no_fatigue, kp=args.kp, kd=args.kd)
    lean = 100 * np.abs([f[3] for f in frames if fell is None or f is not frames[-1]])
    print(f"szturchnięcia {args.push:g} N co {args.every:g} s: "
          + (f"upadek po {fell:.1f} s" if fell is not None else f"ustał {args.seconds:g} s")
          + f", wychylenie: 99. percentyl {np.percentile(lean[: int((fell or args.seconds) * FPS) - FPS], 99):.1f} cm", flush=True)
    if args.no_video:
        sys.exit()
    size = int(np.ceil(len(frames) / args.workers))
    with tempfile.TemporaryDirectory() as folder:
        jobs = [(f"{folder}/{i}.mp4", frames[i * size:(i + 1) * size], i * size, fell) for i in range(args.workers)]
        with get_context("spawn").Pool(args.workers) as pool:
            parts = pool.map(render, jobs)
        listing = Path(folder) / "list.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts))
        Path(args.out).parent.mkdir(exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                        "-c", "copy", args.out], check=True)
    print("zapisane", args.out)
