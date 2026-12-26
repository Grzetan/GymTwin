"""Statyczny test siły: jaki maksymalny ciężar na pasie model utrzyma w kolejnych pozycjach chin-upa.

Bez RL. Programowanie liniowe: aktywacje mięśni 0..1, równowaga we wszystkich stawach.
Wynik to górna granica dla powolnego ruchu (idealna koordynacja, brak zmęczenia).
"""
import mujoco
import numpy as np
from scipy.optimize import linprog

from chinup import load, solve_pose

G = 9.81


def muscle_forces(model, data, act):
    data.act[:] = act
    data.ctrl[:] = act
    mujoco.mj_forward(model, data)
    return data.actuator_force.copy()


def max_load(model, data, strength=1.0, grip_torque=10.0, reserve=2.0):
    data.qvel[:] = 0
    f0, f1 = muscle_forces(model, data, 0.0), muscle_forces(model, data, 1.0)
    moment = np.zeros((model.nu, model.nv))
    mujoco.mju_sparse2dense(moment, data.actuator_moment, data.moment_rownnz, data.moment_rowadr, data.moment_colind)
    cols, bounds, cost = [], [], []

    def add(col, lo, hi, c=0.0):
        cols.append(col); bounds.append((lo, hi)); cost.append(c)

    for i in range(model.nu):
        add(moment[i] * (f1[i] - f0[i]) * strength, 0, 1)
    for hand in ("lunate", "lunate_l"):  # reakcja drążka
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, jp, jr, model.body(hand).id)
        for row in jp:
            add(row.copy() * 100, None, None)
        for row in jr:  # niewielki moment, jaki może dać chwyt [Nm]
            add(row.copy(), -grip_torque, grip_torque)
    for i in range(model.neq):  # sprzężenia stawów (łopatka, rzepka itd.)
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT:
            a, b = model.eq_obj1id[i], model.eq_obj2id[i]
            row = np.zeros(model.nv); row[model.jnt_dofadr[a]] = 1
            if b >= 0:
                x = data.qpos[model.jnt_qposadr[b]] - model.qpos0[model.jnt_qposadr[b]]
                c = model.eq_data[i][:5]
                row[model.jnt_dofadr[b]] = -sum(k * c[k] * x ** (k - 1) for k in range(1, 5))
            add(row * 100, None, None)
    for j in range(model.njnt):  # opór na granicy zakresu stawu
        if model.jnt_limited[j]:
            q, (lo, hi) = data.qpos[model.jnt_qposadr[j]], model.jnt_range[j]
            row = np.zeros(model.nv); row[model.jnt_dofadr[j]] = 10
            if q < lo + 0.02: add(row, 0, None)
            if q > hi - 0.02: add(-row, 0, None)
    if reserve:
        for d in range(6, model.nv):
            row = np.zeros(model.nv); row[d] = 1
            add(row, -reserve, reserve)
    pelvis = model.body("Full Body").id
    point = data.xpos[pelvis] + data.xmat[pelvis].reshape(3, 3) @ [0.0, 0, -0.25]
    point[0] = data.subtree_com[pelvis][0]  # ciężar na łańcuchu wisi pod środkiem ciężkości
    jp = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jp, None, point, pelvis)
    add(-G * jp[2], -300, 1000, -1.0)
    rhs = data.qfrc_bias - data.qfrc_passive - moment.T @ (f0 * strength)
    res = linprog(cost, A_eq=np.array(cols).T, b_eq=rhs, bounds=bounds, method="highs")
    return res.x[-1] if res.status == 0 else None


if __name__ == "__main__":
    model = load(0)
    data = mujoco.MjData(model)
    body = model.body_subtreemass[model.body("Full Body").id]
    print(f"masa ciała modelu: {body:.1f} kg")
    fmt = lambda v: "  brak" if v is None else f"{v:+6.0f}"
    print("ciężar dodatkowy [kg]; ujemny = trzeba odciążyć")
    cases = [("bazowo", {}), ("rezerwa 5 Nm", dict(reserve=5.0)), ("chwyt 30 Nm", dict(grip_torque=30.0)),
             ("siła x1.5", dict(strength=1.5)), ("siła x2", dict(strength=2.0)), ("siła x3", dict(strength=3.0))]
    for t in np.linspace(0, 1, 7):
        elbow = 0.15 + t * 2.05
        solve_pose(model, data, elbow, 1.95 + 0.47 * t)
        pose = data.qpos.copy()
        out = []
        for name, kw in cases:
            data.qpos[:] = pose
            out.append(f"{name} {fmt(max_load(model, data, **kw))}")
        print(f"łokieć {np.degrees(elbow):4.0f}°: " + " | ".join(out), flush=True)
