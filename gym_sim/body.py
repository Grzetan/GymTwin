"""Przeskalowanie ciała MSK-Bench pod właściciela: wzrost (wszystkie długości) i masa.

Długości: kości, siatki, przyczepy i owijki mięśni, zakresy długości mięśni, stawy przesuwne. Drążek zostaje.
Siły mięśni skaluje się osobno, z testów siłowych (calibration/curl.py).
"""
import mujoco
import numpy as np

HEIGHT, MASS = 1.83, 92.0  # właściciel
MODEL_HEIGHT = 1.689       # wzrost oryginalnego modelu (podeszwy -> czubek głowy)
ROOT = "Full Body"


def _subtree(body):
    yield body
    child = body.first_body()
    while child:
        yield from _subtree(child)
        child = body.next_body(child)


def scale_lengths(spec, s, root_name=ROOT):
    """Mnoży wszystkie długości ciała (nie sceny) przez s. Wołać przed compile()."""
    root = next(b for b in spec.bodies if b.name == root_name)
    for body in _subtree(root):
        if body.name != root_name:
            body.pos *= s
        if body.explicitinertial:
            body.ipos *= s
        for geom in body.geoms:
            geom.pos *= s
            geom.size *= s
            if np.isfinite(geom.fromto[0]):
                geom.fromto *= s
        for site in body.sites:
            site.pos *= s
            site.size *= s
            if np.isfinite(site.fromto[0]):
                site.fromto *= s
        for joint in body.joints:
            joint.pos *= s
            if joint.type == mujoco.mjtJoint.mjJNT_SLIDE:
                joint.range *= s
                joint.ref *= s
                joint.springref *= s
    for mesh in spec.meshes:
        mesh.scale *= s
    for actuator in spec.actuators:
        actuator.lengthrange *= s
    for tendon in spec.tendons:
        tendon.springlength[tendon.springlength > 0] *= s
        tendon.range *= s
    slide = {j.name for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_SLIDE}
    for equality in spec.equalities:  # sprzężenia: przesunięcie = wielomian od innego stawu
        if equality.type == mujoco.mjtEq.mjEQ_JOINT and equality.name1 in slide:
            power = np.arange(5) if equality.name2 in slide else np.zeros(5)
            equality.data[:5] *= s ** (1 - power)


def scale_mass(model, mass=MASS, root_name=ROOT):
    """Skaluje masy i bezwładności ciała do podanej sumy. Ciężary dodane jako ciała "load..." zostają."""
    root = model.body(root_name).id
    own = []
    for i in range(model.nbody):
        j = i
        while j not in (0, root):
            j = model.body_parentid[j]
        if j == root and not model.body(i).name.startswith("load"):
            own.append(i)
    factor = mass / model.body_mass[own].sum()
    model.body_mass[own] *= factor
    model.body_inertia[own] *= factor
    mujoco.mj_setConst(model, mujoco.MjData(model))
