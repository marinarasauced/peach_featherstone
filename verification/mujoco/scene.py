
"""
MuJoCo scenes of the verification suites: model variants with a floor, PD servo actuators, sampled controls.
"""

from __future__ import annotations

from typing import Any

from pathlib import Path

import mujoco
import numpy as np

from files import read_csv

VARIANTS = ("feet", "lean", "model")
# MuJoCo Warp contact and constraint buffers per world (nconmax, njmax) ; 'model' has every collision shape of the MJCF file
WARP_BUFFERS = {"feet": (32, 128), "lean": (32, 128), "model": (128, 512)}
LEAN_ITERATIONS = 4


def model_spec(mjcf: Path, variant: str, foot_radius: float, friction: float, lean_iterations: int = LEAN_ITERATIONS) -> mujoco.MjSpec:
    """
    Returns the MJCF spec with a floor, changed for a variant : 'model' as it is, 'feet' with only the foot spheres in collision, 'lean' as 'feet' with a cheap solver.
    Every geom and the floor get the sliding friction of the featherstone contact, so that the friction of a contact does not depend on geom priority.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, not '{variant}'")
    spec = mujoco.MjSpec.from_file(str(mjcf))
    if variant in ("feet", "lean"):
        for g in spec.geoms:
            if not (g.type == mujoco.mjtGeom.mjGEOM_SPHERE and abs(g.size[0] - foot_radius) < 1e-6):
                g.contype = 0
                g.conaffinity = 0
    if variant == "lean":
        for g in spec.geoms:
            g.condim = 3
        spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        spec.option.impratio = 1.0
        spec.option.iterations = lean_iterations
        spec.option.ls_iterations = lean_iterations
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.0, 0.0, 1.0])
    for g in spec.geoms:
        g.friction[0] = friction

    return spec


def compile_model(mjcf: Path, variant: str, foot_radius: float, friction: float, lean_iterations: int = LEAN_ITERATIONS) -> mujoco.MjModel:
    """
    Returns the compiled model of 'model_spec'.
    """
    return model_spec(mjcf, variant, foot_radius, friction, lean_iterations).compile()


def servo_model(mjcf: Path, variant: str, foot_radius: float, friction: float, kp: float, kd: float) -> mujoco.MjModel:
    """
    Returns the model with each actuator changed to a PD servo on its joint, as the featherstone joint command :
    ctrl is the target position, clamped to the joint range, and the force is kp (ctrl - q) - kd qd, limited to the former control range of the motor.
    """
    spec = model_spec(mjcf, variant, foot_radius, friction)
    compiled = spec.compile()
    limits = compiled.actuator_ctrlrange.copy()
    ranges = compiled.jnt_range[compiled.actuator_trnid[:, 0]].copy()
    limited = compiled.jnt_limited[compiled.actuator_trnid[:, 0]].copy()
    for a, limit, joint_range, joint_limited in zip(spec.actuators, limits, ranges, limited):
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.gainprm[:3] = [kp, 0.0, 0.0]
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.biasprm[:3] = [0.0, -kp, -kd]
        a.ctrllimited = int(joint_limited)
        a.ctrlrange = joint_range
        a.forcelimited = 1
        a.forcerange = limit
    return spec.compile()


def actuator_columns(m: mujoco.MjModel, joints: list[str]) -> np.ndarray:
    """
    Returns, for each actuator, the index of its joint in the featherstone joint order.
    """
    index = {name: k for k, name in enumerate(joints)}
    return np.array([index[m.joint(int(m.actuator_trnid[a, 0])).name] for a in range(m.nu)])


def full_state(m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
    """
    Returns the full physics state of the data.
    """
    state = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
    mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    return state


def knot_controls(targets: np.ndarray, columns: np.ndarray, h: float, knot_period: float, steps: int) -> np.ndarray:
    """
    Returns the controls of each step (rollouts x steps x actuators) of the knot targets (rollouts x knots x joints), held for one knot period.
    """
    knots = targets.shape[1]
    index = np.minimum(((np.arange(steps) + 0.5) * h / knot_period).astype(int), knots - 1)
    return targets[:, index][:, :, columns]


def read_controls(path: Path) -> np.ndarray:
    """
    Returns the knot targets (rollouts x knots x joints) of 'controls.csv'.
    """
    rows = read_csv(path)
    rollouts = max(int(r["rollout"]) for r in rows) + 1
    knots = max(int(r["knot"]) for r in rows) + 1
    joints = sum(1 for k in rows[0] if k.startswith("target"))
    out = np.zeros((rollouts, knots, joints))
    for r in rows:
        out[int(r["rollout"]), int(r["knot"])] = [float(r[f"target{j}"]) for j in range(joints)]
    return out


def home_data(mjm: mujoco.MjModel, robot: dict[str, Any]) -> mujoco.MjData:
    """
    Returns the data in the home pose of the metadata at the standing height of the featherstone side, where the lowest foot touches the floor ;
    the joints are matched by name, so that the leg order of the two models can differ.
    """
    free = [j for j in range(mjm.njnt) if mjm.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    if len(free) != 1:
        raise ValueError(f"the MJCF model must have one free joint, not {len(free)}")
    f = int(mjm.jnt_qposadr[free[0]])
    joints = [int(mjm.jnt_qposadr[mjm.joint(n).id]) for n in robot["joints"]]

    home = np.asarray(robot["home_positions"], dtype=np.float64)
    mjd = mujoco.MjData(mjm)
    mjd.qpos[f:f + 7] = home[0:7]
    mjd.qpos[f + 2] = float(robot["standing_height"])
    mjd.qpos[joints] = home[7:]
    mujoco.mj_forward(mjm, mjd)

    return mjd
