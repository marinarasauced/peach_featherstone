
"""
Foot kinematics, inverse dynamics, mass matrix, and forward dynamics of random states:
data/accuracy/errors.csv (one row per state, simulator, and quantity) and data/accuracy/components.csv.
"""

from __future__ import annotations

from typing import Any

import sys
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np

from files import read_csv, write_csv
from model import NV, NX, OMEGA, POS, Q, QD, QUAT, VEL, Robot, quaternion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from modules.robot import load as load_structure  # noqa: E402

REQUIRES = Path("data", "accuracy", "states.csv")
QUANTITIES = ("foot_position", "foot_velocity", "inverse_dynamics", "mass_matrix", "forward_dynamics")
UPPER = np.triu_indices(NV)
FLOAT_EPSILON = 2.0 ** -24


class Feet:
    """
    Foot centers of the generator's foot geoms or sites, in the leg order of the featherstone joints.
    """

    def __init__(self, mjcf: Path, joints: list[str]) -> None:
        """
        Finds the foot of each leg in the MJCF file.
        """
        structure = load_structure(mjcf)
        self.model = structure.model
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT) | int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
        self.data = mujoco.MjData(self.model)
        m = self.model
        by_joint = {m.joint(leg.joints[0]).name: leg.foot for leg in structure.legs}
        self.feet = [by_joint[joints[3 * l]] for l in range(len(joints) // 3)]
        free = int(np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0])
        self.free_qpos, self.free_dof = int(m.jnt_qposadr[free]), int(m.jnt_dofadr[free])
        self.qpos = np.array([m.jnt_qposadr[m.joint(n).id] for n in joints])
        self.dof = np.array([m.jnt_dofadr[m.joint(n).id] for n in joints])

    def evaluate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns the world foot positions and velocities of a featherstone state vector, leg by leg.
        """
        m, d = self.model, self.data
        f, v = self.free_qpos, self.free_dof
        d.qpos[f:f + 3] = x[POS]
        d.qpos[f + 3:f + 7] = x[QUAT] / np.linalg.norm(x[QUAT])
        d.qpos[self.qpos] = x[Q]
        d.qvel[v:v + 3] = quaternion_matrix(x[QUAT]) @ x[VEL]
        d.qvel[v + 3:v + 6] = x[OMEGA]
        d.qvel[self.dof] = x[QD]
        mujoco.mj_forward(m, d)
        positions, velocities = [], []
        velocity = np.zeros(6)
        for foot in self.feet:
            kind = mujoco.mjtObj.mjOBJ_GEOM if foot.kind == "geom" else mujoco.mjtObj.mjOBJ_SITE
            positions.append(d.geom_xpos[foot.id] if foot.kind == "geom" else d.site_xpos[foot.id])
            mujoco.mj_objectVelocity(m, d, kind, foot.id, velocity, 0)
            velocities.append(velocity[3:].copy())
        return np.concatenate(positions), np.concatenate(velocities)


def reference(robot: Robot, feet: Feet, x: np.ndarray, tau: np.ndarray, a: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    Returns the MuJoCo value of each quantity in featherstone coordinates, and the mass matrix.
    """
    mass, bias, acceleration = robot.terms(x, tau)
    positions, velocities = feet.evaluate(x)
    return {
        "foot_position": positions,
        "foot_velocity": velocities,
        "inverse_dynamics": mass @ a + bias,
        "mass_matrix": mass[UPPER],
        "forward_dynamics": acceleration,
    }, mass


def features(x: np.ndarray, mass: np.ndarray, ranges: np.ndarray) -> dict[str, float]:
    """
    Returns the properties of a state that can explain its errors.
    """
    q = x[Q]
    return {
        "cond_m": float(np.linalg.cond(mass)),
        "base_rate": float(np.linalg.norm(x[OMEGA])),
        "base_speed": float(np.linalg.norm(x[VEL])),
        "joint_speed": float(np.max(np.abs(x[QD]))),
        "limit_distance": float(np.min(np.minimum(q - ranges[:, 0], ranges[:, 1] - q))),
        "tilt": float(np.arccos(np.clip(quaternion_matrix(x[QUAT])[2, 2], -1.0, 1.0))),
        "knee_angle": float(np.min(np.abs(q[2::3]))),
    }


def compare(mjcf: Path, meta: dict[str, Any], out: Path, seed: int, log: Callable[[str], None]) -> None:
    """
    Compares the featherstone outputs of random states with MuJoCo in double, and writes 'data/accuracy/errors.csv' and 'data/accuracy/components.csv'.
    The simulator 'mujoco_f32_floor' is MuJoCo on inputs with a random relative change of one float32 rounding, rounded to float32 : the error that float32 alone gives.
    """
    folder = out / "data" / "accuracy"
    states = read_csv(folder / "states.csv")
    outputs = {int(r["state"]): r for r in read_csv(folder / "featherstone.csv")}
    joints = meta["robot"]["joints"]
    robot = Robot(mjcf, meta["robot"])
    robot.rigid_body_only()
    feet = Feet(mjcf, joints)
    ranges = np.array([robot.model.jnt_range[robot.model.joint(n).id] for n in joints])
    sizes = {"foot_position": 12, "foot_velocity": 12, "inverse_dynamics": NV, "mass_matrix": len(UPPER[0]), "forward_dynamics": NV}
    rng = np.random.default_rng(seed)
    rows, components = [], []

    for row in states:
        n = int(row["state"])
        x = np.array([float(row[f"x{i}"]) for i in range(NX)])
        tau = np.array([float(row[f"tau{i}"]) for i in range(12)])
        a = np.array([float(row[f"a{i}"]) for i in range(NV)])
        ref, mass = reference(robot, feet, x, tau, a)

        def jitter(v: np.ndarray) -> np.ndarray:
            """
            Returns 'v' with a random relative change of one float32 rounding.
            """
            return v * (1.0 + FLOAT_EPSILON * rng.uniform(-1.0, 1.0, v.shape))

        floor, _ = reference(robot, feet, jitter(x), jitter(tau), jitter(a))
        fs = {name: np.array([float(outputs[n][f"{name}{i}"]) for i in range(sizes[name])]) for name in QUANTITIES}
        common = {"state": n, "min_pivot": float(outputs[n]["min_pivot"]), **features(x, mass, ranges)}

        for name in QUANTITIES:
            scale = float(np.linalg.norm(ref[name]))
            for simulator, value in (("featherstone", fs[name]), ("mujoco_f32_floor", floor[name].astype(np.float32).astype(np.float64))):
                e = value - ref[name]
                rows.append({"simulator": simulator, "quantity": name, "abs_error": float(np.linalg.norm(e)),
                             "rel_error": float(np.linalg.norm(e)) / scale if scale > 0.0 else 0.0,
                             "max_error": float(np.max(np.abs(e))), "reference_norm": scale, **common})
            for k, (r, v) in enumerate(zip(ref[name], fs[name])):
                components.append({"state": n, "quantity": name, "component": k, "reference": float(r), "featherstone": float(v), "signed_error": float(v - r)})

    write_csv(folder / "errors.csv", rows)
    write_csv(folder / "components.csv", components)
    for name in QUANTITIES:
        for simulator in ("featherstone", "mujoco_f32_floor"):
            rel = np.array([r["rel_error"] for r in rows if r["quantity"] == name and r["simulator"] == simulator])
            log(f"mujoco accuracy : {name:16s} {simulator:16s} relative error median {np.median(rel):.2e}, p99 {np.quantile(rel, 0.99):.2e}, max {rel.max():.2e}")


def run(mjcf: Path, meta: dict[str, Any], out: Path, log: Callable[[str], None]) -> None:
    """
    Writes the accuracy data with the seed of the metadata.
    """
    compare(mjcf, meta, out, int(meta["seed"]), log)
