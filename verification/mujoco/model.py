
"""
MuJoCo model of a peach_featherstone robot and the maps between the two state layouts.
"""

from __future__ import annotations

from typing import Any

from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np

# length of the featherstone state vector and its layout
NX = 37
QUAT = slice(0, 4)
POS = slice(4, 7)
Q = slice(7, 19)
OMEGA = slice(19, 22)
VEL = slice(22, 25)
QD = slice(25, 37)

# number of generalized velocities
NV = 18


def quaternion_matrix(q: np.ndarray) -> np.ndarray:
    """
    Returns the rotation matrix of a unit quaternion (w, x, y, z).
    """
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, np.asarray(q, dtype=np.float64) / np.linalg.norm(q))

    return r.reshape(3, 3)


def dense_mass(m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
    """
    Returns the dense mass matrix ; the signature of 'mj_fullM' changed in MuJoCo 3.
    """
    full = np.zeros((m.nv, m.nv))
    try:
        mujoco.mj_fullM(m, d, full)
    except TypeError:
        mujoco.mj_fullM(m, full, d.qM)

    return full


class Robot:
    """
    MuJoCo model of a featherstone robot and the maps between the two state layouts.

    The featherstone generalized velocities are the base angular and linear velocity in the base frame, then the joint rates in model order.
    The MuJoCo free joint velocity is the linear velocity in the world frame, then the angular velocity in the base frame.
    The joints are matched by name, so that the leg order of the two models can differ.
    """

    def __init__(self, mjcf: Path, robot: dict[str, Any], spec_hook: Callable[[mujoco.MjSpec], None] | None = None) -> None:
        """
        Compiles the MJCF file and finds the addresses of the free joint and of the joints in 'robot'.
        """
        spec = mujoco.MjSpec.from_file(str(mjcf))
        if spec_hook is not None:
            spec_hook(spec)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.robot = robot

        free = [j for j in range(self.model.njnt) if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        if len(free) != 1:
            raise ValueError(f"{mjcf} must have one free joint, not {len(free)}")
        self.free_qpos = int(self.model.jnt_qposadr[free[0]])
        self.free_dof = int(self.model.jnt_dofadr[free[0]])

        self.qpos = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in robot["joints"]], dtype=int)
        self.dof = np.array([self.model.jnt_dofadr[self.model.joint(n).id] for n in robot["joints"]], dtype=int)
        if self.model.nv != NV:
            raise ValueError(f"{mjcf} has {self.model.nv} degrees of freedom, not {NV}")

    def mass_error(self, total: float) -> float:
        """
        Returns the relative difference of the MuJoCo total mass and a featherstone total mass.
        """
        mass = mujoco.mj_getTotalmass(self.model)

        return abs(mass - total) / mass

    def rigid_body_only(self) -> None:
        """
        Disables the constraints (contacts, joint limits, friction loss) and the actuators ; gravity and the joint damping stay.
        """
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT) | int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)

    def set_state(self, x: np.ndarray, data: mujoco.MjData | None = None) -> None:
        """
        Sets the MuJoCo state of a featherstone state vector.
        """
        d = self.data if data is None else data
        f, v = self.free_qpos, self.free_dof
        r = quaternion_matrix(x[QUAT])

        d.qpos[f:f + 3] = x[POS]
        d.qpos[f + 3:f + 7] = x[QUAT] / np.linalg.norm(x[QUAT])
        d.qpos[self.qpos] = x[Q]
        d.qvel[v:v + 3] = r @ x[VEL]
        d.qvel[v + 3:v + 6] = x[OMEGA]
        d.qvel[self.dof] = x[QD]

    def get_state(self, data: mujoco.MjData | None = None) -> np.ndarray:
        """
        Returns the featherstone state vector of the MuJoCo state.
        """
        d = self.data if data is None else data
        f, v = self.free_qpos, self.free_dof
        x = np.zeros(NX)
        quat = d.qpos[f + 3:f + 7]

        x[QUAT] = quat
        x[POS] = d.qpos[f:f + 3]
        x[Q] = d.qpos[self.qpos]
        x[VEL] = quaternion_matrix(quat).T @ d.qvel[v:v + 3]
        x[OMEGA] = d.qvel[v + 3:v + 6]
        x[QD] = d.qvel[self.dof]

        return x

    def set_torques(self, tau: np.ndarray, data: mujoco.MjData | None = None) -> None:
        """
        Applies joint torques in model order as generalized forces.
        """
        d = self.data if data is None else data
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[self.dof] = tau

    def velocity_map(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns the matrix T with MuJoCo velocity = T featherstone velocity, and the term dT/dt times the featherstone velocity.
        """
        f = self.free_dof
        r = quaternion_matrix(x[QUAT])
        t = np.zeros((NV, NV))

        t[f:f + 3, 3:6] = r
        t[f + 3:f + 6, 0:3] = np.eye(3)
        t[self.dof, 6 + np.arange(12)] = 1.0

        dt_v = np.zeros(NV)
        dt_v[f:f + 3] = r @ np.cross(x[OMEGA], x[VEL])

        return t, dt_v

    def terms(self, x: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns the mass matrix, the bias force without damping, and the acceleration with damping, in featherstone coordinates.
        """
        m, d = self.model, self.data
        self.set_state(x)
        self.set_torques(tau)
        mujoco.mj_forward(m, d)

        full = dense_mass(m, d)
        t, dt_v = self.velocity_map(x)

        mass = t.T @ full @ t
        bias = t.T @ (d.qfrc_bias + full @ dt_v)
        acceleration = t.T @ (d.qacc - dt_v)

        return mass, bias, acceleration
