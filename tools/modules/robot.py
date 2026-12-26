
"""
Loads a quadruped from MJCF or URDF with MuJoCo and finds the structure of
'peach::featherstone::quadruped::Bodies': a floating base and 4 legs x 3 revolute joints.

The compiled 'MjModel' is the only source of numbers. Loading:
- URDF: '<visual>' and mesh '<collision>' elements are removed first (MuJoCo
  needs no meshes for the dynamics and cannot read 'package://' or '.dae').
- Bodies without joints (rotors, feet, sensors) are fused into their parent
  ('fusestatic'): their mass and inertia stay.
- A root body without a joint gets a free joint (URDF models are fixed to
  the world otherwise).

Dynamics frames: each body's frame is the MuJoCo body frame moved to its joint
anchor and rotated to be parallel to the base at 'q = 0'. Then every body
offset is a pure translation, and each joint axis must be '+x' (hip), '+y'
(thigh), '+y' (calf) in that frame, as 'peach::featherstone::quadruped::Bodies' fixes at compile time.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

SEGMENTS = ("hip", "thigh", "calf")
# Joint axis that peach::featherstone::quadruped expects in each segment's frame (x, y, y).
SEGMENT_AXIS = (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 1.0, 0]))


class StructureError(ValueError):
    """
    The model does not have the structure that 'peach::featherstone::quadruped::Bodies' supports.
    """


@dataclass
class Foot:
    """
    Foot point: a sphere geom or a site on the calf.
    """

    kind: str  # "geom" or "site"
    id: int
    radius: float


@dataclass
class Leg:
    """
    One leg : its MuJoCo body, joint, and velocity indices from hip to calf, and its foot.
    """
    name: str
    bodies: tuple[int, int, int]
    joints: tuple[int, int, int]
    dofs: tuple[int, int, int]
    foot: Foot


@dataclass
class Robot:
    """
    Compiled model of a quadruped and the indices of its base and legs.
    """
    source: Path
    model: mujoco.MjModel
    base: int
    legs: list[Leg]


def _strip_urdf(path: Path) -> str:
    """
    Returns the URDF text without the visual elements and the mesh collision elements.
    """
    root = ET.parse(path).getroot()
    for link in root.iter("link"):
        for v in link.findall("visual"):
            link.remove(v)
        for c in link.findall("collision"):
            if c.find("geometry/mesh") is not None:
                link.remove(c)
    return ET.tostring(root, encoding="unicode")


def load_spec(path: Path) -> mujoco.MjSpec:
    """
    Reads an MJCF or URDF file as a spec with one root body that has a free joint.
    """
    path = Path(path)
    if ET.parse(path).getroot().tag == "robot":
        spec = mujoco.MjSpec.from_string(_strip_urdf(path))
    else:
        spec = mujoco.MjSpec.from_file(str(path))
    spec.compiler.fusestatic = True
    roots = list(spec.worldbody.bodies)
    if len(roots) != 1:
        raise StructureError(f"expected one root body, found {[b.name for b in roots]}")
    if not roots[0].joints:
        roots[0].add_freejoint()
    return spec


def load(path: Path, *, armature: float | None = None, damping: float | None = None,
         foot: str | None = None, disable: int = 0) -> Robot:
    """
    Compiles 'path' (MJCF or URDF) and finds the quadruped structure.

    'armature', 'damping' override every leg joint (URDF has no armature).
    'foot' names the foot geom or site, with '{leg}' for the leg name; by
    default the sphere geom on the calf farthest from the knee, else the
    farthest site. 'disable' is OR-ed into 'opt.disableflags'.
    """
    return from_spec(load_spec(path), Path(path), armature=armature, damping=damping, foot=foot, disable=disable)


def from_spec(spec: mujoco.MjSpec, source: Path, *, armature: float | None = None, damping: float | None = None,
              foot: str | None = None, disable: int = 0) -> Robot:
    """
    Does the same as 'load' for a spec from 'load_spec', possibly edited.
    """
    for j in spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_HINGE:
            if armature is not None:
                j.armature = armature
            if damping is not None:
                j.damping = [damping, 0.0, 0.0]  # polynomial: linear term only
    m = spec.compile()
    m.opt.disableflags |= int(disable)
    _check_forces(m)
    return Robot(Path(source), m, *_structure(m, foot))


def _check_forces(m: mujoco.MjModel) -> None:
    """
    Passive forces that peach::featherstone::quadruped does not model.
    """
    if m.jnt_stiffness.any():
        raise StructureError("joint springs (stiffness) are not modelled by peach::featherstone::quadruped")
    if hasattr(m, "dof_dampingpoly") and np.asarray(m.dof_dampingpoly).any():
        raise StructureError("nonlinear (polynomial) joint damping is not modelled by peach::featherstone::quadruped")
    if m.body_gravcomp.any():
        raise StructureError("gravity compensation is not modelled by peach::featherstone::quadruped")


def _structure(m: mujoco.MjModel, foot: str | None) -> tuple[int, list[Leg]]:
    """
    Returns the base body and the legs, or raises 'StructureError' when the model is not a quadruped.
    """
    if m.nbody != 14 or m.nv != 18 or m.nq != 19 or m.njnt != 13:
        raise StructureError(f"need 14 bodies (world, base, 12 leg bodies) and 13 joints after fusing static bodies; got nbody {m.nbody}, njnt {m.njnt}, nv {m.nv}")
    base = 1
    if m.body_parentid[base] != 0 or m.jnt_type[m.body_jntadr[base]] != mujoco.mjtJoint.mjJNT_FREE:
        raise StructureError("body 1 must be the floating base, child of the world, with a free joint")
    children = {b: [c for c in range(m.nbody) if m.body_parentid[c] == b and c != b] for b in range(m.nbody)}
    hips = children[base]
    if len(hips) != 4:
        raise StructureError(f"the base must have 4 child bodies (hips), found {len(hips)}")
    legs = []
    for hip in hips:
        chain = [hip]
        while children[chain[-1]]:
            if len(children[chain[-1]]) != 1:
                raise StructureError(f"body {m.body(chain[-1]).name} has several children: not a serial leg")
            chain.append(children[chain[-1]][0])
        if len(chain) != 3:
            raise StructureError(f"leg from {m.body(hip).name} has {len(chain)} bodies, need 3")
        joints = []
        for b in chain:
            if m.body_jntnum[b] != 1 or m.jnt_type[m.body_jntadr[b]] != mujoco.mjtJoint.mjJNT_HINGE:
                raise StructureError(f"body {m.body(b).name} must have exactly one hinge joint")
            joints.append(m.body_jntadr[b])
        dofs = tuple(int(m.jnt_dofadr[j]) for j in joints)
        legs.append((chain, joints, dofs))
    legs.sort(key=lambda leg: leg[2][0])
    out = []
    for i, (chain, joints, dofs) in enumerate(legs):
        if dofs != (6 + 3 * i, 7 + 3 * i, 8 + 3 * i) or tuple(chain) != (2 + 3 * i, 3 + 3 * i, 4 + 3 * i):
            raise StructureError("each leg's bodies and joints must be consecutive (hip, thigh, calf), base first, in depth-first order")
        name = _leg_name([m.joint(j).name for j in joints], m.body(chain[0]).name, i)
        out.append(Leg(name, tuple(chain), tuple(joints), dofs, _foot(m, chain[2], joints[2], name, foot)))
    return base, out


def _leg_name(joint_names: list[str], hip_name: str, i: int) -> str:
    """
    Returns the common prefix of the joint names, else the hip body name, else 'leg' and the index.
    """
    prefix = joint_names[0]
    for n in joint_names[1:]:
        while not n.startswith(prefix):
            prefix = prefix[:-1]
    prefix = prefix.rstrip("_-. ")
    return prefix or hip_name or f"leg{i}"


def _foot(m: mujoco.MjModel, calf: int, knee: int, leg: str, pattern: str | None) -> Foot:
    """
    Returns the foot of a leg from the name pattern, or from the geoms and sites of the calf.
    """
    if pattern is not None:
        name = pattern.format(leg=leg)
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        if g >= 0 and m.geom_bodyid[g] == calf:
            return Foot("geom", g, float(m.geom_size[g, 0]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE else 0.0)
        s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)
        if s >= 0 and m.site_bodyid[s] == calf:
            return Foot("site", s, 0.0)
        raise StructureError(f"no geom or site '{name}' on the calf of leg {leg}")
    anchor = m.jnt_pos[knee]
    spheres = [g for g in range(m.ngeom) if m.geom_bodyid[g] == calf and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    if spheres:
        g = max(spheres, key=lambda g: np.linalg.norm(m.geom_pos[g] - anchor))
        return Foot("geom", g, float(m.geom_size[g, 0]))
    sites = [s for s in range(m.nsite) if m.site_bodyid[s] == calf]
    if sites:
        return Foot("site", max(sites, key=lambda s: np.linalg.norm(m.site_pos[s] - anchor)), 0.0)
    raise StructureError(f"no sphere geom or site on the calf of leg {leg}: pass --foot")


def torque_limit(m: mujoco.MjModel, joint: int) -> float:
    """
    Torque limit of a joint: its actuator's 'ctrlrange x gear' (motor) or
    'forcerange', else its 'actuatorfrcrange', else infinite.
    """
    limits = []
    for a in range(m.nu):
        if m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT or m.actuator_trnid[a, 0] != joint:
            continue
        if m.actuator_forcelimited[a]:
            limits.append(np.abs(m.actuator_forcerange[a]).max())
        motor = m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE and m.actuator_dyntype[a] == mujoco.mjtDyn.mjDYN_NONE
        if motor and m.actuator_ctrllimited[a]:
            limits.append(np.abs(m.actuator_ctrlrange[a]).max() * abs(m.actuator_gear[a, 0]) * abs(m.actuator_gainprm[a, 0]))
    if not limits and m.jnt_actfrclimited[joint]:
        limits.append(np.abs(m.jnt_actfrcrange[joint]).max())
    return min(limits) if limits else np.inf


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """
    Rotation matrix of the quaternion 'q' (w, x, y, z).
    """
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, q)
    return r.reshape(3, 3)


@dataclass
class DynamicsBody:
    """
    One body in dynamics frames.
    """

    offset: np.ndarray  # origin in the parent's dynamics frame
    axis: np.ndarray  # joint axis in its own dynamics frame
    mass: float
    h: np.ndarray  # first moment about the dynamics origin
    ibar: np.ndarray  # 3x3 rotational inertia about the dynamics origin
    rotation: np.ndarray  # C: MuJoCo body frame to dynamics frame
    anchor: np.ndarray  # joint anchor in MuJoCo body coordinates
    axis_error: float = 0.0  # |axis - expected| before snapping


def dynamics_frames(robot: Robot, axis_tolerance: float = 1e-4) -> tuple[DynamicsBody, list[list[DynamicsBody]]]:
    """
    Base and leg bodies in dynamics frames (see the module docs). A joint axis
    within 'axis_tolerance' of the expected one (rounding in the model file)
    is snapped to it; 'axis_error' records the deviation.
    """
    m = robot.model

    def inertia(b: int, rotation: np.ndarray, anchor: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """
        Returns the mass, first moment, and rotational inertia of body 'b' about its dynamics origin.
        """
        mass = float(m.body_mass[b])
        c = rotation @ (m.body_ipos[b] - anchor)
        q = quat_to_mat(m.body_iquat[b])
        i_com = rotation @ q @ np.diag(m.body_inertia[b]) @ q.T @ rotation.T
        return mass, mass * c, i_com + mass * (c @ c * np.eye(3) - np.outer(c, c))

    base_mass, base_h, base_ibar = inertia(robot.base, np.eye(3), np.zeros(3))
    base = DynamicsBody(np.zeros(3), np.zeros(3), base_mass, base_h, base_ibar, np.eye(3), np.zeros(3))
    legs = []
    for leg in robot.legs:
        parent_rot, parent_anchor = np.eye(3), np.zeros(3)
        bodies = []
        for k, (b, j) in enumerate(zip(leg.bodies, leg.joints)):
            q_body = quat_to_mat(m.body_quat[b])
            rotation = parent_rot @ q_body  # MuJoCo body frame -> dynamics (base-parallel) frame
            anchor = m.jnt_pos[j]
            offset = parent_rot @ (m.body_pos[b] + q_body @ anchor - parent_anchor)
            axis = rotation @ m.jnt_axis[j]
            axis_error = float(np.linalg.norm(axis - SEGMENT_AXIS[k]))
            if axis_error > axis_tolerance:
                hint = " (a negative axis: the joint angle has the opposite sign)" if np.dot(axis, SEGMENT_AXIS[k]) < -0.99 else ""
                raise StructureError(
                    f"{m.joint(j).name}: axis {np.round(axis, 6)} in the base-parallel frame; "
                    f"peach::featherstone::quadruped needs {SEGMENT_AXIS[k]} for the {SEGMENTS[k]} joint{hint}")
            mass, h, ibar = inertia(b, rotation, anchor)
            bodies.append(DynamicsBody(offset, SEGMENT_AXIS[k].copy(), mass, h, ibar, rotation, anchor, axis_error))
            parent_rot, parent_anchor = rotation, anchor
        legs.append(bodies)
    return base, legs


def foot_point(robot: Robot, leg: Leg, calf: DynamicsBody) -> np.ndarray:
    """
    Foot point in the calf's dynamics frame.
    """
    m = robot.model
    pos = m.geom_pos[leg.foot.id] if leg.foot.kind == "geom" else m.site_pos[leg.foot.id]
    return calf.rotation @ (pos - calf.anchor)
