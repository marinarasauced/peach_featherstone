"""
model.py

Date : 2026-12-26
Created by : Marina NELSON

Reads peach_featherstone quadruped parameters, collision sphere layouts, and index arrays from a
Newton model with Unitree link names. Each world must hold one articulation with a free base and
legs FL, FR, RL, RR of hip, thigh, and calf revolute joints, plus optional fixed links that merge
into their moving parent.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging

import numpy as np
import newton

import newton_peach_ext as ext


_LOG = logging.getLogger(__name__)

PEACH_LEGS = ("FR", "FL", "RR", "RL")
SEGMENTS = ("hip", "thigh", "calf")
AXES = {
    "hip": np.array([1.0, 0.0, 0.0]),
    "thigh": np.array([0.0, 1.0, 0.0]),
    "calf": np.array([0.0, 1.0, 0.0]),
}
DEFAULT_HOME = {"hip": 0.0, "thigh": 0.8, "calf": -1.5}


def _short(label: str) -> str:
    return label.rsplit("/", 1)[-1]


def quat_rotate_xyzw(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Rotates vector ``v`` by unit quaternion ``q`` in XYZW order.

    Parameters
    ----------
    q : np.ndarray
        Unit quaternion ``[x, y, z, w]``.
    v : np.ndarray
        3-D vector to rotate.

    Returns
    -------
    np.ndarray
        Rotated 3-D vector.
    """
    x, y, z, w = q
    u = np.array([x, y, z])
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def quat_mul_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Multiplies two quaternions in XYZW order (``a * b``).

    Parameters
    ----------
    a : np.ndarray
        Left quaternion ``[x, y, z, w]``.
    b : np.ndarray
        Right quaternion ``[x, y, z, w]``.

    Returns
    -------
    np.ndarray
        Product quaternion ``[x, y, z, w]``.
    """
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def quat_matrix_xyzw(q: np.ndarray) -> np.ndarray:
    """
    Converts a unit quaternion in XYZW order to a 3 x 3 rotation matrix.

    Parameters
    ----------
    q : np.ndarray
        Unit quaternion ``[x, y, z, w]``.

    Returns
    -------
    np.ndarray
        Orthogonal 3 x 3 rotation matrix.
    """
    return np.stack([quat_rotate_xyzw(q, e) for e in np.eye(3)], axis=1)


@dataclass
class Transform:
    """Rigid transform with position ``p`` and unit quaternion ``q`` in XYZW order."""

    p: np.ndarray
    q: np.ndarray

    @staticmethod
    def of(x: np.ndarray) -> Transform:
        """
        Builds a transform from a 7-element Newton transform ``[x, y, z, qx, qy, qz, qw]``.

        Parameters
        ----------
        x : np.ndarray
            Newton transform array.

        Returns
        -------
        Transform
            Transform in float64 precision.
        """
        return Transform(np.asarray(x[:3], dtype=np.float64), np.asarray(x[3:7], dtype=np.float64))

    def __mul__(self, o: Transform) -> Transform:
        """Composes this transform with ``o`` (``self * o``)."""
        return Transform(self.p + quat_rotate_xyzw(self.q, o.p), quat_mul_xyzw(self.q, o.q))

    def inverse(self) -> Transform:
        """Returns the inverse transform."""
        qi = np.array([-self.q[0], -self.q[1], -self.q[2], self.q[3]])
        return Transform(-quat_rotate_xyzw(qi, self.p), qi)

    def is_rotation_identity(self, tol: float = 1.0e-4) -> bool:
        """Returns ``True`` if the rotation part is within ``tol`` of identity."""
        return abs(abs(self.q[3]) - 1.0) < tol


@dataclass
class Body:
    """Rigid body mass, center of mass, and rotational inertia about the center of mass."""

    mass: float
    com: np.ndarray
    inertia: np.ndarray

    def moved(self, x: Transform) -> Body:
        """Expresses this body's COM and inertia in the parent frame of transform ``x``."""
        r = quat_matrix_xyzw(x.q)
        return Body(self.mass, x.p + r @ self.com, r @ self.inertia @ r.T)

    def merged(self, o: Body) -> Body:
        """Merges another rigid body expressed in the same frame into this body."""
        m = self.mass + o.mass
        if m <= 0.0:
            return Body(0.0, np.zeros(3), np.zeros((3, 3)))
        c = (self.mass * self.com + o.mass * o.com) / m
        inertia = np.zeros((3, 3))
        for b in (self, o):
            d = b.com - c
            inertia += b.inertia + b.mass * (d @ d * np.eye(3) - np.outer(d, d))
        return Body(m, c, inertia)

    def params(self) -> list[float]:
        """Packs ``[mass, com_xyz, I_xx, I_yy, I_zz, I_xy, I_xz, I_yz]`` for the native builder."""
        i = self.inertia
        return [self.mass, *self.com.tolist(), i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]]


@dataclass
class Layout:
    """Per-world indices into Newton arrays and packed peach parameters (NumPy)."""

    world_count: int
    params: np.ndarray        # [world_count, PARAMS] float32
    free_q_start: np.ndarray  # [world_count] int32
    free_qd_start: np.ndarray # [world_count] int32
    leg_q: np.ndarray         # [world_count, 12] int32, peach order
    leg_qd: np.ndarray        # [world_count, 12] int32, peach order
    seg_body: np.ndarray      # [world_count, SEGMENTS] int32, Newton body of each moving segment or -1
    seg_com: np.ndarray       # [world_count, SEGMENTS, 3] float32, Newton body_com in segment frame
    slot_shape: np.ndarray    # [world_count, SLOTS] int32, Newton shape of each contact slot or -1
    spheres: np.ndarray       # [world_count, MAX_SPHERES, SPHERE_FLOATS] float32, body spheres besides the feet
    sphere_count: np.ndarray  # [world_count] int32
    ground_shape: int         # Newton shape of the terrain, or -1
    foot_radius: float

    @property
    def max_radius(self) -> float:
        """Largest collision sphere radius across all feet and body spheres."""
        r = self.spheres[..., 4].max() if self.spheres.size else 0.0
        return float(max(self.foot_radius, r))


def _numpy(model: newton.Model, name: str) -> np.ndarray | None:
    a = getattr(model, name, None)
    return None if a is None else a.numpy()


def _labels(model: newton.Model, kind: str) -> list[str]:
    labels = getattr(model, f"{kind}_label", None)
    if labels is None:
        labels = getattr(model, f"{kind}_key")
    return [str(s) for s in labels]


# Tuned Unitree Go2 body spheres: base frame x positions and sphere radii.
PEACH_BASE_X = (-0.16, 0.0, 0.16)
PEACH_BASE_RADIUS = 0.057
PEACH_THIGH_RADIUS = 0.03
PEACH_CALF_RADIUS = 0.018
PEACH_CALF_FRACTIONS = (0.5, 0.25, 0.75)


def shape_spheres(
    gtype: int,
    scale: np.ndarray,
    x: Transform,
    spacing: float,
    cap: int,
) -> list[tuple[np.ndarray, float]]:
    """
    Fits spheres along the long axis of a collision shape in the frame of ``x``.

    For ``BOX`` shapes the sphere radius is the larger of the two cross-section half-extents
    (enclosing cross-section, which matches the Unitree Go2 torso radius). On wide, thin boxes
    this overestimates thickness and can trigger early belly contacts.

    Parameters
    ----------
    gtype : int
        ``newton.GeoType`` integer value.
    scale : np.ndarray
        Shape scale / half-extents array.
    x : Transform
        Shape transform in the owning moving segment frame.
    spacing : float
        Maximum distance between neighboring sphere centers in sphere radii.
    cap : int
        Maximum number of spheres placed along the shape.

    Returns
    -------
    list[tuple[np.ndarray, float]]
        List of ``(center_xyz, radius)`` pairs in the owning segment frame.
    """
    g = newton.GeoType
    if gtype == int(g.SPHERE):
        return [(x.p.copy(), float(scale[0]))]
    if gtype in (int(g.CAPSULE), int(g.CYLINDER)):
        r, hh = float(scale[0]), float(scale[1])
        axis = np.array([0.0, 0.0, 1.0])
        half = hh if gtype == int(g.CAPSULE) else max(hh - r, 0.0)
    elif gtype == int(g.BOX):
        he = np.asarray(scale[:3], dtype=np.float64)
        a = int(np.argmax(he))
        axis = np.eye(3)[a]
        r = float(max(he[i] for i in range(3) if i != a))
        half = max(float(he[a]) - r, 0.0)
    else:
        raise ValueError(f"peach body spheres support SPHERE, CAPSULE, CYLINDER and BOX shapes, not type {gtype}")
    n = 1 if half <= 0.0 else min(cap, int(np.ceil(2.0 * half / (spacing * r))) + 1)
    ts = [0.0] if n == 1 else np.linspace(-half, half, n)
    return [(x.p + quat_rotate_xyzw(x.q, axis * t), r) for t in ts]


def read_layout(
    model: newton.Model,
    friction_combine: str = "max",
    home: dict[str, float] | None = None,
    body_spheres: str = "shapes",
    sphere_spacing: float = 1.5,
    spheres_per_shape: int = 3,
    calf_spheres: int = 1,
    skip_visual_only_shapes: bool = True,
) -> Layout:
    """
    Reads the peach parameters and index arrays of every world in a Newton model.

    Parameters
    ----------
    model : newton.Model
        Newton model containing one Unitree-style quadruped per world.
    friction_combine : str, optional
        How foot and ground friction combine: ``"max"``, ``"multiply"``, or ``"foot"``.
    home : dict[str, float] | None, optional
        Default joint angles per segment used when a world's ``joint_q`` is absent or all zero.
    body_spheres : str, optional
        ``"shapes"`` fits spheres to collision shapes, ``"peach"`` uses the tuned Go2 spheres, and
        ``"none"`` keeps the feet only.
    sphere_spacing : float, optional
        Largest distance between neighboring sphere centers in radii (``"shapes"`` mode).
    spheres_per_shape : int, optional
        Maximum spheres placed per collision shape (``"shapes"`` mode).
    calf_spheres : int, optional
        Number of spheres per calf (``"peach"`` mode).
    skip_visual_only_shapes : bool, optional
        Skip shapes without ``ShapeFlags.COLLIDE_SHAPES`` in ``"shapes"`` mode.

    Returns
    -------
    Layout
        Packed per-world parameter and index arrays ready for upload to CUDA.
    """
    home = DEFAULT_HOME if home is None else home
    world_count = int(model.world_count)
    body_world = _numpy(model, "body_world")
    joint_world = _numpy(model, "joint_world")
    blabels = [_short(s) for s in _labels(model, "body")]
    jlabels = [_short(s) for s in _labels(model, "joint")]
    slabels = [_short(s) for s in _labels(model, "shape")]
    jtype = _numpy(model, "joint_type")
    jparent = _numpy(model, "joint_parent")
    jchild = _numpy(model, "joint_child")
    xp = _numpy(model, "joint_X_p")
    xc = _numpy(model, "joint_X_c")
    q_start = _numpy(model, "joint_q_start")
    qd_start = _numpy(model, "joint_qd_start")
    axis = _numpy(model, "joint_axis")
    armature = _numpy(model, "joint_armature")
    damping = _numpy(model, "joint_damping")
    lower = _numpy(model, "joint_limit_lower")
    upper = _numpy(model, "joint_limit_upper")
    effort = _numpy(model, "joint_effort_limit")
    velocity_limit = _numpy(model, "joint_velocity_limit")
    mass = _numpy(model, "body_mass")
    com = _numpy(model, "body_com")
    inertia = _numpy(model, "body_inertia")
    gravity = np.asarray(_numpy(model, "gravity"), dtype=np.float64).reshape(-1, 3)
    shape_body = _numpy(model, "shape_body")
    shape_type = _numpy(model, "shape_type")
    shape_scale = _numpy(model, "shape_scale")
    shape_xf = _numpy(model, "shape_transform")
    shape_mu = _numpy(model, "shape_material_mu")
    joint_q0 = _numpy(model, "joint_q")
    shape_flags = _numpy(model, "shape_flags")
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)

    colliding_ground = [
        s for s in range(model.shape_count)
        if int(shape_body[s]) < 0 and (shape_flags is None or bool(int(shape_flags[s]) & collide))
    ]
    if len(colliding_ground) > 1:
        _LOG.warning(
            "found %d colliding static ground shapes; using shape %d and ignoring the rest",
            len(colliding_ground),
            colliding_ground[0],
        )
    ground_shape = colliding_ground[0] if colliding_ground else -1
    ground_mu = float(shape_mu[ground_shape]) if (ground_shape >= 0 and shape_mu is not None) else 1.0

    first_shape: dict[int, int] = {}
    body_shapes: dict[int, list[int]] = {}
    # A visualizer adds visual-only shapes (no COLLIDE_SHAPES) before the collision shapes, so pick collision shapes first.
    any_shape: dict[int, int] = {}
    for s in range(model.shape_count):
        b = int(shape_body[s])
        if b < 0:
            continue
        any_shape.setdefault(b, s)
        collides = shape_flags is None or bool(int(shape_flags[s]) & collide)
        if collides:
            first_shape.setdefault(b, s)
        if collides or not skip_visual_only_shapes:
            body_shapes.setdefault(b, []).append(s)
    for b, s in any_shape.items():
        first_shape.setdefault(b, s)

    params = np.zeros((world_count, ext.PARAMS), dtype=np.float32)
    free_q_start = np.zeros(world_count, dtype=np.int32)
    free_qd_start = np.zeros(world_count, dtype=np.int32)
    leg_q = np.zeros((world_count, 12), dtype=np.int32)
    leg_qd = np.zeros((world_count, 12), dtype=np.int32)
    seg_body = np.full((world_count, ext.SEGMENTS), -1, dtype=np.int32)
    seg_com = np.zeros((world_count, ext.SEGMENTS, 3), dtype=np.float32)
    slot_shape = np.full((world_count, ext.SLOTS), -1, dtype=np.int32)
    spheres = np.zeros((world_count, ext.MAX_SPHERES, ext.SPHERE_FLOATS), dtype=np.float32)
    spheres[..., 0] = -1.0
    sphere_count = np.zeros(world_count, dtype=np.int32)
    foot_radius: float | None = None

    if world_count == 1 and joint_world is not None and body_world is not None and np.all(joint_world == -1):
        # Single-world scene built without add_world() (e.g. newtonian): entities live in global world -1.
        world_ids: tuple[int, ...] = (-1,)
    else:
        world_ids = tuple(range(world_count))

    for w, wid in enumerate(world_ids):
        joints = [int(j) for j in np.nonzero(joint_world == wid)[0]]
        by_child = {int(jchild[j]): j for j in joints}
        bodies = {blabels[b]: int(b) for b in np.nonzero(body_world == wid)[0]}
        jnames = {jlabels[j]: j for j in joints}

        free = [j for j in joints if int(jtype[j]) == int(newton.JointType.FREE)]
        if len(free) != 1:
            raise ValueError(f"world {w}: expected one free joint, found {len(free)}")
        base = int(jchild[free[0]])
        xp_free = Transform.of(xp[free[0]])
        xc_free = Transform.of(xc[free[0]])
        if not (
            xp_free.is_rotation_identity()
            and xc_free.is_rotation_identity()
            and np.allclose(xp_free.p, 0.0)
            and np.allclose(xc_free.p, 0.0)
        ):
            raise ValueError(f"world {w}: the free joint frames must be identity")
        free_q_start[w] = q_start[free[0]]
        free_qd_start[w] = qd_start[free[0]]

        def own(b: int) -> Body:
            return Body(float(mass[b]), com[b].astype(np.float64), inertia[b].astype(np.float64))

        def x_in_parent(j: int) -> Transform:
            return Transform.of(xp[j]) * Transform.of(xc[j]).inverse()

        # Fixed links merge into their nearest moving ancestor.
        merged: dict[int, Body] = {}
        fixed_in: dict[int, tuple[int, Transform]] = {}
        for b in bodies.values():
            x = Transform(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
            a = b
            while a in by_child and int(jtype[by_child[a]]) == int(newton.JointType.FIXED):
                x = x_in_parent(by_child[a]) * x
                a = int(jparent[by_child[a]])
            if a != b:
                fixed_in[b] = (a, x)
        for b in bodies.values():
            if b not in fixed_in:
                merged[b] = own(b)
        for b, (a, x) in fixed_in.items():
            merged[a] = merged[a].merged(own(b).moved(x))

        g = gravity[min(w, len(gravity) - 1)]
        params[w, :ext.BODY_PARAMS] = merged[base].params()
        params[w, ext.PARAM_GRAVITY:ext.PARAM_GRAVITY + 3] = g
        params[w, ext.PARAM_NEWTON_COM:ext.PARAM_NEWTON_COM + 3] = com[base]
        seg_body[w, 0] = base
        seg_com[w, 0] = com[base]
        segment_of = {base: 0}
        feet: set[int] = set()
        foot_shapes: set[int] = set()

        # Preserve explicit joint_q poses even if individual joints are 0.0; only fall back if all 12 are zero or absent.
        use_model_q0 = False
        if joint_q0 is not None:
            world_leg_qs = [
                float(joint_q0[int(q_start[jnames[f"{leg}_{seg}_joint"]])])
                for leg in PEACH_LEGS
                for seg in SEGMENTS
                if f"{leg}_{seg}_joint" in jnames
            ]
            use_model_q0 = any(q != 0.0 for q in world_leg_qs)

        mus: list[float] = []
        for l, leg in enumerate(PEACH_LEGS):
            o = ext.BODY_PARAMS + ext.LEG_PARAMS * l
            rest = o + ext.LEG_REST_BASE
            calf = -1
            for k, seg in enumerate(SEGMENTS):
                j = jnames.get(f"{leg}_{seg}_joint")
                if j is None:
                    raise ValueError(f"world {w}: no joint {leg}_{seg}_joint")
                if int(jtype[j]) != int(newton.JointType.REVOLUTE):
                    raise ValueError(f"world {w}: {leg}_{seg}_joint is not revolute")
                x = x_in_parent(j)
                if not x.is_rotation_identity():
                    raise ValueError(f"world {w}: {leg}_{seg} frame is rotated at q = 0, which peach does not support")
                d = int(qd_start[j])
                a = quat_rotate_xyzw(Transform.of(xp[j]).q, axis[d].astype(np.float64))
                if not np.allclose(a, AXES[seg], atol=1.0e-4):
                    raise ValueError(f"world {w}: {leg}_{seg}_joint axis {a} is not {AXES[seg]}")
                child = int(jchild[j])
                off = o + ext.LEG_OFFSETS_BASE + 3 * k
                bod = o + ext.LEG_BODIES_BASE + ext.BODY_PARAMS * k
                params[w, off:off + 3] = x.p
                params[w, bod:bod + ext.BODY_PARAMS] = merged[child].params()
                params[w, rest + ext.LEG_ARMATURE_OFFSET + k] = float(armature[d]) if armature is not None else 0.0
                params[w, rest + ext.LEG_DAMPING_OFFSET + k] = float(damping[d]) if damping is not None else 0.0
                params[w, rest + ext.LEG_LOWER_OFFSET + k] = float(lower[d]) if lower is not None else -np.inf
                params[w, rest + ext.LEG_UPPER_OFFSET + k] = float(upper[d]) if upper is not None else np.inf
                # Torque-speed curve of peach: the torque bound falls to zero at this speed; 0 turns it off.
                v = float(velocity_limit[d]) if velocity_limit is not None else 0.0
                v = v if np.isfinite(v) and v > 0.0 else 0.0
                params[w, rest + ext.LEG_VELOCITY_OFFSET + k] = v
                if effort is not None:
                    params[w, rest + ext.LEG_EFFORT_OFFSET + k] = float(effort[d])
                else:
                    params[w, rest + ext.LEG_EFFORT_OFFSET + k] = np.inf if v == 0.0 else 1.0e6
                q_idx = int(q_start[j])
                params[w, ext.PARAM_HOME_Q + 3 * l + k] = float(joint_q0[q_idx]) if use_model_q0 else home[seg]
                leg_q[w, 3 * l + k] = q_idx
                leg_qd[w, 3 * l + k] = d
                seg_idx = 1 + 3 * l + k
                segment_of[child] = seg_idx
                seg_body[w, seg_idx] = child
                seg_com[w, seg_idx] = com[child]
                if seg == "calf":
                    calf = child

            foot = bodies.get(f"{leg}_foot")
            if foot is not None and fixed_in.get(foot, (None,))[0] == calf:
                fs = first_shape.get(foot, -1)
                if fs < 0:
                    raise ValueError(f"world {w}: {leg}_foot has no collision shape")
                center = fixed_in[foot][1] * Transform.of(shape_xf[fs])
                feet.add(foot)
            else:
                # MJCF quadrupeds (e.g. Unitree Go1/Go2) attach the foot sphere directly on {leg}_calf.
                candidates = [
                    s for s in body_shapes.get(calf, [])
                    if int(shape_type[s]) == int(newton.GeoType.SPHERE)
                    and (shape_flags is None or bool(int(shape_flags[s]) & collide))
                ]
                named = [s for s in candidates if slabels[s] in (leg, f"{leg}_foot")]
                if len(named) == 1:
                    fs = named[0]
                elif not named and len(candidates) == 1:
                    fs = candidates[0]
                else:
                    raise ValueError(
                        f"world {w}: {leg}_foot must be fixed to {leg}_calf or attached as a colliding "
                        f"sphere shape on {leg}_calf"
                    )
                center = Transform.of(shape_xf[fs])
            r = float(shape_scale[fs][0])
            if foot_radius is None:
                foot_radius = r
            elif abs(r - foot_radius) > 1.0e-6:
                raise ValueError("all feet must have the same radius")
            params[w, rest + ext.LEG_FOOT_OFFSET:rest + ext.LEG_FOOT_OFFSET + 3] = center.p
            slot_shape[w, ext.SLOT_FOOT + l] = fs
            foot_shapes.add(fs)
            mus.append(float(shape_mu[fs]) if shape_mu is not None else 1.0)

        table: list[tuple[int, np.ndarray, float, int]] = []
        if body_spheres == "shapes":
            identity = Transform(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
            for b in bodies.values():
                if b in feet:
                    continue
                owner, x = fixed_in.get(b, (b, identity))
                if owner not in segment_of:
                    raise ValueError(f"world {w}: body {blabels[b]} is not part of the base or a leg segment")
                for sh in body_shapes.get(b, []):
                    if sh in foot_shapes:
                        continue
                    for c, r in shape_spheres(int(shape_type[sh]), shape_scale[sh], x * Transform.of(shape_xf[sh]), sphere_spacing, spheres_per_shape):
                        table.append((segment_of[owner], c, r, sh))
        elif body_spheres == "peach":
            for px in PEACH_BASE_X:
                table.append((0, np.array([px, 0.0, 0.0]), PEACH_BASE_RADIUS, first_shape.get(base, -1)))
            for l, leg in enumerate(PEACH_LEGS):
                o = ext.BODY_PARAMS + ext.LEG_PARAMS * l
                knee = params[w, o + ext.LEG_OFFSETS_BASE + 6:o + ext.LEG_OFFSETS_BASE + 9].astype(np.float64)
                foot_off = o + ext.LEG_REST_BASE + ext.LEG_FOOT_OFFSET
                foot_in_calf = params[w, foot_off:foot_off + 3].astype(np.float64)
                thigh_body = int(jchild[jnames[f"{leg}_thigh_joint"]])
                calf_body = int(jchild[jnames[f"{leg}_calf_joint"]])
                for c in (0.5 * knee, knee):
                    table.append((2 + 3 * l, c, PEACH_THIGH_RADIUS, first_shape.get(thigh_body, -1)))
                for f in PEACH_CALF_FRACTIONS[:calf_spheres]:
                    table.append((3 + 3 * l, f * foot_in_calf, PEACH_CALF_RADIUS, first_shape.get(calf_body, -1)))
        elif body_spheres != "none":
            raise ValueError(f"body_spheres must be 'shapes', 'peach' or 'none', not {body_spheres!r}")
        if len(table) > ext.MAX_SPHERES:
            raise ValueError(f"world {w}: {len(table)} body spheres > MAX_SPHERES {ext.MAX_SPHERES}; raise sphere_spacing or lower spheres_per_shape")
        for i, (seg, c, r, sh) in enumerate(table):
            spheres[w, i] = [seg, *c, r]
            slot_shape[w, ext.SLOT_SPHERE + i] = sh
        sphere_count[w] = len(table)

        foot_mu = float(np.mean(mus))
        params[w, ext.PARAM_FOOT_RADIUS] = foot_radius
        if friction_combine == "max":
            params[w, ext.PARAM_FRICTION] = max(foot_mu, ground_mu)
        elif friction_combine == "multiply":
            params[w, ext.PARAM_FRICTION] = foot_mu * ground_mu
        elif friction_combine == "foot":
            params[w, ext.PARAM_FRICTION] = foot_mu
        else:
            raise ValueError(f"friction_combine must be 'max', 'multiply' or 'foot', not {friction_combine!r}")

    return Layout(
        world_count,
        params,
        free_q_start,
        free_qd_start,
        leg_q,
        leg_qd,
        seg_body,
        seg_com,
        slot_shape,
        spheres,
        sphere_count,
        ground_shape,
        float(foot_radius or 0.0),
    )
