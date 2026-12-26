
"""
Self-test of the model generator's frame handling ('robot.dynamics_frames').

A "scrambled" Go2: every leg body frame gets a random rotation and a random
origin shift, and everything attached to the body (joint, inertia, geoms,
sites, child bodies) is re-expressed in the new frame. The physics does not
change, so:

1. MuJoCo gives the same 'qacc' for both models (the scrambling is right);
2. the generator gives the same dynamics model for both (its frame handling is
   right): offsets, inertias, axes and foot points to 1e-12.

The scrambled frames have joint anchors away from the body origin and joint
axes along no coordinate axis, which the Menagerie Go2 does not exercise.

Usage: python tools/main.py selftest path/to/go2.xml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from .common import DISABLED, model_file
from .robot import foot_point, from_spec, load, load_spec, dynamics_frames, quat_to_mat


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Product of the quaternions 'a' and 'b'.
    """
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def conj(q: np.ndarray) -> np.ndarray:
    """
    Conjugate of the quaternion 'q'.
    """
    return q * np.array([1, -1, -1, -1])


def scrambled_go2(path: Path, rng: np.random.Generator) -> mujoco.MjSpec:
    """
    The Go2 of the file 'path' with every leg body frame moved and rotated (compiled
    directly: an XML round trip would round the numbers).
    """
    spec = load_spec(path)
    for body in spec.bodies:
        if not body.joints or body.joints[0].type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        d = rng.uniform(-0.05, 0.05, 3)
        qt = quat_to_mat(q).T
        # New frame: old frame * translate(d) * rotate(q). Coordinates in the
        # new frame: p' = Q^T (p - d), orientations q' = conj(q) * q_old.
        body.pos = body.pos + quat_to_mat(body.quat) @ d
        body.quat = quat_mul(body.quat, q)
        body.ipos = qt @ (body.ipos - d)
        body.iquat = quat_mul(conj(q), body.iquat)
        for j in body.joints:
            j.pos = qt @ (j.pos - d)
            j.axis = qt @ j.axis
        for e in list(body.geoms) + list(body.sites):
            e.pos = qt @ (e.pos - d)
            e.quat = quat_mul(conj(q), e.quat)
        for child in body.bodies:
            child.pos = qt @ (child.pos - d)
            child.quat = quat_mul(conj(q), child.quat)
    return spec


def add_arguments(ap: argparse.ArgumentParser) -> None:
    """
    Adds the options of the 'selftest' command.
    """
    ap.add_argument("model", type=Path, help="MJCF file of the Go2 (MuJoCo Menagerie unitree_go2/go2.xml)")


def run(args: argparse.Namespace) -> None:
    """
    Compares the original and the scrambled model in MuJoCo and in the generator.
    """
    rng = np.random.default_rng(7)
    path = model_file(args.model)
    original = load(path, disable=int(DISABLED))
    scrambled = from_spec(scrambled_go2(path, rng), path, disable=int(DISABLED))

    # 1. Same physics in MuJoCo.
    m0, m1 = original.model, scrambled.model
    assert not np.allclose(m1.body_quat[2:], m0.body_quat[2:]), "frames were not scrambled"
    d0, d1 = mujoco.MjData(m0), mujoco.MjData(m1)
    worst = 0.0
    for _ in range(20):
        q = rng.normal(size=4)
        qpos = np.concatenate([rng.normal(size=3), q / np.linalg.norm(q), rng.uniform(-2, 2, 12)])
        qvel = rng.normal(size=18) * 3
        tau = rng.normal(size=12) * 10
        for m, d in ((m0, d0), (m1, d1)):
            d.qpos[:] = qpos
            d.qvel[:] = qvel
            d.qfrc_applied[6:] = tau
            mujoco.mj_forward(m, d)
        worst = max(worst, np.abs(d1.qacc - d0.qacc).max() / max(np.abs(d0.qacc).max(), 1))
    assert worst < 1e-12, f"scrambled MuJoCo model differs: {worst:e}"
    print(f"MuJoCo qacc, scrambled against original: {worst:.1e}")

    # 2. Same dynamics model from the generator.
    base0, legs0 = dynamics_frames(original)
    base1, legs1 = dynamics_frames(scrambled)
    err = 0.0
    for a, b in [(base0, base1)] + [(x, y) for l0, l1 in zip(legs0, legs1) for x, y in zip(l0, l1)]:
        for f in ("offset", "axis", "h", "ibar"):
            err = max(err, np.abs(getattr(a, f) - getattr(b, f)).max())
        err = max(err, abs(a.mass - b.mass))
    for leg0, leg1, l0, l1 in zip(original.legs, scrambled.legs, legs0, legs1):
        err = max(err, np.abs(foot_point(original, leg0, l0[2]) - foot_point(scrambled, leg1, l1[2])).max())
    assert err < 1e-12, f"generator output differs: {err:e}"
    print(f"dynamics model, scrambled against original: {err:.1e}")
    print("ok")
