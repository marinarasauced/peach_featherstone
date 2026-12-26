
"""
Writes the C++ model header of a quadruped from an MJCF or URDF file.

The file is compiled with MuJoCo ('robot.py'); the compiled model is the only
source of the numbers: body offsets, joint axes, inertias (moved to each
body's dynamics frame), armature, damping, torque limits, joint ranges, foot
point. The script checks every structural assumption of 'peach::featherstone::quadruped::Bodies'
and stops with a message if one fails.

Usage:
  python tools/main.py export path/to/go2.xml       # -> models/go2.cuh
  python tools/main.py export ROBOT.urdf --name A1 [--out-dir DIR] \
      [--armature 0.01] [--damping 0.5] [--foot "{leg}_foot"] [--home-key home] \
      [--axis-tolerance 1e-4]

Torque limits: a joint actuator's 'ctrlrange x gear' (motor) or
'forcerange', else the joint's 'actuatorfrcrange' (URDF 'effort'), else
none (infinite). Home pose: the keyframe '--home-key' if present, else
'qpos0'.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import re
import subprocess
from pathlib import Path

import mujoco
import numpy as np

from . import header
from .common import GENERATED_DIR, ROOT, model_file, module_name
from .index import write_index
from .legs import leg_order
from .robot import DynamicsBody, Robot, StructureError, dynamics_frames, foot_point, load, torque_limit


def lit(x: float) -> str:
    """
    C++ float literal that round-trips the float32 value of x.
    """
    x = float(x)
    if np.isinf(x):
        return "INFINITY" if x > 0 else "-INFINITY"
    f = np.float32(x)
    if f != 0 and abs(f) < 1e-4:
        s = np.format_float_scientific(f, unique=True, trim="0")
    else:
        s = np.format_float_positional(f, unique=True, trim="0")
    return s + "f"


def vector3(v: np.ndarray) -> str:
    """
    C++ initializer of a vector.
    """
    return f"{{{lit(v[0])}, {lit(v[1])}, {lit(v[2])}}}"


def symmetric3(s: np.ndarray) -> str:
    """
    C++ initializer of a symmetric 3 x 3 matrix, in the order xx, yy, zz, xy, xz, yz.
    """
    return f"{{{lit(s[0, 0])}, {lit(s[1, 1])}, {lit(s[2, 2])}, {lit(s[0, 1])}, {lit(s[0, 2])}, {lit(s[1, 2])}}}"


def rigid_inertia(body: DynamicsBody) -> str:
    """
    C++ initializer of the spatial inertia of 'body'.
    """
    return f"{{{lit(body.mass)}, {vector3(body.h)}, {symmetric3(body.ibar)}}}"


def source_info(path: Path) -> str:
    """
    Path, file hash, and git commit if any.

    The path is relative to this repository, otherwise to the parent of the file's git checkout
    (for example 'menagerie/unitree_go2/go2.xml'), otherwise the file's directory and name.
    No absolute path goes into the header.
    """
    path = Path(path).resolve()
    top = subprocess.run(["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if path.is_relative_to(ROOT):
        rel = path.relative_to(ROOT)
    elif top.returncode == 0:
        rel = path.relative_to(Path(top.stdout.strip()).resolve().parent)
    else:
        rel = Path(path.parent.name) / path.name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    commit = subprocess.run(["git", "-C", str(path.parent), "rev-parse", "HEAD"], capture_output=True, text=True)
    git = f", git commit `{commit.stdout.strip()}`" if commit.returncode == 0 else ""
    return f"`{rel}` (sha256 `{digest}...`{git})"


def array3(items: list[str]) -> str:
    """
    C++ initializer of an array of 'items'.
    """
    return "{" + ", ".join(items) + "}"


def generate(robot: Robot, name: str, home_key: str, axis_tolerance: float, order: list[int]) -> str:
    """
    Text of the model header of 'robot' with the legs in 'order'.
    """
    m = robot.model
    base, legs = dynamics_frames(robot, axis_tolerance)
    worst = max(b.axis_error for leg in legs for b in leg)
    if worst > 1e-12:
        print(f"  warning: joint axes snapped to the coordinate axes; largest deviation {worst:.1e}")
    robot_legs = [robot.legs[i] for i in order]
    legs = [legs[i] for i in order]
    leg_src = [
        header.leg(
            leg.name,
            array3([vector3(b.offset) for b in bodies]),
            [rigid_inertia(b) for b in bodies],
            array3([lit(m.dof_armature[d]) for d in leg.dofs]),
            array3([lit(m.dof_damping[d]) for d in leg.dofs]),
            vector3(foot_point(robot, leg, bodies[2])),
        )
        for leg, bodies in zip(robot_legs, legs)
    ]
    radius = {leg.foot.radius for leg in robot_legs}
    if len(radius) != 1:
        raise StructureError(f"feet have different radii: {sorted(radius)}")
    torque = [array3([lit(torque_limit(m, j)) for j in leg.joints]) for leg in robot_legs]
    ranges = [
        array3([
            array3([lit(m.jnt_range[j, 0]), lit(m.jnt_range[j, 1])]) if m.jnt_limited[j] else array3(["-INFINITY", "INFINITY"])
            for j in leg.joints
        ])
        for leg in robot_legs
    ]
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, home_key)
    qpos = m.key_qpos[key] if key >= 0 else m.qpos0
    home_positions = np.concatenate([qpos[:7]] + [qpos[7 + 3 * i:10 + 3 * i] for i in order])

    return header.render(
        name=name,
        source=source_info(robot.source),
        mujoco_version=mujoco.__version__,
        space=module_name(name),
        bodies=header.bodies(rigid_inertia(base), leg_src),
        leg_names=", ".join(f'"{leg.name}"' for leg in robot_legs),
        mujoco_leg=", ".join(str(i) for i in order),
        joint_names=", ".join("{" + ", ".join(f'"{m.joint(j).name}"' for j in leg.joints) + "}" for leg in robot_legs),
        total_mass=lit(mujoco.mj_getTotalmass(m)),
        gravity=vector3(m.opt.gravity),
        foot_radius=lit(radius.pop()),
        torque=array3(torque),
        ranges=array3(ranges),
        home_source=f"keyframe `{home_key}`" if key >= 0 else "`qpos0` (no keyframe `" + home_key + "`)",
        home_positions=", ".join(lit(x) for x in home_positions),
    )


def add_arguments(ap: argparse.ArgumentParser) -> None:
    """
    Adds the options of the 'export' command.
    """
    ap.add_argument("model", type=Path, help="MJCF or URDF file of the robot")
    ap.add_argument("--name", default="Go2", help="model name : file and namespace <name> in lower case ('Unitree Go2' -> unitree_go2.cuh, namespace unitree_go2)")
    ap.add_argument("--out-dir", type=Path, default=GENERATED_DIR, help="directory of the generated model headers ; the model goes to <out-dir>/<name>.cuh and <out-dir>/../models.cuh includes every model")
    ap.add_argument("--armature", type=float, help="rotor inertia of every leg joint (overrides the file)")
    ap.add_argument("--damping", type=float, help="viscous damping of every leg joint (overrides the file)")
    ap.add_argument("--foot", help="foot geom or site name, '{leg}' for the leg name (default: auto)")
    ap.add_argument("--home-key", default="home", help="keyframe of the home pose")
    ap.add_argument("--leg-order", help="leg order of the model, for example FR,FL,RR,RL (Unitree SDK) ; default : the file's order")
    ap.add_argument("--axis-tolerance", type=float, default=1e-4, help="largest joint-axis deviation that is snapped to the coordinate axis")
    ap.add_argument("--check", action="store_true", help="compare with the model header in --out-dir instead of writing it ; exit status 1 when they differ. The MuJoCo version and the git commit in the header are ignored, the hash of the source file is not")


def check(out: Path, text: str) -> None:
    """
    Exit with status 1 and the differences when the file 'out' is not what the generator writes.
    """
    old = out.read_text() if out.exists() else ""
    source = lambda t: next((line for line in t.split("\n") if " constants from " in line), "")
    sha = lambda t: (re.search(r"sha256 `(\w+)", source(t)) or [None, None])[1]
    body = lambda t: [line for line in t.split("\n") if line != source(t)]
    drift = [f"hash of the source file : {sha(old)} in the file, {sha(text)} now"] if sha(old) != sha(text) else []
    drift += list(difflib.unified_diff(body(old), body(text), "file", "now", lineterm="", n=0))
    if drift:
        raise SystemExit(f"{out} is out of date :\n" + "\n".join(drift[:40]))
    print(f"{out} is up to date")


def run(args: argparse.Namespace) -> None:
    """
    Writes the model header of 'args.model', or compares it with the file when 'args.check' is set.
    """
    out = args.out_dir / f"{module_name(args.name)}.cuh"
    model = model_file(args.model)
    try:
        robot = load(model, armature=args.armature, damping=args.damping, foot=args.foot)
        order = leg_order(robot, args.leg_order)
        text = generate(robot, args.name, args.home_key, args.axis_tolerance, order)
    except StructureError as e:
        raise SystemExit(f"{model}: {e}")
    if args.check:
        check(out, text)
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    names = write_index(args.out_dir)
    m = robot.model
    print(f"wrote {out} ; {args.out_dir.parent / 'models.cuh'} includes {', '.join(names)}")
    print(f"  legs {[robot.legs[i].name for i in order]}, total mass {mujoco.mj_getTotalmass(m):.6g} kg, "
          f"feet: {[f'{robot.legs[i].foot.kind} {robot.legs[i].foot.id}' for i in order]}")
    if not m.dof_armature[6:].any():
        print("  note: armature is 0 in the model (URDF has none); pass --armature for rotor inertia")
