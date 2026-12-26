
"""
Shared setup of the scripts: paths, MuJoCo options, model names.
"""

from __future__ import annotations

import re
from pathlib import Path

import mujoco

# This file is tools/modules/common.py : the root of the repository is two directories above it.
ROOT = Path(__file__).resolve().parents[2]
# Generated model headers, one per exported model, and their index models.cuh.
GENERATED_DIR = ROOT / "include" / "peach_featherstone" / "quadruped" / "models"

# Features that are constraints in MuJoCo (not forces): off in every case.
DISABLED = (
    mujoco.mjtDisableBit.mjDSBL_CONTACT
    | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    | mujoco.mjtDisableBit.mjDSBL_LIMIT
    | mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS
    | mujoco.mjtDisableBit.mjDSBL_ACTUATION
)


def model_file(
    path: Path,
) -> Path:
    """
    The MJCF or URDF file 'path', resolved ; stops with a message if it is not a file.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"{path} : no such model file")
    return path


def module_name(
    name: str,
) -> str:
    """
    C++ namespace (and file) name of the model name 'name' : lower case, '_' between words, for example 'Unitree Go2' -> 'unitree_go2'.
    """
    module = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()
    if not module or module[0].isdigit():
        raise SystemExit(f"--name {name!r} : the model name must start with a letter")
    return module
