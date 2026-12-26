
"""
Leg order : the generated model can list the legs in another order than the
model file, for example the Unitree SDK order FR, FL, RR, RL (motors 0-2 FR hip,
thigh, calf ; 3-5 FL ; 6-8 RR ; 9-11 RL).

An order is a list 'order' with 'order[l]' the index of leg 'l' in the file's
(MuJoCo 'qpos') order. MuJoCo always runs in the file's order ; only the written
constants are reordered.
"""

from __future__ import annotations

from .robot import Robot, StructureError

# Leg order of the Unitree SDK (unitree_sdk2, unitree_legged_sdk).
UNITREE_SDK = "FR,FL,RR,RL"


def leg_order(
    robot: Robot,
    names: str | None,
) -> list[int]:
    """
    The order of the comma-separated leg names 'names' (the file's order if 'None').
    """
    file_names = [leg.name for leg in robot.legs]
    if names is None:
        return list(range(len(file_names)))
    wanted = [n.strip() for n in names.split(",")]
    if sorted(wanted) != sorted(file_names):
        raise StructureError(f"--leg-order {names} : name each leg of the model once, from {', '.join(file_names)}")
    return [file_names.index(n) for n in wanted]
