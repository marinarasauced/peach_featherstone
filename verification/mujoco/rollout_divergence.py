
"""
Rollouts of CPU MuJoCo with the sampled controls of the featherstone side: data/rollout_divergence/mujoco.csv.

The joints are PD servos with the featherstone gains and torque limits; the contact is the MuJoCo contact of each variant.
"""

from __future__ import annotations

from typing import Any

import os
from collections.abc import Callable
from pathlib import Path

import mujoco
import mujoco.rollout
import numpy as np

from files import write_csv
from scene import actuator_columns, full_state, home_data, knot_controls, read_controls, servo_model

REQUIRES = Path("data", "rollout_divergence", "controls.csv")
SETTINGS = {"variants": ["model", "feet"], "chunk": 32}


def run(mjcf: Path, meta: dict[str, Any], out: Path, log: Callable[[str], None]) -> None:
    """
    Runs the sampled controls on each contact variant and step size, and writes 'data/rollout_divergence/mujoco.csv'.
    """
    folder = out / "data" / "rollout_divergence"
    targets = read_controls(folder / "controls.csv")
    c = meta["drop"]
    kp, kd = float(meta["gains"]["kp"]), float(meta["gains"]["kd"])
    duration, knot_period = float(meta["controls"]["duration"]), float(meta["controls"]["knot_period"])
    pool = mujoco.rollout.Rollout(nthread=os.cpu_count())
    rows = []

    for variant in SETTINGS["variants"]:
        m = servo_model(mjcf, variant, float(meta["robot"]["foot_radius"]), float(meta["contact"]["friction"]), kp, kd)
        d = home_data(m, meta["robot"])
        columns = actuator_columns(m, meta["robot"]["joints"])
        free = int(np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0])
        z = 1 + int(m.jnt_qposadr[free]) + 2
        v = 1 + m.nq + int(m.jnt_dofadr[free])
        start = full_state(m, d)
        datas = [mujoco.MjData(m) for _ in range(os.cpu_count())]

        for h in meta["rollout_divergence"]["step_sizes"]:
            m.opt.timestep = h
            steps = int(round(duration / h))
            diverged = fell = 0
            for first in range(0, targets.shape[0], SETTINGS["chunk"]):
                chunk = targets[first:first + SETTINGS["chunk"]]
                control = knot_controls(chunk, columns, h, knot_period, steps)
                state, _ = pool.rollout(m, datas, np.tile(start, (len(chunk), 1)), control)
                for r in range(len(chunk)):
                    s = state[r]
                    time = s[:, 0]
                    nonfinite = ~np.isfinite(s).all(axis=1) | (np.diff(np.concatenate([[0.0], time])) <= 0.0)
                    high = s[:, z] > float(c["max_height"])
                    fast = np.linalg.norm(s[:, v:v + 3], axis=1) > float(c["max_speed"])
                    bad = nonfinite | high | fast
                    low = s[:, z] < float(c["min_height"])
                    step = int(np.argmax(bad)) if bad.any() else -1
                    reason = 0 if step < 0 else (1 if nonfinite[step] else (3 if high[step] else 4))
                    fall = int(np.argmax(low)) if low.any() else -1
                    diverged += step >= 0
                    fell += fall >= 0
                    rows.append({"simulator": "mujoco_cpu", "contact": variant, "stiffness": "", "step_size": h, "rollout": first + r,
                                 "diverged": int(step >= 0), "reason": reason, "step": step, "fell": int(fall >= 0), "fall_step": fall, "peak_penetration": ""})
            log(f"mujoco rollout_divergence : {variant} h = {h:g} s : {diverged} diverged, {fell} fell, of {targets.shape[0]}")

    write_csv(folder / "mujoco.csv", rows)
