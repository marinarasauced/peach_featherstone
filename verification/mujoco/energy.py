
"""
Energy drift of flights without gravity and damping, against MuJoCo Euler and RK4 at the same step: data/energy/energy.csv.
"""

from __future__ import annotations

from typing import Any

from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np

from flight import simulate
from files import read_csv, write_csv
from model import NX, Robot

REQUIRES = Path("data", "energy", "featherstone.csv")


def run(mjcf: Path, meta: dict[str, Any], out: Path, log: Callable[[str], None]) -> None:
    """
    Evaluates the MuJoCo energy of the featherstone flights without gravity and damping and of the MuJoCo Euler and RK4 flights from the same starts,
    and writes 'data/energy/energy.csv' with the drift from the start energy, relative to the start kinetic energy.
    """
    folder = out / "data" / "energy"
    records = read_csv(folder / "featherstone.csv")
    robot = Robot(mjcf, meta["robot"])
    robot.rigid_body_only()
    m, d = robot.model, robot.data
    m.dof_damping[:] = 0.0
    m.opt.gravity[:] = 0.0
    m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    zero = np.zeros(12)

    def energy_of(x: np.ndarray) -> tuple[float, float]:
        """
        Returns the total and the kinetic energy of a featherstone state vector.
        """
        robot.set_state(x)
        mujoco.mj_forward(m, d)
        return float(d.energy[0] + d.energy[1]), float(d.energy[1])

    flights: dict[tuple[int, float], list[dict[str, str]]] = {}
    for r in records:
        flights.setdefault((int(r["trajectory"]), float(r["step_size"])), []).append(r)
    rows = []
    for (n, h), group in sorted(flights.items()):
        group = sorted(group, key=lambda r: float(r["time"]))
        times = np.array([float(r["time"]) for r in group])
        fs = np.array([[float(r[f"x{i}"]) for i in range(NX)] for r in group])
        runs = {
            ("featherstone", "semi_implicit_euler"): fs,
            ("mujoco_euler", "euler"): simulate(robot, fs[0], zero, h, int(mujoco.mjtIntegrator.mjINT_EULER), times),
            ("mujoco_rk4", "rk4"): simulate(robot, fs[0], zero, h, int(mujoco.mjtIntegrator.mjINT_RK4), times),
        }
        start, kinetic = energy_of(fs[0])
        for (simulator, mode), states in runs.items():
            for t, x in zip(times, states):
                e = energy_of(x)[0] if np.all(np.isfinite(x)) else float("nan")
                rows.append({"simulator": simulator, "mode": mode, "trajectory": n, "step_size": h, "time": float(t),
                             "energy": e, "drift": e - start, "relative_drift": (e - start) / kinetic})

    write_csv(folder / "energy.csv", rows)
    last = max(r["time"] for r in rows)
    for simulator, h in sorted({(r["simulator"], r["step_size"]) for r in rows}):
        drift = np.abs([r["relative_drift"] for r in rows if r["simulator"] == simulator and r["step_size"] == h and r["time"] == last])
        log(f"mujoco energy : {simulator:12s} h = {h:g} s : |relative drift| at {last:.1f} s median {np.median(drift):.2e}, max {np.max(drift):.2e}")
