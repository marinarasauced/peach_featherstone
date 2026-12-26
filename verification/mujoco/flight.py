
"""
Free flights against a MuJoCo RK4 reference with a small step: data/flight/errors.csv.
"""

from __future__ import annotations

from typing import Any

from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np

from files import read_csv, write_csv
from model import NX, OMEGA, POS, Q, QD, QUAT, VEL, Robot, quaternion_matrix

REQUIRES = Path("data", "flight", "featherstone.csv")
REFERENCE_STEP = 1.0e-4
PERTURBATION = 1.0e-7


def rotation_angle(a: np.ndarray, b: np.ndarray) -> float:
    """
    Returns the angle of the rotation between two unit quaternions in radians.
    """
    c = abs(float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b))))

    return 2.0 * float(np.arccos(min(1.0, c)))


def state_errors(x: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """
    Returns the errors of a Featherstone state vector against a reference state vector.
    """
    return {
        "position": float(np.linalg.norm(x[POS] - ref[POS])),
        "orientation": rotation_angle(x[QUAT], ref[QUAT]),
        "joints": float(np.sqrt(np.mean((x[Q] - ref[Q]) ** 2))),
        "joint_rates": float(np.sqrt(np.mean((x[QD] - ref[QD]) ** 2))),
        "base_velocity": float(np.linalg.norm(quaternion_matrix(x[QUAT]) @ x[VEL] - quaternion_matrix(ref[QUAT]) @ ref[VEL])),
        "base_angular_velocity": float(np.linalg.norm(quaternion_matrix(x[QUAT]) @ x[OMEGA] - quaternion_matrix(ref[QUAT]) @ ref[OMEGA])),
    }


def simulate(robot: Robot, x0: np.ndarray, tau: np.ndarray, h: float, integrator: int, times: np.ndarray) -> np.ndarray:
    """
    Returns the Featherstone state vectors of a MuJoCo free flight at the record times.
    """
    m, d = robot.model, robot.data
    m.opt.timestep = h
    m.opt.integrator = integrator
    mujoco.mj_resetData(m, d)
    robot.set_state(x0)
    robot.set_torques(tau)

    steps = np.rint(times / h).astype(int)
    out = np.zeros((len(times), NX))
    k = 0
    for i, n in enumerate(steps):
        while k < n:
            mujoco.mj_step(m, d)
            k += 1
        out[i] = robot.get_state()

    return out


def compare(robot: Robot, out: Path, settings: dict[str, Any], log: Callable[[str], None]) -> None:
    """
    Compares the free flights of featherstone and of the MuJoCo Euler integrator with a MuJoCo RK4 reference with a small step, and writes 'data/flight/errors.csv'.
    The simulator 'mujoco_perturbed' is the reference from a start state with a random relative change of PERTURBATION : the sensitivity floor of the flights.
    """
    folder = out / "data" / "flight"
    inputs = read_csv(folder / "inputs.csv")
    records = read_csv(folder / "featherstone.csv")
    h_ref = float(settings.get("reference_step", 1e-4))
    rng = np.random.default_rng(int(settings.get("seed", 0)))
    times = np.array(sorted({float(r["time"]) for r in records}))
    flights: dict[tuple[int, float, str], list[dict[str, str]]] = {}
    for r in records:
        flights.setdefault((int(r["trajectory"]), float(r["step_size"]), r["mode"]), []).append(r)
    rows = []

    for row in inputs:
        n = int(row["trajectory"])
        x0 = np.array([float(row[f"x{i}"]) for i in range(NX)])
        tau = np.array([float(row[f"tau{i}"]) for i in range(12)])
        ref = simulate(robot, x0, tau, h_ref, int(mujoco.mjtIntegrator.mjINT_RK4), times)
        x1 = x0 * (1.0 + PERTURBATION * rng.uniform(-1.0, 1.0, NX))
        perturbed = simulate(robot, x1, tau, h_ref, int(mujoco.mjtIntegrator.mjINT_RK4), times)
        for k, t in enumerate(times):
            rows.append({"simulator": "mujoco_perturbed", "mode": "rk4", "trajectory": n, "step_size": h_ref, "time": float(t), **state_errors(perturbed[k], ref[k])})

        for h in sorted({k[1] for k in flights if k[0] == n}):
            euler = simulate(robot, x0, tau, h, int(mujoco.mjtIntegrator.mjINT_EULER), times)
            for k, t in enumerate(times):
                rows.append({"simulator": "mujoco_euler", "mode": "euler", "trajectory": n, "step_size": h, "time": float(t), **state_errors(euler[k], ref[k])})
            for mode in sorted({k[2] for k in flights if k[0] == n and k[1] == h}):
                group = sorted(flights[(n, h, mode)], key=lambda r: float(r["time"]))
                fs = np.array([[float(r[f"x{i}"]) for i in range(NX)] for r in group])
                for k, t in enumerate(times):
                    rows.append({"simulator": "featherstone", "mode": mode, "trajectory": n, "step_size": h, "time": float(t), **state_errors(fs[k], ref[k])})

    write_csv(folder / "errors.csv", rows)
    last = times[-1]
    for sim, mode, h in sorted({(r["simulator"], r["mode"], r["step_size"]) for r in rows}):
        median = float(np.median([r["joints"] for r in rows if r["time"] == last and r["simulator"] == sim and r["mode"] == mode and r["step_size"] == h]))
        log(f"mujoco flight : {sim} {mode} h = {h:g} s : median joint error at {last:.2f} s : {median:.3e} rad")


def run(mjcf: Path, meta: dict[str, Any], out: Path, log: Callable[[str], None]) -> None:
    """
    Writes the flight errors with the seed of the metadata.
    """
    robot = Robot(mjcf, meta["robot"])
    robot.rigid_body_only()
    compare(robot, out, {"reference_step": REFERENCE_STEP, "seed": int(meta["seed"])}, log)
