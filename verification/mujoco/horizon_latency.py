
"""
Wall time of one horizon of a batch of rollouts with the sampled controls: data/horizon_latency/mujoco.csv.

CPU MuJoCo with one thread per core (mujoco.rollout), and MuJoCo Warp with the steps of one horizon in one CUDA graph if warp and mujoco_warp are installed.
"""

from __future__ import annotations

from typing import Any

import gc
import os
import time
from collections.abc import Callable
from pathlib import Path

import mujoco
import mujoco.rollout
import numpy as np

from files import write_csv
from scene import WARP_BUFFERS, actuator_columns, full_state, home_data, knot_controls, read_controls, servo_model

REQUIRES = Path("data", "rollout_divergence", "controls.csv")
SETTINGS = {"cpu_variants": ["model", "feet"], "warp_variants": ["model", "feet", "lean"], "cpu_repeats": 5}


def cpu_latency(m: mujoco.MjModel, start: np.ndarray, control: np.ndarray, repeats: int, warmup: int) -> list[float]:
    """
    Returns the wall times of one horizon with CPU MuJoCo in milliseconds.
    """
    pool = mujoco.rollout.Rollout(nthread=os.cpu_count())
    datas = [mujoco.MjData(m) for _ in range(os.cpu_count())]
    initial = np.tile(start, (control.shape[0], 1))
    out = []
    for r in range(warmup + repeats):
        t0 = time.perf_counter()
        pool.rollout(m, datas, initial, control)
        if r >= warmup:
            out.append(1e3 * (time.perf_counter() - t0))
    return out


def warp_latency(mjm: mujoco.MjModel, mjd: mujoco.MjData, variant: str, control: np.ndarray, repeats: int, warmup: int) -> list[float]:
    """
    Returns the wall times of one horizon with MuJoCo Warp in milliseconds.
    """
    import warp as wp

    import mujoco_warp as mjw

    batch, horizon, nu = control.shape
    m = mjw.put_model(mjm)
    m.opt.warn_overflow &= ~mjw.OverflowType.ITERATIONS
    nconmax, njmax = WARP_BUFFERS[variant]
    d = mjw.put_data(mjm, mjd, nworld=batch, nconmax=nconmax, njmax=njmax)
    controls = wp.array(np.ascontiguousarray(control.transpose(1, 0, 2)).astype(np.float32), dtype=float, ndim=3)
    start_qpos, start_qvel = wp.clone(d.qpos), wp.clone(d.qvel)

    @wp.kernel
    def set_ctrl(controls: wp.array3d(dtype=float), k: int, ctrl: wp.array2d(dtype=float)) -> None:
        """
        Copies the controls of step 'k' to the worlds.
        """
        w, a = wp.tid()
        ctrl[w, a] = controls[k, w, a]

    def horizon_steps() -> None:
        """
        Launches the steps of one horizon.
        """
        for k in range(horizon):
            wp.launch(set_ctrl, dim=(batch, nu), inputs=[controls, k, d.ctrl])
            mjw.step(m, d)

    horizon_steps()
    with wp.ScopedCapture() as capture:
        horizon_steps()
    out = []
    for r in range(warmup + repeats):
        wp.copy(d.qpos, start_qpos)
        wp.copy(d.qvel, start_qvel)
        wp.synchronize()
        t0 = time.perf_counter()
        wp.capture_launch(capture.graph)
        wp.synchronize()
        if r >= warmup:
            out.append(1e3 * (time.perf_counter() - t0))
    return out


def run(mjcf: Path, meta: dict[str, Any], out: Path, log: Callable[[str], None]) -> None:
    """
    Measures each simulator and contact variant for each batch and horizon, and writes 'data/horizon_latency/mujoco.csv'.
    """
    c = meta["horizon_latency"]
    targets = read_controls(out / "data" / "rollout_divergence" / "controls.csv")
    kp, kd, h = float(meta["gains"]["kp"]), float(meta["gains"]["kd"]), float(c["step_size"])
    repeats, warmup = int(c["repeats"]), int(c["warmup"])
    foot_radius = float(meta["robot"]["foot_radius"])
    try:
        import mujoco_warp  # noqa: F401
        import warp as wp

        wp.config.quiet = True
        wp.init()
        engines = [("mujoco_cpu", v) for v in SETTINGS["cpu_variants"]] + [("mujoco_warp", v) for v in SETTINGS["warp_variants"]]
    except ImportError:
        log("mujoco horizon_latency : warp or mujoco_warp is not installed ; CPU MuJoCo only")
        engines = [("mujoco_cpu", v) for v in SETTINGS["cpu_variants"]]
    rows = []

    for simulator, variant in engines:
        m = servo_model(mjcf, variant, foot_radius, float(meta["contact"]["friction"]), kp, kd)
        m.opt.timestep = h
        d = home_data(m, meta["robot"])
        columns = actuator_columns(m, meta["robot"]["joints"])
        for batch in c["batches"]:
            for horizon in c["horizons"]:
                index = np.arange(batch) % targets.shape[0]
                control = knot_controls(targets[index], columns, h, float(meta["controls"]["knot_period"]), horizon)
                try:
                    if simulator == "mujoco_cpu":
                        times = cpu_latency(m, full_state(m, d), control, min(repeats, SETTINGS["cpu_repeats"]), min(warmup, 1))
                    else:
                        times = warp_latency(m, d, variant, control, repeats, warmup)
                except Exception as e:
                    if "memory" not in str(e).lower() and "allocate" not in str(e).lower():
                        raise
                    log(f"mujoco horizon_latency : {simulator} {variant} batch {batch} horizon {horizon} skipped : {e}")
                    continue
                finally:
                    gc.collect()
                mode = f"threads{os.cpu_count()}" if simulator == "mujoco_cpu" else "graph"
                for r, ms in enumerate(times):
                    rows.append({"simulator": simulator, "mode": mode, "contact": variant, "batch": batch, "horizon": horizon, "step_size": h, "repeat": r, "milliseconds": ms})
                log(f"mujoco horizon_latency : {simulator} {variant} batch {batch} horizon {horizon} : median {np.median(times):.2f} ms")

    write_csv(out / "data" / "horizon_latency" / "mujoco.csv", rows)
