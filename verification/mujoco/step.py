
"""
MuJoCo Warp worlds that hold the home pose: data/step_throughput, data/step_time, and data/step_memory (mujoco_warp.csv).

Needs warp and mujoco_warp.
"""

from __future__ import annotations

from typing import Any

import gc
import time
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np

from files import write_csv
from scene import VARIANTS, WARP_BUFFERS, compile_model, home_data

REQUIRES = None
SETTINGS = {"variants": ["model", "feet", "lean"], "steps": 200, "repeats": 5, "warmup": 1, "lean_iterations": 4}
STEP_TIME = {"steps": 200, "warmup": 10}


def measure_all(mjcf: Path, meta: dict[str, Any], out: Path, settings: dict[str, Any], step_settings: dict[str, Any], log: Callable[[str], None], warn: Callable[[str], None]) -> None:
    """
    Measures MuJoCo Warp worlds that hold the home pose with the same PD gains, and writes 'data/step_throughput/mujoco_warp.csv', 'data/step_time/mujoco_warp.csv', and 'data/step_memory/mujoco_warp.csv'.
    Throughput : the steps of each repeat in one CUDA graph. Step time : one graph launch of one step and a wait, as a controller.
    """
    import warp as wp

    wp.config.quiet = True
    wp.config.verbose = False

    import mujoco_warp as mjw

    wp.init()

    variants = [str(v) for v in settings["variants"]]
    for v in variants:
        if v not in VARIANTS:
            raise ValueError(f"variants must be one of {VARIANTS}, not '{v}'")
    batches = [int(b) for b in settings.get("batches", [])] or meta["step_throughput"]["batches"]
    h = float(meta["step_throughput"]["step_size"])
    steps = int(settings.get("steps", 200))
    repeats = int(settings.get("repeats", 5))
    warmup = int(settings.get("warmup", 1))
    step_steps = int(step_settings.get("steps", 200))
    step_warmup = int(step_settings.get("warmup", 10))
    kp, kd = float(meta["gains"]["kp"]), float(meta["gains"]["kd"])

    @wp.kernel
    def hold(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), ctrl: wp.array2d(dtype=float), qadr: wp.array(dtype=int), dadr: wp.array(dtype=int), target: wp.array(dtype=float), kp: float, kd: float) -> None:
        """
        Writes the PD torques that hold the home pose.
        """
        w, a = wp.tid()
        ctrl[w, a] = kp * (target[a] - qpos[w, qadr[a]]) - kd * qvel[w, dadr[a]]

    def array_bytes(*objs: Any) -> int:
        """
        Returns the allocated bytes of the different Warp arrays in the objects.
        """
        seen_obj, seen_ptr = set(), set()
        total = 0
        stack = list(objs)
        while stack:
            obj = stack.pop()
            if obj is None or id(obj) in seen_obj:
                continue
            seen_obj.add(id(obj))
            if isinstance(obj, wp.array):
                ptr = obj.ptr
                if ptr and ptr not in seen_ptr:
                    seen_ptr.add(ptr)
                    total += int(obj.capacity)
            elif isinstance(obj, (list, tuple, set)):
                stack.extend(obj)
            elif isinstance(obj, dict):
                stack.extend(obj.values())
            elif hasattr(obj, "__dict__"):
                stack.extend(obj.__dict__.values())
        return total

    rows = []
    step_rows = []
    mem_rows = []
    for variant in variants:
        mjm = compile_model(mjcf, variant, float(meta["robot"]["foot_radius"]), float(meta["contact"]["friction"]), int(settings.get("lean_iterations", 4)))
        mjd = home_data(mjm, meta["robot"])

        actuated = mjm.actuator_trnid[:, 0]
        qadr = wp.array(mjm.jnt_qposadr[actuated].astype(np.int32), dtype=int)
        dadr = wp.array(mjm.jnt_dofadr[actuated].astype(np.int32), dtype=int)
        target = wp.array(mjd.qpos[mjm.jnt_qposadr[actuated]].astype(np.float32), dtype=float)

        mjm.opt.timestep = h

        def measure(batch: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
            """
            Returns the timed repeats, the timed single steps, and the allocated GPU memory of one batch of worlds.
            """
            m = mjw.put_model(mjm)
            if variant == "lean":
                # 'lean' limits the solver iterations on purpose
                m.opt.warn_overflow &= ~mjw.OverflowType.ITERATIONS
            nconmax, njmax = WARP_BUFFERS[variant]
            d = mjw.put_data(mjm, mjd, nworld=batch, nconmax=nconmax, njmax=njmax)
            model_bytes = array_bytes(m)
            state_bytes = array_bytes(d)
            total_bytes = array_bytes(m, d)
            mem_row = {
                "simulator": "mujoco_warp",
                "mode": "graph",
                "contact": variant,
                "batch": batch,
                "model_bytes": model_bytes,
                "state_bytes": state_bytes,
                "total_bytes": total_bytes,
                "megabytes": total_bytes / 1.0e6,
            }
            start_qpos = wp.clone(d.qpos)
            start_qvel = wp.clone(d.qvel)

            def one_step() -> None:
                """
                Launches the controller and one step.
                """
                wp.launch(hold, dim=(batch, mjm.nu), inputs=[d.qpos, d.qvel, d.ctrl, qadr, dadr, target, kp, kd])
                mjw.step(m, d)

            one_step()
            with wp.ScopedCapture() as capture:
                for _ in range(steps):
                    one_step()
            with wp.ScopedCapture() as single:
                one_step()

            out = []
            for r in range(warmup + repeats):
                wp.copy(d.qpos, start_qpos)
                wp.copy(d.qvel, start_qvel)
                wp.synchronize()
                t0 = time.perf_counter()
                wp.capture_launch(capture.graph)
                wp.synchronize()
                seconds = time.perf_counter() - t0
                if r >= warmup:
                    finite = float(np.isfinite(d.qpos.numpy()).all(axis=1).mean())
                    out.append({"simulator": "mujoco_warp", "mode": "graph", "contact": variant, "batch": batch, "steps": steps, "step_size": h, "repeat": r - warmup, "seconds": seconds, "steps_per_second": batch * steps / seconds, "finite": finite})

            wp.copy(d.qpos, start_qpos)
            wp.copy(d.qvel, start_qvel)
            wp.synchronize()
            single_rows = []
            for k in range(step_warmup + step_steps):
                t0 = time.perf_counter()
                wp.capture_launch(single.graph)
                wp.synchronize()
                ms = 1e3 * (time.perf_counter() - t0)
                if k >= step_warmup:
                    single_rows.append({"simulator": "mujoco_warp", "mode": "graph", "contact": variant, "batch": batch, "step": k - step_warmup, "milliseconds": ms})

            return out, single_rows, mem_row

        for batch in batches:
            try:
                batch_rows, batch_steps, batch_mem = measure(batch)
            except Exception as e:
                if "allocate" not in str(e).lower() and "memory" not in str(e).lower():
                    raise
                warn(f"mujoco_warp {variant} batch {batch} and larger batches skipped : {e}")
                break
            finally:
                gc.collect()
            rows += batch_rows
            step_rows += batch_steps
            mem_rows.append(batch_mem)
            rate = np.median([x["steps_per_second"] for x in batch_rows])
            step = np.median([x["milliseconds"] for x in batch_steps])
            log(f"mujoco_warp {variant} batch {batch} : {rate / 1e6:.3f} M steps/s, step time {step:.3f} ms, memory {batch_mem['megabytes']:.2f} MB")

    data = out / "data"
    write_csv(data / "step_throughput" / "mujoco_warp.csv", rows)
    write_csv(data / "step_time" / "mujoco_warp.csv", step_rows)
    write_csv(data / "step_memory" / "mujoco_warp.csv", mem_rows)


def run(mjcf: Path, meta: dict[str, Any], out: Path, log: Callable[[str], None]) -> None:
    """
    Measures the worlds with the settings of this file.
    """
    measure_all(mjcf, meta, out, SETTINGS, STEP_TIME, log, log)
