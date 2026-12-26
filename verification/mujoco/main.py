
"""
Writes the MuJoCo side of the verification suites into the output folder of peach_featherstone_verification.

Run peach_featherstone_verification first: each suite reads the featherstone data and metadata.json.

Usage: python3 verification/mujoco/main.py MODEL [--robot NAME] [--output DIR] [--suites A,B]
"""

from __future__ import annotations

import argparse
import inspect
import time
from pathlib import Path

import mujoco

import accuracy
import energy
import flight
import horizon_latency
import rollout_divergence
import step
from files import metadata

SUITES = {
    "step": step,
    "flight": flight,
    "accuracy": accuracy,
    "energy": energy,
    "rollout_divergence": rollout_divergence,
    "horizon_latency": horizon_latency,
}
RESULTS = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    """
    Runs the suites of the command line in order.
    """
    ap = argparse.ArgumentParser(description=inspect.cleandoc(__doc__ or ""), formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="MJCF file of the robot")
    ap.add_argument("--robot", default="unitree_go2", help="robot name, as for peach_featherstone_verification (default: unitree_go2)")
    ap.add_argument("--output", type=Path, help="output folder (default: verification/results/ROBOT)")
    ap.add_argument("--suites", default=",".join(SUITES), help="comma-separated suites (default: all)")
    args = ap.parse_args()

    out = args.output or RESULTS / args.robot
    meta = metadata(out)
    if meta["robot"]["name"] != args.robot:
        raise SystemExit(f"robot '{args.robot}' differs from the robot '{meta['robot']['name']}' of {out / 'metadata.json'}")
    suites = [s for s in args.suites.split(",") if s]
    for s in suites:
        if s not in SUITES:
            raise SystemExit(f"unknown suite '{s}' ; suites : {', '.join(SUITES)}")

    def log(message: str) -> None:
        """
        Prints a message at once.
        """
        print(message, flush=True)

    log(f"mujoco {mujoco.__version__}, robot {args.robot}, model {args.model}, output {out}")
    for name in suites:
        suite = SUITES[name]
        if suite.REQUIRES is not None and not (out / suite.REQUIRES).exists():
            raise SystemExit(f"{out / suite.REQUIRES} does not exist ; run peach_featherstone_verification --suites {name} first")
        t0 = time.perf_counter()
        suite.run(args.model, meta, out, log)
        log(f"mujoco {name} done in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
