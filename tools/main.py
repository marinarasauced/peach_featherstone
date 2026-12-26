
"""
Generator of the quadruped robot models.

Usage:
  python tools/main.py export MODEL [--name NAME] [--out-dir DIR] [--armature A] [--damping B] [--leg-order FR,FL,RR,RL] [--check] ...
  python tools/main.py index [--out-dir DIR]
  python tools/main.py selftest GO2_MODEL

'export' writes the C++ model constants of the MJCF or URDF file MODEL to include/peach_featherstone/quadruped/models/<name>.cuh (default name 'Go2' -> go2.cuh) and rewrites models.cuh, which includes every model header.
'index' only rewrites models.cuh.
'selftest' checks the frame handling of the generator on the Go2 of the file GO2_MODEL with scrambled body frames.
'--leg-order' lists the legs in another order than the model file, for example FR,FL,RR,RL (Unitree SDK).
'export --check' writes nothing : it compares the model with the header in models/ and exits with status 1 when they differ (the header is ignored except for the hash of the source file).
'python tools/main.py COMMAND --help' lists the options of each command.
"""

from __future__ import annotations

import argparse
import inspect

from modules import export, index, selftest

COMMANDS = {
    "export": export,
    "index": index,
    "selftest": selftest,
}


def main() -> None:
    """
    Runs the command of the command line.
    """
    ap = argparse.ArgumentParser(description=inspect.cleandoc(__doc__ or ""), formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = ap.add_subparsers(dest="command", required=True)
    for name, module in COMMANDS.items():
        doc = module.__doc__
        if doc is None:
            raise ValueError("doc is missing")
        doc = inspect.cleandoc(doc)
        p = commands.add_parser(name, help=doc.splitlines()[0], description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
        module.add_arguments(p)
    args = ap.parse_args()
    COMMANDS[args.command].run(args)


if __name__ == "__main__":
    main()
