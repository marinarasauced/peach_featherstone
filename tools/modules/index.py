
"""
Rewrites the index 'models.cuh' : one include per generated model header, so every exported model is reachable from one header.

'main.py export' calls it after each export ; run 'main.py index' after deleting a model file.

Usage: python tools/main.py index [--out-dir DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import header
from .common import GENERATED_DIR


def write_index(
    directory: Path,
) -> list[str]:
    """
    Writes 'models.cuh' next to 'directory' with one include per '.cuh' file in it, sorted ; returns the model names.
    """
    names = sorted(p.stem for p in directory.glob("*.cuh"))
    (directory.parent / "models.cuh").write_text(header.index(names))
    return names


def add_arguments(
    ap: argparse.ArgumentParser,
) -> None:
    """
    Adds the options of the 'index' command.
    """
    ap.add_argument("--out-dir", type=Path, default=GENERATED_DIR, help="directory of the generated model headers")


def run(
    args: argparse.Namespace,
) -> None:
    """
    Rewrites the index of the model headers.
    """
    names = write_index(args.out_dir)
    print(f"wrote {args.out_dir.parent / 'models.cuh'} : {', '.join(names) or 'no models'}")
