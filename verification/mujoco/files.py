
"""
CSV and metadata files of the verification output folder.
"""

from __future__ import annotations

from typing import Any

import csv
import json
from pathlib import Path


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """
    Writes rows with the same keys as a CSV file with a header.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        if not rows:
            return
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    """
    Returns the rows of a CSV file with a header.
    """
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def metadata(out: Path) -> dict[str, Any]:
    """
    Returns the metadata that peach_featherstone_verification wrote.
    """
    path = out / "metadata.json"
    if not path.exists():
        raise SystemExit(f"{path} does not exist ; run peach_featherstone_verification first")
    return json.loads(path.read_text())
