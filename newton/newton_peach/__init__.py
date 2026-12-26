"""
__init__.py

Date : 2026-12-26
Created by : Marina NELSON

Public package exports for ``newton_peach``, wrapping ``peach_featherstone`` as a Newton solver.
"""

from __future__ import annotations

from .config import ContactConfig, SolverPeachConfig, TerrainConfig
from .solver_peach import SolverPeach

__all__ = ["ContactConfig", "SolverPeach", "SolverPeachConfig", "TerrainConfig"]
