"""
__init__.py

Date : 2026-12-26
Created by : Marina NELSON

Isaac Lab 3.1 integration for ``newton_peach`` (``physics=newton_peach``).
"""

from __future__ import annotations

from .peach_solver_cfg import PeachSolverCfg

__all__ = ["PeachSolverCfg"]


def follow_terrain_friction(env_cfg: object) -> str | None:
    """
    Sets peach ``friction_combine`` to match the terrain material combine mode if enabled.

    Newton MJWarp always takes the maximum of the two contact frictions; ``SolverPeach`` can follow
    ``"multiply"`` or ``"max"`` so robot friction randomization takes effect.

    Parameters
    ----------
    env_cfg : object
        Isaac Lab environment configuration object.

    Returns
    -------
    str | None
        The active ``friction_combine`` mode, or ``None`` if ``PeachSolverCfg`` is not in use.
    """
    solver_cfg = getattr(getattr(env_cfg.sim, "physics", None), "solver_cfg", None)
    if not isinstance(solver_cfg, PeachSolverCfg):
        return None
    material = getattr(env_cfg.scene.terrain, "physics_material", None)
    mode = getattr(material, "friction_combine_mode", None)
    if mode in ("multiply", "max"):
        solver_cfg.friction_combine = mode
    return solver_cfg.friction_combine
