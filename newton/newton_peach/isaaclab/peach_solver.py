"""
peach_solver.py

Date : 2026-12-26
Created by : Marina NELSON

Isaac Lab ``NewtonSolver`` adapter driving ``SolverPeach``.
"""

from __future__ import annotations

import warp as wp
from newton import Contacts, Model
from newton.solvers import SolverBase

from isaaclab_newton.physics.newton_solver import NewtonSolver
from newton_peach.solver_peach import SolverPeach


class PeachSolver(NewtonSolver):
    """Drives ``SolverPeach``. Contacts come from the solver, not from Newton's collision pipeline."""

    solver_class = SolverPeach
    max_deterministic_mode = wp.DeterministicMode.GPU_TO_GPU
    contact_sensors = True

    def build(self, model: Model, mode: wp.DeterministicMode, env_template: str | None) -> SolverBase:
        """Constructs and returns a configured ``SolverPeach`` instance."""
        return SolverPeach(model, config=self.cfg.to_solver_config(), deterministic=mode)

    def applies_body_forces(self) -> bool:
        """Returns ``True`` because external wrenches in ``state_in.body_f`` are forwarded to ``m.step``."""
        return True

    def uses_collision_pipeline(self) -> bool:
        """Returns ``False`` because contacts are evaluated directly against the distance field."""
        return False

    def create_contacts(self) -> Contacts | None:
        """Returns the fixed-slot ``Contacts`` container owned by ``SolverPeach``."""
        return self.native.contacts
