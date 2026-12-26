"""
config.py

Date : 2026-12-26
Created by : Marina NELSON

Defines configuration dataclasses for ``SolverPeach`` following Newton's solver config layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import newton_peach_ext as ext


__all__ = ["ContactConfig", "SolverPeachConfig", "TerrainConfig"]


@dataclass
class ContactConfig:
    """Contact, sphere-fitting, and passive joint-limit parameters for ``SolverPeach``."""

    stiffness: float = 26500.0
    damping: float = 5.0
    slip_velocity: float = 0.1
    epsilon: float = 1.0e-4
    body_collisions: bool = True
    joint_friction: float = 0.0
    body_spheres: str = "shapes"
    sphere_spacing: float = 1.5
    spheres_per_shape: int = 3
    calf_spheres: int = 1
    skip_visual_only_shapes: bool = True
    joint_limit_ke: float = 2000.0
    joint_limit_kd: float = 5.0

    def native(self) -> ext.ContactConfig:
        """Converts contact parameters into the native ``newton_peach_ext.ContactConfig`` struct."""
        c = ext.ContactConfig()
        c.stiffness = self.stiffness
        c.damping = self.damping
        c.slip_velocity = self.slip_velocity
        c.epsilon = self.epsilon
        c.body_collisions = int(self.body_collisions)
        c.joint_friction = self.joint_friction
        return c


@dataclass
class TerrainConfig:
    """Distance-field grid and memory parameters for ``SolverPeach``."""

    spacing: float = 0.05
    voxel: float = 0.05
    riser: float = 0.03
    bounds: tuple[float, float, float, float] | None = None
    crop_margin: float | None = 1.0
    max_bytes: int = 1 << 30


@dataclass
class SolverPeachConfig:
    """Top-level configuration for ``SolverPeach``."""

    max_substep: float = 0.0025
    implicit_kd: float | None = None
    friction_combine: str = "max"
    contact: ContactConfig = field(default_factory=ContactConfig)
    terrain: TerrainConfig = field(default_factory=TerrainConfig)

    def validate(self) -> None:
        """Validates configuration values before building solver buffers."""
        if self.max_substep <= 0.0:
            raise ValueError(f"max_substep must be > 0, got {self.max_substep}")
        if self.friction_combine not in ("max", "multiply", "foot"):
            raise ValueError(
                f"friction_combine must be 'max', 'multiply' or 'foot', not {self.friction_combine!r}"
            )
        if self.contact.body_spheres not in ("shapes", "peach", "none"):
            raise ValueError(
                f"body_spheres must be 'shapes', 'peach' or 'none', not {self.contact.body_spheres!r}"
            )
        if self.terrain.spacing <= 0.0:
            raise ValueError(f"terrain.spacing must be > 0, got {self.terrain.spacing}")
        if self.terrain.voxel <= 0.0:
            raise ValueError(f"terrain.voxel must be > 0, got {self.terrain.voxel}")
        if self.terrain.max_bytes <= 0:
            raise ValueError(f"terrain.max_bytes must be > 0, got {self.terrain.max_bytes}")
