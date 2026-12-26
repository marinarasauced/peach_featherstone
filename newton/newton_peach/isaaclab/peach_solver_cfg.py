"""
peach_solver_cfg.py

Date : 2026-12-26
Created by : Marina NELSON

Isaac Lab configuration dataclass for ``SolverPeach``.
"""

from __future__ import annotations

from isaaclab.utils import configclass
from isaaclab_newton.physics.newton_manager_cfg import NewtonSolverCfg

from newton_peach.config import ContactConfig, SolverPeachConfig, TerrainConfig


@configclass
class PeachSolverCfg(NewtonSolverCfg):
    """Configuration for ``peach_featherstone`` quadruped dynamics on a distance-field terrain."""

    class_type: type | str = "newton_peach.isaaclab.peach_solver:PeachSolver"

    solver_type: str = "peach"

    max_substep: float = 0.0025
    """Largest peach substep [s]; a Newton step of dt runs ceil(dt / max_substep) substeps. At 5 ms
    the explicit actuator torque and foot contact oscillate on the Go2 USD model, which has no
    joint armature."""

    implicit_kd: float | None = None
    """Joint damping [N m s/rad] assumed by implicit foot contact inverse masses; None reads the
    largest leg joint_target_kd of the model, which is 0 for explicit actuators."""

    friction_combine: str = "max"
    """Friction combine mode: "max" (as MuJoCo and MJWarp), "multiply" (matching PhysX terrain
    materials), or "foot"."""

    stiffness: float = 26500.0
    damping: float = 5.0
    slip_velocity: float = 0.1
    epsilon: float = 1.0e-4
    body_collisions: bool = True
    body_spheres: str = "shapes"
    """Body contact spheres besides the feet: "shapes" fits spheres to the collision shapes,
    "peach" uses the tuned Unitree Go2 spheres, and "none" keeps the feet only."""
    sphere_spacing: float = 1.5
    """Largest distance between neighboring sphere centers along a shape, in sphere radii ("shapes")."""
    spheres_per_shape: int = 3
    """Most spheres per collision shape ("shapes")."""
    calf_spheres: int = 1
    """Spheres per calf ("peach")."""
    skip_visual_only_shapes: bool = True
    """Skip shapes without ``ShapeFlags.COLLIDE_SHAPES`` in "shapes" mode. The Isaac Lab Go2
    collides with its feet and base only."""
    joint_friction: float = 0.0
    joint_limit_ke: float = 2000.0
    """Spring of the soft joint stops outside the joint limits, in N m / rad; 0 turns them off."""
    joint_limit_kd: float = 5.0
    """Damper of the soft joint stops, in N m s / rad."""

    terrain_spacing: float = 0.05
    terrain_voxel: float = 0.05
    terrain_riser: float = 0.03
    terrain_crop_margin: float | None = 1.0
    terrain_max_gib: float = 1.5

    def to_solver_config(self) -> SolverPeachConfig:
        """Builds a validated :class:`SolverPeachConfig` from this Isaac Lab configuration."""
        config = SolverPeachConfig(
            max_substep=self.max_substep,
            implicit_kd=self.implicit_kd,
            friction_combine=self.friction_combine,
            contact=ContactConfig(
                stiffness=self.stiffness,
                damping=self.damping,
                slip_velocity=self.slip_velocity,
                epsilon=self.epsilon,
                body_collisions=self.body_collisions,
                joint_friction=self.joint_friction,
                body_spheres=self.body_spheres,
                sphere_spacing=self.sphere_spacing,
                spheres_per_shape=self.spheres_per_shape,
                calf_spheres=self.calf_spheres,
                skip_visual_only_shapes=self.skip_visual_only_shapes,
                joint_limit_ke=self.joint_limit_ke,
                joint_limit_kd=self.joint_limit_kd,
            ),
            terrain=TerrainConfig(
                spacing=self.terrain_spacing,
                voxel=self.terrain_voxel,
                riser=self.terrain_riser,
                bounds=None,
                crop_margin=self.terrain_crop_margin,
                max_bytes=int(self.terrain_max_gib * 2**30),
            ),
        )
        config.validate()
        return config
