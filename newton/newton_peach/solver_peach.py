"""
solver_peach.py

Date : 2026-12-26
Created by : Marina NELSON

Implements ``SolverPeach``, a Newton 1.9 ``SolverBase`` wrapper around ``peach_featherstone``
quadruped dynamics with sphere contacts on a distance-field terrain.
"""

from __future__ import annotations

from dataclasses import replace
import logging
import math

import numpy as np
import warp as wp
from newton import Contacts, Control, Model, ModelFlags, State, eval_fk
from newton.solvers import SolverBase

import newton_peach_ext as ext

from . import model as peach_model
from . import terrain as peach_terrain
from .config import ContactConfig, SolverPeachConfig, TerrainConfig


_LOG = logging.getLogger(__name__)
_UNSET = object()


class SolverPeach(SolverBase):
    """
    Peach Featherstone dynamics of a Unitree-style quadruped, one CUDA thread per world.

    Reads ``joint_q``, ``joint_qd``, and ``control`` (``joint_f``, ``joint_target_q/qd`` with
    ``joint_target_ke/kd``) and writes ``joint_q``, ``joint_qd``, and ``body_q/body_qd`` via forward
    kinematics. Contacts are spheres on the feet, base, thighs, and calves against a distance field
    of the ground shape. The solver owns a fixed-slot ``Contacts`` buffer so Newton contact sensors
    read sphere forces through the ``CONTACT_F`` observable.
    """

    Config = SolverPeachConfig
    SUPPORTED_OBSERVABLES = frozenset({SolverBase.ObservableKind.CONTACT_F})

    def __init__(
        self,
        model: Model,
        config: SolverPeachConfig | None = None,
        *,
        max_substep: float | None = None,
        implicit_kd: float | None | object = _UNSET,
        contact: ContactConfig | None = None,
        terrain: TerrainConfig | None = None,
        friction_combine: str | None = None,
        deterministic: wp.DeterministicMode | None = None,
    ) -> None:
        super().__init__(model)
        if model.device.is_cpu:
            raise ValueError("SolverPeach requires a CUDA device")

        cfg = replace(config) if config is not None else SolverPeachConfig()
        if max_substep is not None:
            cfg.max_substep = float(max_substep)
        if implicit_kd is not _UNSET:
            cfg.implicit_kd = implicit_kd  # type: ignore[assignment]
        if contact is not None:
            cfg.contact = contact
        if terrain is not None:
            cfg.terrain = terrain
        if friction_combine is not None:
            cfg.friction_combine = friction_combine
        cfg.validate()

        self.config = cfg
        self.contact_config = cfg.contact
        self.terrain_config = cfg.terrain
        self.max_substep = float(cfg.max_substep)
        self._implicit_kd_cfg = cfg.implicit_kd
        self.friction_combine = cfg.friction_combine
        self.deterministic = deterministic if deterministic is not None else wp.config.deterministic
        self._native_contact = self.contact_config.native()
        self._model_h = self.max_substep
        self.uniform_model = 0

        self._read_layout()
        radius = self.layout.max_radius
        ts = self.terrain_config
        self.terrain = peach_terrain.from_model(
            model,
            self.layout.ground_shape,
            spacing=ts.spacing,
            voxel=ts.voxel,
            riser=ts.riser,
            radius=radius,
            bounds=ts.bounds,
            crop_margin=ts.crop_margin,
            max_bytes=ts.max_bytes,
        )
        t = self.terrain
        _LOG.info(
            "%s body spheres: %d per world plus 4 feet",
            self.contact_config.body_spheres if self.contact_config.body_collisions else "no",
            int(self.layout.sphere_count[0]) if self.layout.world_count else 0,
        )
        _LOG.info(
            "terrain %d x %d points at %s m, origin %s, %d layers, %.0f MiB; substep <= %s s, implicit_kd %s",
            t.columns,
            t.rows,
            t.spacing,
            t.origin,
            t.arrays.layers,
            t.bytes / 2**20,
            self.max_substep,
            self.implicit_kd,
        )

        world_count = self.layout.world_count
        device = model.device
        self.finite = wp.ones(world_count, dtype=wp.uint8, device=device)
        self._contacts = Contacts(world_count * ext.SLOTS, 0, device=device)
        self._contacts.rigid_contact_shape0.assign(wp.array(self.layout.slot_shape.reshape(-1), dtype=wp.int32, device=device))
        self._contacts.rigid_contact_shape1.fill_(self.layout.ground_shape)
        self._contacts.rigid_contact_count.fill_(world_count * ext.SLOTS)
        self._contact_f = wp.zeros(world_count * ext.SLOTS, dtype=wp.spatial_vector, device=device)
        wp.synchronize_stream(wp.get_stream(device))

    @property
    def contacts(self) -> Contacts | None:
        """Fixed-slot contacts container owned by this solver."""
        return self._contacts

    @contacts.setter
    def contacts(self, value: Contacts | None) -> None:
        if value is not None and value is not self._contacts:
            raise ValueError("SolverPeach owns its contacts; use SolverPeach.contacts")

    def _assign_or_alloc(self, attr: str, data: np.ndarray, dtype: wp.dtype | type) -> bool:
        """
        Writes ``data`` into the existing device buffer if shape and dtype match, else allocates a
        new buffer. Returns ``True`` when an existing buffer had to be reallocated.
        """
        norm_dtype = wp.float32 if dtype is float else wp.int32 if dtype is int else dtype
        existing = getattr(self, attr, None)
        if existing is not None and existing.shape == data.shape and existing.dtype == norm_dtype:
            existing.assign(data)
            return False
        setattr(self, attr, wp.array(data, dtype=norm_dtype, device=self.model.device))
        return existing is not None

    def _read_layout(self) -> None:
        device = self.model.device
        cs = self.contact_config
        self.layout = peach_model.read_layout(
            self.model,
            friction_combine=self.friction_combine,
            body_spheres=cs.body_spheres if cs.body_collisions else "none",
            sphere_spacing=cs.sphere_spacing,
            spheres_per_shape=cs.spheres_per_shape,
            calf_spheres=cs.calf_spheres,
            skip_visual_only_shapes=cs.skip_visual_only_shapes,
        )
        lay = self.layout
        # The kernel reads each sphere as a BodySphere {int segment, center, radius}: store the segment as int32 bits.
        packed = lay.spheres.copy()
        packed.view(np.int32)[..., 0] = lay.spheres[..., 0].astype(np.int32)
        reallocated = False
        reallocated |= self._assign_or_alloc("_spheres", packed.reshape(-1), wp.float32)
        reallocated |= self._assign_or_alloc("_sphere_count", lay.sphere_count, wp.int32)
        if getattr(self, "_contacts", None) is not None:
            self._contacts.rigid_contact_shape0.assign(lay.slot_shape.reshape(-1))
            self._contacts.rigid_contact_shape1.fill_(lay.ground_shape)
        reallocated |= self._assign_or_alloc("_params", lay.params, wp.float32)
        reallocated |= self._assign_or_alloc("_free_q_start", lay.free_q_start, wp.int32)
        reallocated |= self._assign_or_alloc("_free_qd_start", lay.free_qd_start, wp.int32)
        reallocated |= self._assign_or_alloc("_leg_q", lay.leg_q.reshape(-1), wp.int32)
        reallocated |= self._assign_or_alloc("_leg_qd", lay.leg_qd.reshape(-1), wp.int32)
        reallocated |= self._assign_or_alloc("_seg_body", lay.seg_body.reshape(-1), wp.int32)
        reallocated |= self._assign_or_alloc("_seg_com", lay.seg_com.reshape(-1), wp.float32)
        reallocated |= self._build_models()
        if reallocated:
            _LOG.warning("SolverPeach buffers were reallocated; any captured CUDA graph must be recaptured")
        wp.synchronize_stream(wp.get_stream(device))

    @property
    def implicit_kd(self) -> float:
        """Joint damping assumed by implicit foot contact: configured value or largest leg ``joint_target_kd``."""
        if self._implicit_kd_cfg is not None:
            return float(self._implicit_kd_cfg)
        kd = self.model.joint_target_kd
        if kd is None or self.layout.world_count == 0:
            return 0.0
        return float(kd.numpy()[self.layout.leg_qd.reshape(-1)].max())

    def _build_models(self) -> bool:
        cs = self.contact_config
        raw = ext.build_models(
            self.layout.params,
            self._model_h,
            self.implicit_kd,
            cs.joint_friction,
            cs.joint_limit_ke,
            cs.joint_limit_kd,
        )
        reallocated = self._assign_or_alloc("_models", raw, wp.uint8)
        wp.synchronize_stream(wp.get_stream(self.model.device))
        return reallocated

    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        """
        Rebuilds the per-world native layout and contact slot mapping after model changes.

        Performs a full host-side layout read and buffer upload; terrain geometry is not rebuilt.
        """
        flags = int(flags)
        rebuild = (
            int(ModelFlags.BODY_INERTIAL_PROPERTIES)
            | int(ModelFlags.JOINT_PROPERTIES)
            | int(ModelFlags.JOINT_DOF_PROPERTIES)
            | int(ModelFlags.SHAPE_PROPERTIES)
        )
        for name in (
            "JOINT_DOF_FORCE_PROPERTIES",
            "JOINT_DOF_INERTIAL_PROPERTIES",
            "JOINT_DOF_REFERENCE_PROPERTIES",
            "MODEL_PROPERTIES",
        ):
            flag = getattr(ModelFlags, name, None)
            if flag is not None:
                rebuild |= int(flag)
        if flags & rebuild:
            self._read_layout()

    def reset(self, state: State, world_mask: wp.array | None = None, flags: int | None = None) -> None:
        """Resets solver state using ``SolverBase.reset``."""
        super().reset(state, world_mask, flags)

    @staticmethod
    def _ptr(a: wp.array | None) -> int:
        return 0 if a is None else int(a.ptr)

    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control | None,
        contacts: Contacts | None,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
    ) -> None:
        """
        Advances all worlds by ``dt`` seconds using ``ceil(dt / max_substep)`` substeps.

        If ``dt`` changes the substep size, the native models are rebuilt on the host; keep ``dt``
        constant when capturing CUDA graphs.
        """
        self.validate_observables(observables, self._contacts)
        substeps = max(1, int(math.ceil(dt / self.max_substep - 1.0e-6)))
        h = dt / substeps
        if abs(h - self._model_h) > 1.0e-9:
            self._model_h = h
            self._build_models()

        model = self.model
        contact_f = self._contact_f
        if observables is not None and observables.contact_f is not None:
            contact_f = observables.contact_f
        c = control
        stream = wp.get_stream(model.device)
        ext.step(
            self.layout.world_count,
            self._models.ptr,
            self._params.ptr,
            self._spheres.ptr,
            self._sphere_count.ptr,
            self._free_q_start.ptr,
            self._free_qd_start.ptr,
            self._leg_q.ptr,
            self._leg_qd.ptr,
            state_in.joint_q.ptr,
            state_in.joint_qd.ptr,
            self._ptr(c.joint_f if c is not None else None),
            self._ptr(c.joint_target_q if c is not None else None),
            self._ptr(c.joint_target_qd if c is not None else None),
            self._ptr(model.joint_target_ke),
            self._ptr(model.joint_target_kd),
            0,
            state_out.joint_q.ptr,
            state_out.joint_qd.ptr,
            contact_f.ptr,
            self._contacts.rigid_contact_normal.ptr,
            self.finite.ptr,
            float(h),
            int(substeps),
            self.terrain.arrays,
            self._native_contact,
            stream.cuda_stream,
            self.uniform_model,
            self._seg_body.ptr,
            self._seg_com.ptr,
            self._ptr(state_in.body_f),
        )
        if contact_f is not self._contact_f:
            wp.copy(self._contact_f, contact_f)
        eval_fk(model, state_out.joint_q, state_out.joint_qd, state_out)

    @property
    def contact_f(self) -> wp.array:
        """Force on the robot at each contact slot in the world frame [N], shape ``(world_count * SLOTS,)``."""
        return self._contact_f
