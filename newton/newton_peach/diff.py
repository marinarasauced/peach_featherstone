"""
diff.py

Date : 2026-12-26
Created by : Marina NELSON

Differentiable ``peach_featherstone`` steps for PyTorch using the models, collision spheres, and
terrain of a ``SolverPeach``.

State rows follow the ``RobotState::to_array`` layout (37 floats): quaternion ``(w, x, y, z)``,
base position, 12 joint angles, base angular velocity and base-origin linear velocity in the base
frame, and 12 joint velocities. Joints are in peach order ``(FR, FL, RR, RL) x (hip, thigh, calf)``.
"""

from __future__ import annotations

import math

import torch
import warp as wp

import newton_peach_ext as ext

from .solver_peach import SolverPeach


QUAT, POS, Q, OMEGA, VEL, QD = 0, 4, 7, 19, 22, 25
NX = 37


def quat_rotate_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Rotates ``v`` from the body frame to the world frame by unit quaternion ``q`` (WXYZ order).

    Parameters
    ----------
    q : torch.Tensor
        Unit quaternion ``[..., 4]`` in ``(w, x, y, z)`` order.
    v : torch.Tensor
        Vector ``[..., 3]`` in the body frame.

    Returns
    -------
    torch.Tensor
        Rotated vector ``[..., 3]`` in the world frame.
    """
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def quat_rotate_inverse_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Rotates ``v`` from the world frame to the body frame by unit quaternion ``q`` (WXYZ order).

    Parameters
    ----------
    q : torch.Tensor
        Unit quaternion ``[..., 4]`` in ``(w, x, y, z)`` order.
    v : torch.Tensor
        Vector ``[..., 3]`` in the world frame.

    Returns
    -------
    torch.Tensor
        Rotated vector ``[..., 3]`` in the body frame.
    """
    w, u = q[..., :1], -q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


# Backwards-compatible aliases preserving the original WXYZ function names.
quat_rotate = quat_rotate_wxyz
quat_rotate_inverse = quat_rotate_inverse_wxyz


class _Step(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, tau: torch.Tensor, world: torch.Tensor, sim: PeachDiff) -> torch.Tensor:
        x = x.detach().contiguous().float()
        tau = tau.detach().contiguous().float()
        out = torch.empty_like(x)
        sim._launch(False, world, x, tau, out=out)
        ctx.save_for_backward(x, tau, world)
        ctx.sim = sim
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        x, tau, world = ctx.saved_tensors
        x_grad = torch.empty_like(x)
        tau_grad = torch.empty_like(tau)
        out_grad = torch.zeros_like(x) if grad_out is None else grad_out.contiguous().float()
        ctx.sim._launch(True, world, x, tau, out_grad=out_grad, x_grad=x_grad, tau_grad=tau_grad)
        return x_grad, tau_grad, None, None


class _StepWithFeet(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        tau: torch.Tensor,
        world: torch.Tensor,
        sim: PeachDiff,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x.detach().contiguous().float()
        tau = tau.detach().contiguous().float()
        out = torch.empty_like(x)
        feet = torch.empty(x.shape[0], 4, 3, device=x.device, dtype=torch.float32)
        normals = torch.empty(x.shape[0], 4, 3, device=x.device, dtype=torch.float32)
        sim._launch(False, world, x, tau, out=out, feet=feet, normals=normals)
        ctx.save_for_backward(x, tau, world)
        ctx.mark_non_differentiable(normals)
        ctx.sim = sim
        return out, feet, normals

    @staticmethod
    def backward(
        ctx,
        grad_out: torch.Tensor | None,
        grad_feet: torch.Tensor | None,
        grad_normals: torch.Tensor | None,
    ):
        x, tau, world = ctx.saved_tensors
        x_grad = torch.empty_like(x)
        tau_grad = torch.empty_like(tau)
        out_grad = torch.zeros_like(x) if grad_out is None else grad_out.contiguous().float()
        feet_grad = None if grad_feet is None else grad_feet.contiguous().float()
        ctx.sim._launch(True, world, x, tau, out_grad=out_grad, x_grad=x_grad, tau_grad=tau_grad, feet_grad=feet_grad)
        return x_grad, tau_grad, None, None


class PeachDiff:
    """Differentiable physics steps over the worlds owned by a ``SolverPeach``."""

    def __init__(self, solver: SolverPeach, physics_dt: float) -> None:
        self.solver = solver
        self.substeps = max(1, int(math.ceil(physics_dt / solver.max_substep - 1.0e-6)))
        self.h = physics_dt / self.substeps
        if self.substeps > ext.MAX_DIFF_SUBSTEPS:
            raise ValueError(f"{self.substeps} substeps per physics step; at most {ext.MAX_DIFF_SUBSTEPS}")
        if abs(solver._model_h - self.h) > 1.0e-9:
            solver._model_h = self.h
            solver._build_models()
        lay = solver.layout
        dev = wp.device_to_torch(solver.model.device)
        self.device = dev
        self.free_q_start = torch.as_tensor(lay.free_q_start, device=dev, dtype=torch.long)
        self.free_qd_start = torch.as_tensor(lay.free_qd_start, device=dev, dtype=torch.long)
        self.leg_q = torch.as_tensor(lay.leg_q.reshape(-1, 12), device=dev, dtype=torch.long)
        self.leg_qd = torch.as_tensor(lay.leg_qd.reshape(-1, 12), device=dev, dtype=torch.long)
        params = torch.as_tensor(lay.params, device=dev, dtype=torch.float32)
        self.newton_com = params[:, ext.PARAM_NEWTON_COM:ext.PARAM_NEWTON_COM + 3].contiguous()

    def _launch(
        self,
        backward: bool,
        world: torch.Tensor,
        x: torch.Tensor,
        tau: torch.Tensor,
        out: torch.Tensor | None = None,
        out_grad: torch.Tensor | None = None,
        x_grad: torch.Tensor | None = None,
        tau_grad: torch.Tensor | None = None,
        feet: torch.Tensor | None = None,
        feet_grad: torch.Tensor | None = None,
        normals: torch.Tensor | None = None,
    ) -> None:
        s = self.solver
        stream = torch.cuda.current_stream(x.device).cuda_stream
        world = world.to(torch.int32).contiguous()
        common = (
            x.shape[0],
            s._models.ptr,
            s._params.ptr,
            s._spheres.ptr,
            s._sphere_count.ptr,
            world.data_ptr(),
            x.data_ptr(),
            tau.data_ptr(),
        )
        if backward:
            assert out_grad is not None and x_grad is not None and tau_grad is not None
            ext.diff_step_backward(
                *common,
                out_grad.data_ptr(),
                x_grad.data_ptr(),
                tau_grad.data_ptr(),
                self.h,
                self.substeps,
                s.terrain.arrays,
                s._native_contact,
                stream,
                0 if feet_grad is None else feet_grad.data_ptr(),
            )
        else:
            assert out is not None
            ext.diff_step(
                *common,
                out.data_ptr(),
                self.h,
                self.substeps,
                s.terrain.arrays,
                s._native_contact,
                stream,
                0 if feet is None else feet.data_ptr(),
                0 if normals is None else normals.data_ptr(),
            )

    def step(self, x: torch.Tensor, tau: torch.Tensor, world: torch.Tensor) -> torch.Tensor:
        """
        Runs one differentiable physics step (all substeps) per row with joint torques ``tau``.

        Parameters
        ----------
        x : torch.Tensor
            Current states ``[B, 37]``.
        tau : torch.Tensor
            Joint torques ``[B, 12]`` in peach leg order.
        world : torch.Tensor
            World index ``[B]`` for each batch row.

        Returns
        -------
        torch.Tensor
            Next states ``[B, 37]``.
        """
        return _Step.apply(x, tau, world, self)

    def step_with_feet(
        self,
        x: torch.Tensor,
        tau: torch.Tensor,
        world: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Runs one differentiable physics step and returns substep-averaged foot forces and normals.

        Parameters
        ----------
        x : torch.Tensor
            Current states ``[B, 37]``.
        tau : torch.Tensor
            Joint torques ``[B, 12]`` in peach leg order.
        world : torch.Tensor
            World index ``[B]`` for each batch row.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            ``(next_state [B, 37], foot_force [B, 4, 3], foot_normal [B, 4, 3])`` in peach leg order
            and world frame. ``foot_normal`` is non-differentiable.
        """
        return _StepWithFeet.apply(x, tau, world, self)

    def state_from_newton(
        self,
        joint_q: torch.Tensor,
        joint_qd: torch.Tensor,
        world: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Builds peach states ``[W, 37]`` from flat Newton ``joint_q`` and ``joint_qd`` views.

        Parameters
        ----------
        joint_q : torch.Tensor
            Flat Newton generalized positions.
        joint_qd : torch.Tensor
            Flat Newton generalized velocities.
        world : torch.Tensor | None, optional
            World indices to read; defaults to all worlds.

        Returns
        -------
        torch.Tensor
            States in ``RobotState::to_array`` layout.
        """
        if world is None:
            world = torch.arange(self.free_q_start.shape[0], device=self.device)
        fq, fd = self.free_q_start[world], self.free_qd_start[world]
        ar7 = torch.arange(7, device=self.device)
        ar6 = torch.arange(6, device=self.device)
        free_q = joint_q[fq[:, None] + ar7]
        free_qd = joint_qd[fd[:, None] + ar6]
        quat = torch.cat([free_q[:, 6:7], free_q[:, 3:6]], -1)
        quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1.0e-12)
        omega_w = free_qd[:, 3:6]
        v_origin_w = free_qd[:, 0:3] - torch.cross(omega_w, quat_rotate_wxyz(quat, self.newton_com[world]), dim=-1)
        x = torch.empty(world.shape[0], NX, device=self.device)
        x[:, QUAT:QUAT + 4] = quat
        x[:, POS:POS + 3] = free_q[:, 0:3]
        x[:, Q:Q + 12] = joint_q[self.leg_q[world]]
        x[:, OMEGA:OMEGA + 3] = quat_rotate_inverse_wxyz(quat, omega_w)
        x[:, VEL:VEL + 3] = quat_rotate_inverse_wxyz(quat, v_origin_w)
        x[:, QD:QD + 12] = joint_qd[self.leg_qd[world]]
        return x

    def com_velocity_body(self, x: torch.Tensor, world: torch.Tensor) -> torch.Tensor:
        """Linear velocity of the Newton base center of mass expressed in the base frame."""
        return x[:, VEL:VEL + 3] + torch.cross(x[:, OMEGA:OMEGA + 3], self.newton_com[world], dim=-1)
