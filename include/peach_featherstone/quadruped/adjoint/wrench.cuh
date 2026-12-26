// =================================================================================================
// wrench.cuh
//
// Date : 2026-12-25
// Created by : Marina NELSON
//
// This file contains the reverse-mode adjoint of the mapping of an applied wrench to a spatial
// force on its body.
//
// =================================================================================================

#pragma once

#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_featherstone/base.cuh"
#include "peach_featherstone/quadruped/adjoint/segment.cuh"
#include "peach_featherstone/quadruped/leg.cuh"
#include "peach_featherstone/quadruped/wrench.cuh"


namespace peach::featherstone::quadruped::adjoint {

    /**
     * @brief Adds the gradients of the spatial force of an applied wrench on the pose, the joint angles of its leg, and the wrench.
     * 
     * @param wrench Applied wrench on the base or on a leg segment.
     * @param x Joint transforms of the leg of the wrench, unused for the base.
     * @param pose Pose of the base.
     * @param force_gradient Gradient on the spatial force on the body of the wrench.
     * @param[out] pose_gradient_out Gradient on the pose.
     * @param[out] q_gradient_out Gradient on the 3 joint angles of the leg, unused for the base.
     * @param[out] force_gradient_out Gradient on the world force of the wrench.
     * @param[out] torque_gradient_out Gradient on the world torque of the wrench.
     */
    __host__ __device__ __forceinline__ void add_body_wrench(
        const BodyWrench& wrench,
        const LegTransforms& x,
        const base::Pose& pose,
        peach::math::Force6f force_gradient,
        base::Pose& pose_gradient_out,
        float* q_gradient_out,
        peach::math::Vector3f& force_gradient_out,
        peach::math::Vector3f& torque_gradient_out
    )
    {
        if (!wrench.on_base() && !wrench.on_leg()) { return; }

        const peach::math::Vector3f force_in_segment_gradient = force_gradient.linear + force_gradient.angular.cross(wrench.point);

        to_segment(wrench.segment, x, pose, wrench.force, force_in_segment_gradient, pose_gradient_out, q_gradient_out, force_gradient_out);
        to_segment(wrench.segment, x, pose, wrench.torque, force_gradient.angular, pose_gradient_out, q_gradient_out, torque_gradient_out);
    }

} // namespace peach::featherstone::quadruped::adjoint
