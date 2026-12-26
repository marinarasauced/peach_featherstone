// =================================================================================================
// segment.cuh
//
// Date : 2026-12-25
// Created by : Marina NELSON
//
// This file contains the reverse-mode adjoint of the map of a world vector to the frame of a
// segment.
//
// =================================================================================================

#pragma once

#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/rotation.hpp"
#include "peach_featherstone/adjoint/base.cuh"
#include "peach_featherstone/base.cuh"
#include "peach_featherstone/quadruped/adjoint/foot.cuh"
#include "peach_featherstone/quadruped/leg.cuh"
#include "peach_featherstone/quadruped/segment.cuh"


namespace peach::featherstone::quadruped::adjoint {

    /**
     * @brief Adds the gradients of r = to_segment(segment, transforms, pose, w) on the pose, the joint angles of its leg, and w.
     * 
     * @param segment Segment of the body, numbered as in segment.cuh.
     * @param x Joint transforms of the leg of the segment, unused for the base.
     * @param pose Pose of the base.
     * @param w World vector.
     * @param r_gradient Gradient on the vector in the frame of the segment.
     * @param[out] pose_gradient_out Gradient on the pose.
     * @param[out] q_gradient_out Gradient on the 3 joint angles of the leg, unused for the base.
     * @param[out] w_gradient_out Gradient on w.
     */
    __host__ __device__ __forceinline__ void to_segment(
        int segment,
        const LegTransforms& x,
        const base::Pose& pose,
        peach::math::Vector3f w,
        peach::math::Vector3f r_gradient,
        base::Pose& pose_gradient_out,
        float* q_gradient_out,
        peach::math::Vector3f& w_gradient_out
    )
    {
        const peach::math::Vector3f in_base = pose.orientation.to_body(w);
        peach::math::Vector3f in_base_gradient = r_gradient;

        if (segment != BASE_SEGMENT) {
            const int k = (segment - 1) % LEG_SEGMENTS;
            const peach::math::Vector3f in_hip = peach::math::to_child(x.hip.rotation, in_base);
            peach::math::Vector3f in_hip_gradient = r_gradient;

            if (k >= 1) {
                peach::math::Vector3f in_thigh_gradient = r_gradient;

                if (k == 2) {
                    in_thigh_gradient = peach::math::Vector3f::zero();
                    impl::to_child(x.calf.rotation, peach::math::to_child(x.thigh.rotation, in_hip), r_gradient, in_thigh_gradient, q_gradient_out[2]);
                }

                in_hip_gradient = peach::math::Vector3f::zero();
                impl::to_child(x.thigh.rotation, in_hip, in_thigh_gradient, in_hip_gradient, q_gradient_out[1]);
            }

            in_base_gradient = peach::math::Vector3f::zero();
            impl::to_child(x.hip.rotation, in_base, in_hip_gradient, in_base_gradient, q_gradient_out[0]);
        }

        base::adjoint::impl::to_body(pose.orientation, w, in_base_gradient, pose_gradient_out.orientation, w_gradient_out);
    }

} // namespace peach::featherstone::quadruped::adjoint
