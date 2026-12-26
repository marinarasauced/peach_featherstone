// =================================================================================================
// base.cuh
//
// Date : 2026-11-19
// Created by : Marina NELSON
//
// This file contains the pose of the floating base, the gravity in the base frame, and the
// semi-implicit Euler step of the base.
//
// =================================================================================================

#pragma once

#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/algebra_spatial/transform.hpp"
#include "peach_math/quaternion.hpp"
#include "peach_featherstone/rigid_body_inertia.cuh"


namespace peach::featherstone::base {

    /**
     * @brief Position and orientation of the floating base.
     * 
     * @details
     * The position is in the world frame in meters.
     * The orientation is from the base frame to the world frame.
     */
    struct Pose {

        peach::math::Vector3f position;
        peach::math::Quaternionf orientation;

        /**
         * @brief Returns the gravitational acceleration vector in the base frame.
         * 
         * @param g Gravitational acceleration in the world frame.
         * 
         * @return Gravitational acceleration in the base frame.
         */
        __host__ __device__ __forceinline__ peach::math::Vector3f gravity(
            peach::math::Vector3f g
        ) const
        {
            return orientation.to_body(g);
        }
    };


    /**
     * @brief Semi-implicit Euler step of the floating base.
     * 
     * @param pose Floating base pose.
     * @param velocity Floating base velocity in the base frame.
     * @param acceleration Floating base acceleration in the base frame.
     * @param h Step size in seconds.
     * @param[out] pose_out Floating base pose after the step.
     * @param[out] velocity_out Floating base velocity after the step.
     */
    __host__ __device__ __forceinline__ void semi_implicit_euler_step(
        const Pose& pose,
        peach::math::Motion6f velocity,
        peach::math::Motion6f acceleration,
        float h,
        Pose& pose_out,
        peach::math::Motion6f& velocity_out
    )
    {
        const peach::math::Vector3f velocity_angular = velocity.angular + acceleration.angular * h;
        const peach::math::Vector3f velocity_linear = velocity.linear + (acceleration.linear + velocity.angular.cross(velocity.linear)) * h;
        const peach::math::Quaternionf diff = peach::math::Quaternionf::from_rotation_vector(velocity_angular * h);

        pose_out = Pose{pose.position + pose.orientation.to_world(velocity_linear) * h, (pose.orientation * diff).normalized()};
        velocity_out = peach::math::Motion6f{velocity_angular, diff.to_body(velocity_linear)};
    }

} // namespace peach::featherstone::base
