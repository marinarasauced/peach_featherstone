// =================================================================================================
// foot.cuh
//
// Date : 2026-11-19
// Created by : Marina NELSON
//
// This file contains the foot point of a leg, its Jacobian, and the mapping of a world force on
// the foot to a spatial force on the calf.
//
// =================================================================================================

#pragma once

#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/algebra_spatial/transform.hpp"
#include "peach_math/rotation.hpp"
#include "peach_featherstone/base.cuh"
#include "peach_featherstone/quadruped/leg.cuh"
#include "peach_featherstone/rigid_body_inertia.cuh"


namespace peach::featherstone::quadruped {

    /**
     * @brief Foot point of a leg in the base frame and the columns of its Jacobian with respect to the joint rates.
     * 
     * @details
     * The foot velocity in the base frame is `base.linear + base.angular x p + sum_i columns[i] qd[i]`.
     * 
     * @param leg Leg associated with the foot.
     * @param x Joint transforms of the leg.
     * @param[out] columns_out Three Jacobian columns.
     * 
     * @return The foot point in the base frame.
     */
    __host__ __device__ __forceinline__ peach::math::Vector3f foot_jacobian(
        const Leg& leg,
        const LegTransforms& x,
        peach::math::Vector3f* columns_out
    )
    {
        const peach::math::Vector3f from_calf_in_thigh = peach::math::to_parent(x.calf.rotation, leg.foot_in_calf);
        const peach::math::Vector3f from_thigh_in_hip = peach::math::to_parent(x.thigh.rotation, x.calf.origin + from_calf_in_thigh);
        const peach::math::Vector3f from_hip_in_base = peach::math::to_parent(x.hip.rotation, x.thigh.origin + from_thigh_in_hip);

        columns_out[0] = -HipAxis::cross_axis(from_hip_in_base);
        columns_out[1] = peach::math::to_parent(x.hip.rotation, -ThighAxis::cross_axis(from_thigh_in_hip));
        columns_out[2] = peach::math::to_parent(x.hip.rotation, peach::math::to_parent(x.thigh.rotation, -CalfAxis::cross_axis(from_calf_in_thigh)));

        return x.hip.origin + from_hip_in_base;
    }


    /**
     * @brief Foot defined by its world position and velocity.
     * 
     * @details
     * The foot point is the center of the foot sphere.
     * The position is in meters and the velocity is in meters per second.
     */
    struct Foot {

        peach::math::Vector3f position;
        peach::math::Vector3f velocity;


        /**
         * @brief Builds the foot of a leg from the base pose, the base velocity, and the joint rates.
         * 
         * @param leg Leg associated with the foot.
         * @param x Joint transforms of the leg.
         * @param pose Floating base pose.
         * @param velocity Floating base velocity in the base frame.
         * @param qd Joint rates of the leg in radians per second.
         * 
         * @return The foot in the world frame.
         */
        __host__ __device__ __forceinline__ static Foot from_leg(
            const Leg& leg,
            const LegTransforms& x,
            const base::Pose& pose,
            const peach::math::Motion6f& velocity,
            const float* qd
        )
        {
            peach::math::Vector3f columns[3];
            const peach::math::Vector3f p = foot_jacobian(leg, x, columns);
            const peach::math::Vector3f v = velocity.linear + velocity.angular.cross(p) + columns[0] * qd[0] + columns[1] * qd[1] + columns[2] * qd[2];

            return {pose.position + pose.orientation.to_world(p), pose.orientation.to_world(v)};
        }
    };


    /**
     * @brief Returns the spatial force on the calf in the calf frame of a force in the world frame.
     * 
     * @param leg Leg associated with the foot.
     * @param x Joint transforms of the leg.
     * @param pose Floating base pose.
     * @param offset Point of application from the foot center in the world frame.
     * @param force Force in the world frame in newtons.
     * 
     * @return The spatial force on the calf.
     */
    __host__ __device__ __forceinline__ peach::math::Force6f calf_force(
        const Leg& leg,
        const LegTransforms& x,
        const base::Pose& pose,
        peach::math::Vector3f offset,
        peach::math::Vector3f force
    )
    {
        const auto to_calf = [&](peach::math::Vector3f w) {
            return peach::math::to_child(x.calf.rotation, peach::math::to_child(x.thigh.rotation, peach::math::to_child(x.hip.rotation, pose.orientation.to_body(w))));
        };

        return peach::math::Force6f::from_point_force(leg.foot_in_calf + to_calf(offset), to_calf(force));
    }

} // namespace peach::featherstone::quadruped
