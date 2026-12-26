// =================================================================================================
// wrench.cuh
//
// Date : 2026-12-25
// Created by : Marina NELSON
//
// This file contains the applied wrenches on the base and on the leg segments, 
// such as pushes, and the mapping of a wrench to a spatial force on its body.
//
// =================================================================================================

#pragma once

#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_featherstone/base.cuh"
#include "peach_featherstone/quadruped/leg.cuh"
#include "peach_featherstone/quadruped/segment.cuh"
#include "peach_featherstone/quadruped/state.cuh"


namespace peach::featherstone::quadruped {

    /**
     * @brief Applied wrench on the base or on a leg segment.
     *
     * @details
     * The segment is numbered as in segment.cuh.
     * A negative segment turns the wrench off.
     * The point is in the frame of the segment in meters, for example the center of mass of the segment.
     * The force in newtons acts at the point, and the torque in newton meters is free. Both are in the world frame.
     */
    struct BodyWrench {

        int segment;
        peach::math::Vector3f point;
        peach::math::Vector3f force;
        peach::math::Vector3f torque;

        /// Returns true if the wrench is on the base.
        __host__ __device__ __forceinline__ bool on_base() const { return segment == BASE_SEGMENT; }


        /// Returns true if the wrench is on a leg segment.
        __host__ __device__ __forceinline__ bool on_leg() const { return segment > BASE_SEGMENT && segment <= LEGS * LEG_SEGMENTS; }


        /// Returns the leg of a wrench on a leg segment.
        __host__ __device__ __forceinline__ int leg() const { return (segment - 1) / LEG_SEGMENTS; }


        /// Returns the segment in its leg of a wrench on a leg segment : 0 hip, 1 thigh, 2 calf.
        __host__ __device__ __forceinline__ int leg_segment() const { return (segment - 1) % LEG_SEGMENTS; }
    };



    /**
     * @brief Adds an applied wrench to the external forces on its body.
     *
     * @param wrench Applied wrench on the base or on a leg segment.
     * @param transforms Joint transforms of each leg.
     * @param pose Pose of the base.
     * @param[out] lambda_out External forces that receive the wrench.
     */
    __host__ __device__ __forceinline__ void add_body_wrench(
        const BodyWrench& wrench,
        const LegTransforms (&transforms)[LEGS],
        const base::Pose& pose,
        ExternalForces& lambda_out
    )
    {
        if (!wrench.on_base() && !wrench.on_leg()) { return; }

        peach::math::Force6f f = peach::math::Force6f::from_point_force(wrench.point, to_segment(wrench.segment, transforms, pose, wrench.force));

        f.angular += to_segment(wrench.segment, transforms, pose, wrench.torque);

        if (wrench.on_base()) {
            lambda_out.base_force += f;
        }
        else {
            lambda_out.leg_forces[wrench.leg()][wrench.leg_segment()] += f;
        }
    }

} // namespace peach::featherstone::quadruped
