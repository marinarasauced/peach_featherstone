// =================================================================================================
// leg.cuh
//
// Date : 2026-11-19
// Created by : Marina NELSON
//
// This file contains a leg with hip, thigh, and calf bodies, one revolute joint per body, and
// its transforms at the current joint positions.
//
// =================================================================================================

#pragma once

#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/algebra_spatial/transform.hpp"
#include "peach_math/rotation.hpp"
#include "peach_featherstone/rigid_body_inertia.cuh"


namespace peach::featherstone::quadruped {

    inline constexpr int LEGS = 4;
    inline constexpr int NQ = 7 + 3 * LEGS;
    inline constexpr int NV = 6 + 3 * LEGS;

    using HipAxis = peach::math::AxisX;
    using ThighAxis = peach::math::AxisY;
    using CalfAxis = peach::math::AxisY;


    /**
     * @brief Leg consisting of hip, thigh, calf bodies with one revolute joint per body.
     */
    struct Leg {

        peach::math::Vector3f offset[3];
        RigidBodyInertia6f inertia[3];
        float armature[3];
        float damping[3];

        peach::math::Vector3f foot_in_calf;
    };


    /**
     * @brief Transforms of one leg at its current joint positions.
     * 
     * @details
     * The order of the transforms is base to hip, hip to thigh, and thigh to calf.
     */
    struct LegTransforms {

        peach::math::JointTransform<HipAxis> hip;
        peach::math::JointTransform<ThighAxis> thigh;
        peach::math::JointTransform<CalfAxis> calf;


        /**
         * @brief Builds the transforms of a leg at its joint positions.
         * 
         * @param leg Leg of the transforms.
         * @param q Positions of the hip, thigh, and calf joints in radians.
         * 
         * @return The transforms of the leg.
         */
        __host__ __device__ __forceinline__ static LegTransforms from_positions(
            const Leg& leg,
            const float* q
        )
        {
            return {
                {peach::math::AxisRotation<HipAxis>::from_angle(q[0]), leg.offset[0]},
                {peach::math::AxisRotation<ThighAxis>::from_angle(q[1]), leg.offset[1]},
                {peach::math::AxisRotation<CalfAxis>::from_angle(q[2]), leg.offset[2]}
            };
        }
    };

} // namespace peach::featherstone::quadruped
