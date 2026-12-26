// =================================================================================================
// state.cuh
//
// Date : 2026-11-19
// Created by : Marina NELSON
//
// This file contains the state and the command of all joints of the quadruped, and their
// packing per leg and joint.
//
// =================================================================================================

#pragma once

#include <cstddef>

#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/algebra_spatial/transform.hpp"
#include "peach_math/quaternion.hpp"
#include "peach_featherstone/base.cuh"
#include "peach_featherstone/joint.cuh"
#include "peach_featherstone/quadruped/leg.cuh"
#include "peach_featherstone/rigid_body_inertia.cuh"


namespace peach::featherstone::quadruped {

    /// Number of joints.
    inline constexpr int JOINTS = 3 * LEGS;

    /// Length of the state vector.
    inline constexpr std::size_t NX = NQ + NV;


    namespace offset {

        inline constexpr int QUAT = 0;
        inline constexpr int POS = QUAT + 4;
        inline constexpr int Q = POS + 3;
        inline constexpr int OMEGA = Q + JOINTS;
        inline constexpr int VEL = OMEGA + 3;
        inline constexpr int QD = VEL + 3;

        static_assert(static_cast<std::size_t>(QD + JOINTS) == NX);

    } // namespace offset


    /**
     * @brief Writes values per leg and joint to an array, leg by leg.
     * 
     * @param v Values per leg and joint.
     * @param[out] out Array of `JOINTS` floats.
     */
    __host__ __device__ __forceinline__ void joints_to_array(
        const float (&v)[LEGS][3],
        float* out
    )
    {
        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                out[3 * l + j] = v[l][j];
            }
        }
    }


    /**
     * @brief Reads values per leg and joint from an array, leg by leg.
     * 
     * @param in Array of `JOINTS` floats.
     * @param[out] v Values per leg and joint.
     */
    __host__ __device__ __forceinline__ void joints_from_array(
        const float* in,
        float (&v)[LEGS][3]
    )
    {
        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                v[l][j] = in[3 * l + j];
            }
        }
    }


    /**
     * @brief Command of all joints, leg by leg with hip, thigh, and calf.
     */
    struct Command {

        joint::Command joint[JOINTS];
    };


    /**
     * @brief Velocity and joint positions of the robot.
     * 
     * @details
     * The base pose is not part of the state, because the dynamics receive it only through gravity and external forces.
     */
    struct State {

        peach::math::Motion6f base_velocity;
        float q[LEGS][3];
        float qd[LEGS][3];
    };


    /**
     * @brief Generalized acceleration of the robot.
     * 
     * @details
     * The base acceleration is the spatial acceleration in the base frame.
     * The joint accelerations are in radians per second squared.
     */
    struct GeneralizedAcceleration {

        peach::math::Motion6f base_acceleration;
        float qdd[LEGS][3];

        __host__ __device__ __forceinline__ static GeneralizedAcceleration zero() { return {}; }


        /**
         * @brief Builds the generalized acceleration from an array.
         * 
         * @param a Array of `NV` floats, containing the base acceleration and the joint accelerations leg by leg.
         * 
         * @return The generalized acceleration.
         */
        __host__ __device__ __forceinline__ static GeneralizedAcceleration from_array(
            const float* a
        )
        {
            GeneralizedAcceleration out{};

            out.base_acceleration = peach::math::Motion6f::from_array(a);
            joints_from_array(a + 6, out.qdd);

            return out;
        }


        /**
         * @brief Writes the generalized acceleration to an array.
         * 
         * @param[out] a Array of `NV` floats, containing the base acceleration and the joint accelerations leg by leg.
         */
        __host__ __device__ __forceinline__ void to_array(
            float* a
        ) const
        {
            base_acceleration.to_array(a);
            joints_to_array(qdd, a + 6);
        }
    };


    /**
     * @brief Generalized force of the robot.
     * 
     * @details
     * The base force is the spatial force on the base in the base frame.
     * The joint torques are in newton meters.
     */
    struct GeneralizedForce {

        peach::math::Force6f base_force;
        float tau[LEGS][3];


        /**
         * @brief Writes the generalized force to an array.
         * 
         * @param[out] f Array of `NV` floats, containing the base force and the joint torques leg by leg.
         */
        __host__ __device__ __forceinline__ void to_array(
            float* f
        ) const
        {
            base_force.to_array(f);
            joints_to_array(tau, f + 6);
        }
    };


    /**
     * @brief External spatial forces on each body in that body's frame.
     * 
     * @details
     * The leg forces act on the hip, the thigh, and the calf of each leg.
     */
    struct ExternalForces {

        peach::math::Force6f base_force;
        peach::math::Force6f leg_forces[LEGS][3];

        __host__ __device__ __forceinline__ static ExternalForces zero() { return {}; }
    };


    /**
     * @brief Base pose and state of the robot.
     */
    struct RobotState {

        base::Pose pose;
        State state;


        /**
         * @brief Builds the robot state from a state vector.
         * 
         * @param x State vector of `NX` floats in the layout of `offset`.
         * 
         * @return The robot state.
         */
        __host__ __device__ __forceinline__ static RobotState from_array(
            const float* x
        )
        {
            RobotState s{};

            s.pose.position = peach::math::Vector3f::from_array(x + offset::POS);
            s.pose.orientation = peach::math::Quaternionf{x[offset::QUAT], x[offset::QUAT + 1], x[offset::QUAT + 2], x[offset::QUAT + 3]};
            s.state.base_velocity = peach::math::Motion6f{peach::math::Vector3f::from_array(x + offset::OMEGA), peach::math::Vector3f::from_array(x + offset::VEL)};
            joints_from_array(x + offset::Q, s.state.q);
            joints_from_array(x + offset::QD, s.state.qd);

            return s;
        }


        /**
         * @brief Writes the robot state to a state vector.
         * 
         * @param[out] x State vector of `NX` floats in the layout of `offset`.
         */
        __host__ __device__ __forceinline__ void to_array(
            float* x
        ) const
        {
            const peach::math::Quaternionf o = pose.orientation;

            x[offset::QUAT] = o.w;
            x[offset::QUAT + 1] = o.x;
            x[offset::QUAT + 2] = o.y;
            x[offset::QUAT + 3] = o.z;
            pose.position.to_array(x + offset::POS);
            state.base_velocity.angular.to_array(x + offset::OMEGA);
            state.base_velocity.linear.to_array(x + offset::VEL);
            joints_to_array(state.q, x + offset::Q);
            joints_to_array(state.qd, x + offset::QD);
        }
    };

} // namespace peach::featherstone::quadruped
