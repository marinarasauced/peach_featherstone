// =================================================================================================
// joint.cuh
//
// Date : 2026-11-19
// Created by : Marina NELSON
//
// This file contains the command, the limits, and the limited torque of one joint.
//
// =================================================================================================

#pragma once

#include <cmath>

#include "peach_math/scalar.hpp"


namespace peach::featherstone::joint {

    /**
     * @brief Command of one joint.
     */
    struct Command {

        float q_des;
        float qd_des;
        float kp;
        float kd;
        float tau_ff;
    };


    /**
     * @brief Limits of one joint and its actuator.
     */
    struct Limits {

        float position_lower;
        float position_upper;
        float inverse_velocity_limit;
        float torque_limit;


        /**
         * @brief Builds the limits of a joint from its velocity limit.
         * 
         * @param position_lower Lower position limit in radians.
         * @param position_upper Upper position limit in radians.
         * @param velocity_limit Velocity limit in radians per second.
         * @param torque_limit Torque limit in newton meters.
         * 
         * @return The limits, with the inverse of `velocity_limit`.
         */
        __host__ __device__ __forceinline__ static constexpr Limits from_velocity_limit(
            float position_lower,
            float position_upper,
            float velocity_limit,
            float torque_limit
        )
        {
            return {position_lower, position_upper, velocity_limit > 0.0f ? 1.0f / velocity_limit : 0.0f, torque_limit};
        }
    };


    /**
     * @brief Torque of one joint and whether the limits changed it.
     */
    struct Torque {

        float tau;
        bool saturated;
    };


    /**
     * @brief Returns the torque of a joint that is actuated by a PDFF controller with position, velocity, and torque limits.
     * 
     * @param limits Position range, velocity limit, torque limit.
     * @param command Target position in radians, target velocity in radians per second, gains, and feed-forward torque in newton meters.
     * @param q Joint position in radians.
     * @param qd Joint velocity in radians per second.
     * 
     * @return The torque and the saturation flag.
     */
    __host__ __device__ __forceinline__ Torque torque(
        const Limits& limits,
        const Command& command,
        float q,
        float qd
    )
    {
        const float q_target = peach::math::clamp(command.q_des, limits.position_lower, limits.position_upper);
        const float tau = command.kp * (q_target - q) + command.kd * (command.qd_des - qd) + command.tau_ff;

        const float ratio = qd * limits.inverse_velocity_limit;
        const float lower = peach::math::clamp(limits.torque_limit * (-1.0f - ratio), -limits.torque_limit, limits.torque_limit);
        const float upper = peach::math::clamp(limits.torque_limit * (1.0f - ratio), -limits.torque_limit, limits.torque_limit);

        const bool below = tau < lower;
        const bool above = tau > upper;

        return {below ? lower : (above ? upper : tau), below || above};
    }

} // namespace peach::featherstone::joint
