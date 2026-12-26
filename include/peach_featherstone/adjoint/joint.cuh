// =================================================================================================
// joint.cuh
//
// Date : 2026-12-24
// Created by : Marina NELSON
//
// This file contains the reverse-mode adjoint of the limited torque of one joint.
//
// =================================================================================================

#pragma once

#include "peach_math/scalar.hpp"
#include "peach_featherstone/joint.cuh"


namespace peach::featherstone::joint::adjoint {

    namespace impl {

        /**
         * @brief Returns the gradient of `peach::math::clamp` on its value.
         * 
         * @param value Value to clamp.
         * @param lower Lower bound.
         * @param upper Upper bound.
         * @param clamped_gradient Gradient on the clamped value.
         * 
         * @return The gradient on the value.
         */
        __host__ __device__ __forceinline__ float clamp(
            float value,
            float lower,
            float upper,
            float clamped_gradient
        )
        {
            return (value > lower && value < upper) ? clamped_gradient : 0.0f;
        }

    } // namespace impl


    /**
     * @brief Adds the gradients of the limited torque of a joint on the command and on the joint state.
     * 
     * @param limits Position range, velocity limit, torque limit.
     * @param command Target position in radians, target velocity in radians per second, gains, and feed-forward torque in newton meters.
     * @param q Joint position in radians.
     * @param qd Joint velocity in radians per second.
     * @param tau_gradient Gradient on the torque.
     * @param[out] command_gradient_out Gradient on the command.
     * @param[out] q_gradient_out Gradient on the joint position.
     * @param[out] qd_gradient_out Gradient on the joint velocity.
     * 
     * @return The torque and the saturation flag of the forward pass.
     */
    __host__ __device__ __forceinline__ Torque torque(
        const Limits& limits,
        const Command& command,
        float q,
        float qd,
        float tau_gradient,
        Command& command_gradient_out,
        float& q_gradient_out,
        float& qd_gradient_out
    )
    {
        const float q_target = peach::math::clamp(command.q_des, limits.position_lower, limits.position_upper);
        const float tau = command.kp * (q_target - q) + command.kd * (command.qd_des - qd) + command.tau_ff;
        const float ratio = qd * limits.inverse_velocity_limit;
        const float lower_value = limits.torque_limit * (-1.0f - ratio);
        const float upper_value = limits.torque_limit * (1.0f - ratio);
        const float lower = peach::math::clamp(lower_value, -limits.torque_limit, limits.torque_limit);
        const float upper = peach::math::clamp(upper_value, -limits.torque_limit, limits.torque_limit);
        const bool below = tau < lower;
        const bool above = tau > upper;

        if (below || above) {
            const float bound_value = below ? lower_value : upper_value;
            const float bound_gradient = impl::clamp(bound_value, -limits.torque_limit, limits.torque_limit, tau_gradient);

            qd_gradient_out -= bound_gradient * limits.torque_limit * limits.inverse_velocity_limit;

            return {below ? lower : upper, true};
        }

        command_gradient_out.q_des += impl::clamp(command.q_des, limits.position_lower, limits.position_upper, command.kp * tau_gradient);
        command_gradient_out.kp += (q_target - q) * tau_gradient;
        command_gradient_out.qd_des += command.kd * tau_gradient;
        command_gradient_out.kd += (command.qd_des - qd) * tau_gradient;
        command_gradient_out.tau_ff += tau_gradient;
        q_gradient_out -= command.kp * tau_gradient;
        qd_gradient_out -= command.kd * tau_gradient;

        return {tau, false};
    }

} // namespace peach::featherstone::joint::adjoint
