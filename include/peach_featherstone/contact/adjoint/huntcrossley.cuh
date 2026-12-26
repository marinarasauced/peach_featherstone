// =================================================================================================
// huntcrossley.cuh
//
// Date : 2026-12-24
// Created by : Marina NELSON
//
// This file contains the reverse-mode adjoint of the Hunt-Crossley contact model on a distance
// sample.
//
// =================================================================================================

#pragma once

#include <cmath>

#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_featherstone/contact/contact.cuh"
#include "peach_featherstone/contact/huntcrossley.cuh"
#include "peach_featherstone/terrain.cuh"


namespace peach::featherstone::contact::adjoint {

    /**
     * @brief Adds the gradients of the Hunt-Crossley force on a distance sample on its inputs.
     * 
     * @param model Hunt-Crossley model.
     * @param surface Distance sample of the terrain at the sphere center.
     * @param center Sphere center in the world frame.
     * @param velocity Sphere velocity in the world frame.
     * @param radius Sphere radius in meters.
     * @param inverse_mass Inverse mass of the sphere along the normal in 1 / kg.
     * @param h Step size in seconds.
     * @param sample_gradient Gradients on the force, the point, the normal, and the penetration.
     * @param[out] surface_gradient_out Gradients on the normal and the distance of the sample.
     * @param[out] center_gradient_out Gradient on the sphere center.
     * @param[out] velocity_gradient_out Gradient on the sphere velocity.
     * 
     * @return The contact sample of the forward pass.
     */
    __host__ __device__ __forceinline__ Sample force(
        const HuntCrossley& model,
        const terrain::DistanceSample& surface,
        peach::math::Vector3f center,
        peach::math::Vector3f velocity,
        float radius,
        float inverse_mass,
        float h,
        const Sample& sample_gradient,
        terrain::DistanceSample& surface_gradient_out,
        peach::math::Vector3f& center_gradient_out,
        peach::math::Vector3f& velocity_gradient_out
    )
    {
        const peach::math::Vector3f normal = surface.normal;
        const float penetration = radius - surface.distance;
        const peach::math::Vector3f point = center - normal * radius;
        float penetration_gradient = sample_gradient.penetration;
        peach::math::Vector3f normal_gradient = sample_gradient.normal - sample_gradient.point * radius;

        center_gradient_out += sample_gradient.point;

        const auto finish = [&](Sample out) {
            surface_gradient_out.normal += normal_gradient;
            surface_gradient_out.distance -= penetration_gradient;

            return out;
        };

        if (!(penetration > 0.0f)) {
            return finish({peach::math::Vector3f::zero(), point, normal, penetration, false});
        }

        const float penetration_root = sqrtf(penetration);
        const float speed_along_normal = velocity.dot(normal);
        const float spring_force = model.stiffness * penetration * penetration_root;
        const float damper_coefficient = spring_force * model.damping;
        const float damper_denominator = 1.0f + h * damper_coefficient * inverse_mass;
        const float damper_gain = damper_coefficient / damper_denominator;
        const float normal_force = fmaxf(spring_force - damper_gain * speed_along_normal, 0.0f);

        if (normal_force == 0.0f) {
            return finish({peach::math::Vector3f::zero(), point, normal, penetration, true});
        }

        const peach::math::Vector3f tangential_velocity = velocity - normal * speed_along_normal;
        const float slip_speed_sq = tangential_velocity.norm_squared();
        const float slip_speed = sqrtf(slip_speed_sq);
        const float slip_tanh = tanhf(slip_speed / model.slip_velocity);
        const float slip_root = sqrtf(slip_speed_sq + model.epsilon * model.epsilon);
        const float friction_shape = slip_tanh / slip_root;
        const float friction_slope = model.friction * normal_force * friction_shape;
        const float friction_denominator = 1.0f + h * friction_slope * inverse_mass;
        const float friction_gain = friction_slope / friction_denominator;
        const peach::math::Vector3f force = normal * normal_force - tangential_velocity * friction_gain;

        const peach::math::Vector3f force_gradient = sample_gradient.force;
        float normal_force_gradient = force_gradient.dot(normal);
        peach::math::Vector3f tangential_velocity_gradient = force_gradient * -friction_gain;
        const float friction_gain_gradient = -force_gradient.dot(tangential_velocity);
        const float friction_slope_gradient = friction_gain_gradient / (friction_denominator * friction_denominator);

        normal_gradient += force_gradient * normal_force;
        normal_force_gradient += friction_slope_gradient * model.friction * friction_shape;

        if (slip_speed > 0.0f) {
            const float shape_slope = (1.0f - slip_tanh * slip_tanh) / (model.slip_velocity * slip_root) - slip_tanh * slip_speed / (slip_root * slip_root * slip_root);

            tangential_velocity_gradient += tangential_velocity * (friction_slope_gradient * model.friction * normal_force * shape_slope / slip_speed);
        }

        const float spring_force_gradient = normal_force_gradient;
        const float damper_gain_gradient = -normal_force_gradient * speed_along_normal;
        const float speed_along_normal_gradient = -normal_force_gradient * damper_gain - normal.dot(tangential_velocity_gradient);
        const float spring_total_gradient = spring_force_gradient + damper_gain_gradient * model.damping / (damper_denominator * damper_denominator);

        penetration_gradient += spring_total_gradient * 1.5f * model.stiffness * penetration_root;
        velocity_gradient_out += tangential_velocity_gradient + normal * speed_along_normal_gradient;
        normal_gradient += tangential_velocity_gradient * -speed_along_normal + velocity * speed_along_normal_gradient;

        return finish({force, point, normal, penetration, true});
    }

} // namespace peach::featherstone::contact::adjoint
