// =================================================================================================
// model.cuh
//
// Date : 2026-12-24
// Created by : Marina NELSON
//
// This file contains the reverse-mode adjoint of one step of the quadruped model on a distance
// field with the Hunt-Crossley contact, with the collision spheres, the applied wrenches, 
// the joint friction, and the soft joint stops.
//
// =================================================================================================

#pragma once

#include <cmath>

#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_featherstone/adjoint/base.cuh"
#include "peach_featherstone/adjoint/joint.cuh"
#include "peach_featherstone/adjoint/terrain.cuh"
#include "peach_featherstone/base.cuh"
#include "peach_featherstone/contact/adjoint/huntcrossley.cuh"
#include "peach_featherstone/contact/huntcrossley.cuh"
#include "peach_featherstone/joint.cuh"
#include "peach_featherstone/quadruped/adjoint/bodies.cuh"
#include "peach_featherstone/quadruped/adjoint/foot.cuh"
#include "peach_featherstone/quadruped/adjoint/sphere.cuh"
#include "peach_featherstone/quadruped/adjoint/wrench.cuh"
#include "peach_featherstone/quadruped/foot.cuh"
#include "peach_featherstone/quadruped/model.cuh"
#include "peach_featherstone/quadruped/sphere.cuh"
#include "peach_featherstone/quadruped/wrench.cuh"
#include "peach_featherstone/quadruped/state.cuh"
#include "peach_featherstone/terrain.cuh"


namespace peach::featherstone::quadruped::adjoint {

    /**
     * @brief Gradients of one step on the robot state and on the joint command.
     */
    struct StepGradient {

        RobotState state;
        Command command;

        __host__ __device__ __forceinline__ static StepGradient zero() { return {}; }
    };


    namespace impl {

        /// Contact of a foot or a sphere and the values of its forward pass that the adjoint needs.
        struct ContactPass {
            peach::math::Vector3f position;
            peach::math::Vector3f velocity;
            terrain::DistanceSample surface;
            float inverse_mass;
            contact::Sample sample;
        };


        /**
         * @brief Adds the gradients of the contact of a sphere at a world point on the point and its velocity.
         *
         * @param field Distance field.
         * @param model Hunt-Crossley model.
         * @param pass Forward pass of the contact.
         * @param radius Sphere radius in meters.
         * @param h Step size in seconds.
         * @param normal_gradient Gradient on the contact normal.
         * @param force_gradient Gradient on the contact force.
         * @param[out] position_gradient_out Gradient on the world point.
         * @param[out] velocity_gradient_out Gradient on the world velocity.
         */
        __host__ __device__ __forceinline__ void contact(
            const terrain::DistanceField& field,
            const contact::HuntCrossley& model,
            const ContactPass& pass,
            float radius,
            float h,
            peach::math::Vector3f normal_gradient,
            peach::math::Vector3f force_gradient,
            peach::math::Vector3f& position_gradient_out,
            peach::math::Vector3f& velocity_gradient_out
        )
        {
            const contact::Sample sample_gradient{force_gradient, peach::math::Vector3f::zero(), normal_gradient, 0.0f, false};
            terrain::DistanceSample surface_gradient{peach::math::Vector3f::zero(), peach::math::Vector3f::zero(), 0.0f};

            contact::adjoint::force(model, pass.surface, pass.position, pass.velocity, radius, pass.inverse_mass, h, sample_gradient, surface_gradient, position_gradient_out, velocity_gradient_out);
            terrain::adjoint::distance(field, pass.position, surface_gradient, position_gradient_out);
        }


        /**
         * @brief Returns the forward pass of the contact of a sphere at a world point.
         *
         * @param field Distance field.
         * @param model Hunt-Crossley model.
         * @param pose Pose of the base.
         * @param position World position of the sphere center.
         * @param velocity World velocity of the sphere center.
         * @param inverse_mass_matrix Inverse mass matrix in the base frame, or null to use `inverse_mass`.
         * @param inverse_mass Inverse mass when there is no matrix.
         * @param radius Sphere radius in meters.
         * @param h Step size in seconds.
         *
         * @return The forward pass of the contact.
         */
        __host__ __device__ __forceinline__ ContactPass contact_pass(
            const terrain::DistanceField& field,
            const contact::HuntCrossley& model,
            const base::Pose& pose,
            peach::math::Vector3f position,
            peach::math::Vector3f velocity,
            const peach::math::Symmetric3f* inverse_mass_matrix,
            float inverse_mass,
            float radius,
            float h
        )
        {
            ContactPass pass{position, velocity, field.distance(position), inverse_mass, {}};

            if (inverse_mass_matrix != nullptr) {
                const peach::math::Vector3f n = pose.orientation.to_body(pass.surface.normal);

                pass.inverse_mass = fmaxf(n.dot(inverse_mass_matrix->multiply_vector3(n)), 0.0f);
            }

            pass.sample = model.force(pass.surface, position, velocity, radius, pass.inverse_mass, h);

            return pass;
        }

    } // namespace impl


    /**
     * @brief Adds the gradients of one step of the robot on a distance field on the state and the joint command.
     *
     * @details
     * The gradients are exact for the active branches of the forward step.
     * The implicit term `hd` contributes `-w qdd` per joint through `kd` and the friction slope.
     * The inverse masses of the implicit contacts, the model, the terrain, and the applied wrench values are treated as constants (wrenches contribute through their body frames).
     *
     * @param model Robot model.
     * @param s Robot state.
     * @param command Joint command.
     * @param field Distance field.
     * @param contact Hunt-Crossley model of the feet and the spheres.
     * @param spheres Collision spheres, or null if there are none.
     * @param sphere_count Number of collision spheres.
     * @param wrenches Applied wrenches, or null if there are none.
     * @param wrench_count Number of applied wrenches.
     * @param h Step size in seconds.
     * @param next_gradient Gradient on the state after the step.
     * @param[out] gradient_out Gradients on the state and the command.
     * @param foot_force_gradient Gradients on the contact forces of the feet (world frame, one per leg) that the step returns, or null if there are none.
     *
     * @return The state after the step.
     */
    template <StepOptions Options>
    __host__ __device__ __forceinline__ RobotState step(
        const BasicModel<Options>& model,
        const RobotState& s,
        const Command& command,
        const terrain::DistanceField& field,
        const contact::HuntCrossley& contact,
        const BodySphere* spheres,
        int sphere_count,
        const BodyWrench* wrenches,
        int wrench_count,
        float h,
        const RobotState& next_gradient,
        StepGradient& gradient_out,
        const peach::math::Vector3f* foot_force_gradient = nullptr
    )
    {
        const Bodies& bodies = model.bodies;
        LegTransforms transforms[LEGS];

        bodies.transforms(s.state.q, transforms);

        ExternalForces lambda = ExternalForces::zero();
        impl::ContactPass feet[LEGS];

        #pragma unroll
        for (int l = 0; l < LEGS; ++l) {
            const Foot f = Foot::from_leg(bodies.legs[l], transforms[l], s.pose, s.state.base_velocity, s.state.qd[l]);

            feet[l] = impl::contact_pass(field, contact, s.pose, f.position, f.velocity, &model.foot_inverse_mass_matrix[l], 0.0f, model.foot_radius, h);

            if (feet[l].sample.active) {
                lambda.leg_forces[l][2] = quadruped::calf_force(bodies.legs[l], transforms[l], s.pose, -feet[l].sample.normal * model.foot_radius, feet[l].sample.force);
            }
        }

        for (int i = 0; i < sphere_count; ++i) {
            const BodySphere& sphere = spheres[i];

            if (!sphere.on_base() && !sphere.on_leg()) { continue; }

            const SpherePoint point = quadruped::sphere_point(sphere, transforms, s.pose, s.state.base_velocity, s.state.qd);
            const impl::ContactPass pass = impl::contact_pass(field, contact, s.pose, point.position, point.velocity, sphere.on_base() ? nullptr : &model.foot_inverse_mass_matrix[sphere.leg()], model.base_inverse_mass, sphere.radius, h);

            if (pass.sample.active) { quadruped::add_sphere_force(sphere, transforms, s.pose, pass.sample, lambda); }
        }

        for (int i = 0; i < wrench_count; ++i) {
            if (wrenches[i].on_base() || wrenches[i].on_leg()) { quadruped::add_body_wrench(wrenches[i], transforms, s.pose, lambda); }
        }

        float tau[LEGS][3];
        float hd[LEGS][3];
        bool saturated[LEGS][3];
        float friction_tanh[LEGS][3];
        float stop_excess[LEGS][3];

        #pragma unroll
        for (int l = 0; l < LEGS; ++l) {

            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const joint::Command& joint_command = command.joint[3 * l + j];
                const float q = s.state.q[l][j];
                const float qd = s.state.qd[l][j];
                const joint::Torque torque = joint::torque(model.joint_limits[l][j], joint_command, q, qd);
                const float kd = torque.saturated ? 0.0f : joint_command.kd;
                float net_torque = torque.tau;
                float friction_slope = 0.0f;
                float stop_gain = 0.0f;

                friction_tanh[l][j] = 0.0f;
                stop_excess[l][j] = 0.0f;

                if constexpr (Options.joint_friction) {
                    if (model.joint_friction.torque > 0.0f) {
                        const float inv_v = model.joint_friction.inverse_velocity;
                        const float scaled = qd * inv_v;
                        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                        const float t = __tanhf(scaled);
                        #else
                        const float t = tanhf(scaled);
                        #endif

                        friction_tanh[l][j] = t;
                        net_torque -= model.joint_friction.torque * t;
                        friction_slope = model.joint_friction.torque * (1.0f - t * t) * inv_v;
                    }
                }

                if constexpr (Options.joint_stops) {
                    if (model.joint_stops.stiffness > 0.0f) {
                        const float below = q - model.joint_limits[l][j].position_lower;
                        const float above = q - model.joint_limits[l][j].position_upper;
                        const float excess = below < 0.0f ? below : (above > 0.0f ? above : 0.0f);

                        if (excess != 0.0f) {
                            stop_excess[l][j] = excess;
                            net_torque -= model.joint_stops.stiffness * (excess + h * qd) + model.joint_stops.damping * qd;
                            stop_gain = model.joint_stops.damping + h * model.joint_stops.stiffness;
                        }
                    }
                }

                saturated[l][j] = torque.saturated;
                tau[l][j] = net_torque;
                hd[l][j] = h * (bodies.legs[l].damping[j] + kd + friction_slope + stop_gain);
            }
        }

        const peach::math::Vector3f gravity = s.pose.gravity(model.gravity);
        const ForwardDynamicsPass pass = adjoint::forward_dynamics_pass(bodies, transforms, s.state, gravity, tau, lambda, hd);
        const GeneralizedAcceleration& acceleration = pass.acceleration;
        RobotState next{};

        quadruped::semi_implicit_euler_step(s.pose, s.state, acceleration, h, next.pose, next.state);

        RobotState& state_gradient = gradient_out.state;
        GeneralizedAcceleration acceleration_gradient = GeneralizedAcceleration::zero();
        ForwardDynamicsGradient dynamics = ForwardDynamicsGradient::zero();

        adjoint::semi_implicit_euler_step(s.pose, s.state, acceleration, h, next_gradient.pose, next_gradient.state, state_gradient.pose, state_gradient.state, acceleration_gradient);
        adjoint::forward_dynamics(bodies, transforms, s.state, gravity, lambda, pass, acceleration_gradient, dynamics);

        state_gradient.state.base_velocity += dynamics.state.base_velocity;

        #pragma unroll
        for (int l = 0; l < LEGS; ++l) {

            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                state_gradient.state.q[l][j] += dynamics.state.q[l][j];
                state_gradient.state.qd[l][j] += dynamics.state.qd[l][j];
            }
        }

        peach::math::Vector3f g_gradient = peach::math::Vector3f::zero();

        base::adjoint::gravity(s.pose, model.gravity, dynamics.gravity, state_gradient.pose, g_gradient);

        #pragma unroll
        for (int l = 0; l < LEGS; ++l) {

            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const float tau_gradient = dynamics.tau[l][j];
                const float hd_gradient = -tau_gradient * acceleration.qdd[l][j];
                const float qd = s.state.qd[l][j];
                float& q_gradient = state_gradient.state.q[l][j];
                float& qd_gradient = state_gradient.state.qd[l][j];
                joint::Command& command_gradient = gradient_out.command.joint[3 * l + j];

                joint::adjoint::torque(model.joint_limits[l][j], command.joint[3 * l + j], s.state.q[l][j], qd, tau_gradient, command_gradient, q_gradient, qd_gradient);

                if (!saturated[l][j]) { command_gradient.kd += h * hd_gradient; }

                if constexpr (Options.joint_friction) {
                    if (model.joint_friction.torque > 0.0f) {
                        const float t = friction_tanh[l][j];
                        const float sech_sq = 1.0f - t * t;
                        const float inv_v = model.joint_friction.inverse_velocity;

                        qd_gradient -= tau_gradient * model.joint_friction.torque * sech_sq * inv_v;
                        qd_gradient -= h * hd_gradient * 2.0f * model.joint_friction.torque * t * sech_sq * (inv_v * inv_v);
                    }
                }

                if constexpr (Options.joint_stops) {
                    if (stop_excess[l][j] != 0.0f) {
                        q_gradient -= tau_gradient * model.joint_stops.stiffness;
                        qd_gradient -= tau_gradient * (h * model.joint_stops.stiffness + model.joint_stops.damping);
                    }
                }
            }
        }

        for (int i = 0; i < wrench_count; ++i) {
            const BodyWrench& wrench = wrenches[i];

            if (!wrench.on_base() && !wrench.on_leg()) { continue; }

            const int l = wrench.on_base() ? 0 : wrench.leg();
            const peach::math::Force6f& force_gradient = wrench.on_base() ? dynamics.lambda.base_force : dynamics.lambda.leg_forces[l][wrench.leg_segment()];
            peach::math::Vector3f wrench_force_gradient = peach::math::Vector3f::zero();
            peach::math::Vector3f wrench_torque_gradient = peach::math::Vector3f::zero();

            add_body_wrench(wrench, transforms[l], s.pose, force_gradient, state_gradient.pose, state_gradient.state.q[l], wrench_force_gradient, wrench_torque_gradient);
        }

        for (int i = 0; i < sphere_count; ++i) {
            const BodySphere& sphere = spheres[i];

            if (!sphere.on_base() && !sphere.on_leg()) { continue; }

            const SpherePoint point = quadruped::sphere_point(sphere, transforms, s.pose, s.state.base_velocity, s.state.qd);
            const impl::ContactPass pass = impl::contact_pass(field, contact, s.pose, point.position, point.velocity, sphere.on_base() ? nullptr : &model.foot_inverse_mass_matrix[sphere.leg()], model.base_inverse_mass, sphere.radius, h);

            if (!pass.sample.active) { continue; }

            const int l = sphere.on_base() ? 0 : sphere.leg();
            const peach::math::Force6f& force_gradient = sphere.on_base() ? dynamics.lambda.base_force : dynamics.lambda.leg_forces[l][sphere.leg_segment()];
            peach::math::Vector3f normal_gradient = peach::math::Vector3f::zero();
            peach::math::Vector3f contact_force_gradient = peach::math::Vector3f::zero();
            SpherePoint point_gradient{peach::math::Vector3f::zero(), peach::math::Vector3f::zero()};

            add_sphere_force(bodies.legs[l], sphere, transforms[l], s.pose, pass.sample, force_gradient, state_gradient.pose, state_gradient.state.q[l], normal_gradient, contact_force_gradient);
            impl::contact(field, contact, pass, sphere.radius, h, normal_gradient, contact_force_gradient, point_gradient.position, point_gradient.velocity);
            sphere_point(bodies.legs[l], sphere, transforms[l], s.pose, s.state.base_velocity, s.state.qd[l], point_gradient, state_gradient.pose, state_gradient.state.base_velocity, state_gradient.state.q[l], state_gradient.state.qd[l]);
        }

        #pragma unroll
        for (int l = 0; l < LEGS; ++l) {
            if (!feet[l].sample.active) { continue; }

            peach::math::Vector3f offset_gradient = peach::math::Vector3f::zero();
            peach::math::Vector3f contact_force_gradient = peach::math::Vector3f::zero();
            Foot foot_gradient{peach::math::Vector3f::zero(), peach::math::Vector3f::zero()};

            calf_force(bodies.legs[l], transforms[l], s.pose, -feet[l].sample.normal * model.foot_radius, feet[l].sample.force, dynamics.lambda.leg_forces[l][2], state_gradient.pose, state_gradient.state.q[l], offset_gradient, contact_force_gradient);
            if (foot_force_gradient != nullptr) { contact_force_gradient += foot_force_gradient[l]; }
            impl::contact(field, contact, feet[l], model.foot_radius, h, offset_gradient * -model.foot_radius, contact_force_gradient, foot_gradient.position, foot_gradient.velocity);
            foot_from_leg(bodies.legs[l], transforms[l], s.pose, s.state.base_velocity, s.state.qd[l], foot_gradient, state_gradient.pose, state_gradient.state.base_velocity, state_gradient.state.q[l], state_gradient.state.qd[l]);
        }

        return next;
    }


    /**
     * @brief Adds the gradients of one step of the robot on a distance field with no applied wrenches on the state and the joint command.
     *
     * @param model Robot model.
     * @param s Robot state.
     * @param command Joint command.
     * @param field Distance field.
     * @param contact Hunt-Crossley model of the feet and the spheres.
     * @param spheres Collision spheres, or null if there are none.
     * @param sphere_count Number of collision spheres.
     * @param h Step size in seconds.
     * @param next_gradient Gradient on the state after the step.
     * @param[out] gradient_out Gradients on the state and the command.
     * @param foot_force_gradient Gradients on the contact forces of the feet (world frame, one per leg) that the step returns, or null if there are none.
     *
     * @return The state after the step.
     */
    template <StepOptions Options>
    __host__ __device__ __forceinline__ RobotState step(
        const BasicModel<Options>& model,
        const RobotState& s,
        const Command& command,
        const terrain::DistanceField& field,
        const contact::HuntCrossley& contact,
        const BodySphere* spheres,
        int sphere_count,
        float h,
        const RobotState& next_gradient,
        StepGradient& gradient_out,
        const peach::math::Vector3f* foot_force_gradient = nullptr
    )
    {
        return step(model, s, command, field, contact, spheres, sphere_count, static_cast<const BodyWrench*>(nullptr), 0, h, next_gradient, gradient_out, foot_force_gradient);
    }

} // namespace peach::featherstone::quadruped::adjoint
