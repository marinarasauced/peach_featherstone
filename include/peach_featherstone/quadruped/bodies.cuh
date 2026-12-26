// =================================================================================================
// bodies.cuh
//
// Date : 2026-11-19
// Created by : Marina NELSON
//
// This file contains the rigid bodies of the quadruped, the recursive Newton-Euler and composite
// rigid body algorithms of one leg, and the semi-implicit Euler step.
//
// References :
// - Featherstone, Rigid Body Dynamics Algorithms (2008), Ch. 5-6.
//
// =================================================================================================

#pragma once

#include "peach_math/algebra_linear/matrix3.hpp"
#include "peach_math/algebra_linear/symmetric3.hpp"
#include "peach_math/algebra_linear/symmetric6.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/algebra_spatial/transform.hpp"
#include "peach_featherstone/base.cuh"
#include "peach_featherstone/quadruped/leg.cuh"
#include "peach_featherstone/quadruped/mass.cuh"
#include "peach_featherstone/quadruped/state.cuh"
#include "peach_featherstone/rigid_body_inertia.cuh"


namespace peach::featherstone::quadruped {

    namespace impl {

        /**
         * @brief Velocity and acceleration of one body.
         */
        struct BodyMotion {

            peach::math::Motion6f velocity;
            peach::math::Motion6f acceleration;
        };


        /**
         * @brief Returns the velocity and acceleration of a body from its parent across one revolute joint.
         * 
         * @tparam A Axis of the joint.
         * 
         * @param x Joint transform from the parent to the body.
         * @param v_parent Velocity of the parent.
         * @param a_parent Acceleration of the parent.
         * @param qd Joint velocity in radians per second.
         * @param qdd Joint acceleration in radians per second squared.
         * 
         * @return The velocity and acceleration of the body.
         */
        template <typename A>
        __host__ __device__ __forceinline__ BodyMotion joint_motion(
            const peach::math::JointTransform<A>& x,
            peach::math::Motion6f v_parent,
            peach::math::Motion6f a_parent,
            float qd,
            float qdd
        )
        {
            peach::math::Motion6f v = x.motion_to_child(v_parent);
            peach::math::Motion6f a = x.motion_to_child(a_parent);

            v.angular = A::add_component(v.angular, qd);
            a.angular = A::add_component(a.angular, qdd);
            a.angular += A::cross_axis(v.angular) * qd;
            a.linear += A::cross_axis(v.linear) * qd;

            return {v, a};
        }


        /**
         * @brief Returns the net force on a body from its velocity and acceleration.
         * 
         * @param inertia Spatial inertia of the body.
         * @param v Velocity of the body.
         * @param a Acceleration of the body.
         * 
         * @return The net spatial force on the body.
         */
        __host__ __device__ __forceinline__ peach::math::Force6f body_force(
            const RigidBodyInertia6f& inertia,
            peach::math::Motion6f v,
            peach::math::Motion6f a
        )
        {
            return inertia.multiply_motion(a) + peach::math::cross_force(v, inertia.multiply_motion(v));
        }


        /**
         * @brief Recursive Newton-Euler algorithm of one leg.
         * 
         * @param leg Leg.
         * @param x Joint transforms of the leg.
         * @param qd Joint velocities in radians per second.
         * @param qdd Joint accelerations in radians per second squared.
         * @param v0 Velocity of the base.
         * @param a0 Acceleration of the base including gravity.
         * @param lambda External forces on the hip, the thigh, and the calf.
         * @param[out] tau Joint torques in newton meters.
         * 
         * @return The force of the leg on the base.
         */
        __host__ __device__ __forceinline__ peach::math::Force6f leg_inverse_dynamics(
            const Leg& leg,
            const LegTransforms& x,
            const float* qd,
            const float* qdd,
            peach::math::Motion6f v0,
            peach::math::Motion6f a0,
            const peach::math::Force6f* lambda,
            float* tau
        )
        {
            const auto [v1, a1] = joint_motion(x.hip, v0, a0, qd[0], qdd[0]);
            const auto [v2, a2] = joint_motion(x.thigh, v1, a1, qd[1], qdd[1]);
            const auto [v3, a3] = joint_motion(x.calf, v2, a2, qd[2], qdd[2]);

            peach::math::Force6f f1 = body_force(leg.inertia[0], v1, a1) - lambda[0];
            peach::math::Force6f f2 = body_force(leg.inertia[1], v2, a2) - lambda[1];
            const peach::math::Force6f f3 = body_force(leg.inertia[2], v3, a3) - lambda[2];

            tau[2] = CalfAxis::component(f3.angular) + leg.armature[2] * qdd[2];
            f2 += x.calf.force_to_parent(f3);

            tau[1] = ThighAxis::component(f2.angular) + leg.armature[1] * qdd[1];
            f1 += x.thigh.force_to_parent(f2);

            tau[0] = HipAxis::component(f1.angular) + leg.armature[0] * qdd[0];

            return x.hip.force_to_parent(f1);
        }


        /**
         * @brief Composite rigid body algorithm of one leg.
         * 
         * @param leg Leg.
         * @param x Joint transforms of the leg.
         * @param[out] columns Three columns that couple the joints to the base in the base frame.
         * @param[out] h Joint block of the leg.
         * 
         * @return The composite inertia of the leg in the base frame.
         */
        __host__ __device__ __forceinline__ RigidBodyInertia6f leg_composite(
            const Leg& leg,
            const LegTransforms& x,
            peach::math::Force6f* columns,
            peach::math::Symmetric3f& h
        )
        {
            const RigidBodyInertia6f ic_calf = leg.inertia[2];
            const RigidBodyInertia6f ic_thigh = leg.inertia[1] + ic_calf.to_parent(x.calf);
            const RigidBodyInertia6f ic_hip = leg.inertia[0] + ic_thigh.to_parent(x.thigh);

            peach::math::Force6f f = ic_calf.multiply_axis<CalfAxis>();
            const float h22 = CalfAxis::component(f.angular) + leg.armature[2];

            f = x.calf.force_to_parent(f);
            const float h12 = ThighAxis::component(f.angular);

            f = x.thigh.force_to_parent(f);
            const float h02 = HipAxis::component(f.angular);
            columns[2] = x.hip.force_to_parent(f);

            f = ic_thigh.multiply_axis<ThighAxis>();
            const float h11 = ThighAxis::component(f.angular) + leg.armature[1];

            f = x.thigh.force_to_parent(f);
            const float h01 = HipAxis::component(f.angular);
            columns[1] = x.hip.force_to_parent(f);

            f = ic_hip.multiply_axis<HipAxis>();
            const float h00 = HipAxis::component(f.angular) + leg.armature[0];
            columns[0] = x.hip.force_to_parent(f);

            h = peach::math::Symmetric3f{h00, h11, h22, h01, h02, h12};

            return ic_hip.to_parent(x.hip);
        }

    } // namespace impl


    /**
     * @brief Rigid bodies of the robot consisting of a floating base with four legs in model order.
     */
    struct Bodies {

        RigidBodyInertia6f base;
        Leg legs[LEGS];


        /**
         * @brief Writes the joint transforms of each leg.
         * 
         * @param q Joint positions in radians.
         * @param[out] out Transforms of the `LEGS` legs.
         */
        __host__ __device__ __forceinline__ void transforms(
            const float (&q)[LEGS][3],
            LegTransforms* out
        ) const
        {
            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {
                out[l] = LegTransforms::from_positions(legs[l], q[l]);
            }
        }


        /**
         * @brief Returns the generalized force that gives an acceleration via the recursive Newton-Euler algorithm.
         * 
         * @param transforms Joint transforms of each leg.
         * @param state State.
         * @param gravity Gravitational acceleration in the base frame.
         * @param acceleration Generalized acceleration.
         * @param lambda External forces.
         * 
         * @return The generalized force.
         */
        __host__ __device__ __forceinline__ GeneralizedForce inverse_dynamics(
            const LegTransforms* transforms,
            const State& state,
            peach::math::Vector3f gravity,
            const GeneralizedAcceleration& acceleration,
            const ExternalForces& lambda
        ) const
        {
            const peach::math::Motion6f v0 = state.base_velocity;
            const peach::math::Motion6f a0{acceleration.base_acceleration.angular, acceleration.base_acceleration.linear - gravity};
            peach::math::Force6f f0 = impl::body_force(base, v0, a0) - lambda.base_force;
            GeneralizedForce out{};

            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {
                f0 += impl::leg_inverse_dynamics(legs[l], transforms[l], state.qd[l], acceleration.qdd[l], v0, a0, lambda.leg_forces[l], out.tau[l]);
            }

            out.base_force = f0;

            return out;
        }


        /**
         * @brief Returns the mass matrix via the composite rigid body algorithm.
         * 
         * @param transforms Joint transforms of each leg.
         * 
         * @return The non-zero blocks of the mass matrix.
         */
        __host__ __device__ __forceinline__ MassMatrix mass_matrix(
            const LegTransforms* transforms
        ) const
        {
            MassMatrix mass{};

            mass.base = base;

            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {
                peach::math::Symmetric3f h;
                const RigidBodyInertia6f ic = impl::leg_composite(legs[l], transforms[l], mass.coupling[l], h);

                mass.base += ic;
                mass.legs[l] = h;
            }

            return mass;
        }


        /**
         * @brief Returns the generalized acceleration of a Euler step that is implicit in the joint velocities.
         * 
         * @details
         * The joint torques get the joint damping.
         * The term `hd` of each joint is added to the diagonal of the mass matrix.
         * It is the step times the velocity gain of the joint ; i.e., its damping plus the derivative gain.
         * A term of zero gives the plain forward dynamics.
         * 
         * @param transforms Joint transforms of each leg.
         * @param state State.
         * @param gravity Gravitational acceleration in the base frame.
         * @param tau Joint torques in newton meters.
         * @param lambda External forces.
         * @param hd Step times the velocity gain of each joint.
         * 
         * @return The generalized acceleration.
         */
        __host__ __device__ __forceinline__ GeneralizedAcceleration forward_dynamics(
            const LegTransforms* transforms,
            const State& state,
            peach::math::Vector3f gravity,
            const float (&tau)[LEGS][3],
            const ExternalForces& lambda,
            const float (&hd)[LEGS][3]
        ) const
        {
            const GeneralizedForce bias = inverse_dynamics(transforms, state, gravity, GeneralizedAcceleration::zero(), lambda);
            float joints[LEGS][3];

            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {

                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    joints[l][j] = tau[l][j] - bias.tau[l][j] - legs[l].damping[j] * state.qd[l][j];
                }
            }

            MassMatrix mass = mass_matrix(transforms);

            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {
                mass.legs[l].xx += hd[l][0];
                mass.legs[l].yy += hd[l][1];
                mass.legs[l].zz += hd[l][2];
            }

            return mass.factor().solve(-bias.base_force, joints);
        }


        /**
         * @brief Returns the generalized acceleration via the forward dynamics.
         * 
         * @param state State.
         * @param gravity Gravitational acceleration in the base frame.
         * @param tau Joint torques in newton meters.
         * @param lambda External forces.
         * 
         * @return The generalized acceleration.
         */
        __host__ __device__ __forceinline__ GeneralizedAcceleration forward_dynamics(
            const State& state,
            peach::math::Vector3f gravity,
            const float (&tau)[LEGS][3],
            const ExternalForces& lambda
        ) const
        {
            LegTransforms x[LEGS];
            const float hd[LEGS][3] = {};

            transforms(state.q, x);

            return forward_dynamics(x, state, gravity, tau, lambda, hd);
        }
    };


    /**
     * @brief Semi-implicit Euler step of the robot.
     * 
     * @param pose Floating base pose.
     * @param state State.
     * @param acceleration Generalized acceleration.
     * @param h Step size in seconds.
     * @param[out] pose_out Floating base pose after the step.
     * @param[out] state_out State after the step.
     */
    __host__ __device__ __forceinline__ void semi_implicit_euler_step(
        const base::Pose& pose,
        const State& state,
        const GeneralizedAcceleration& acceleration,
        float h,
        base::Pose& pose_out,
        State& state_out
    )
    {
        base::semi_implicit_euler_step(pose, state.base_velocity, acceleration.base_acceleration, h, pose_out, state_out.base_velocity);

        #pragma unroll
        for (int l = 0; l < LEGS; ++l) {

            #pragma unroll
            for (int j = 0; j < 3; ++j) {

                const float qd = state.qd[l][j] + h * acceleration.qdd[l][j];
                state_out.qd[l][j] = qd;
                state_out.q[l][j] = state.q[l][j] + h * qd;
            }
        }
    }

} // namespace peach::featherstone::quadruped
