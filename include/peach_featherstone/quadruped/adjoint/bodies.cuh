// =================================================================================================
// bodies.cuh
//
// Date : 2026-12-24
// Created by : Marina NELSON
//
// This file contains the reverse-mode adjoint of the quadruped dynamics ; i.e., of the
// recursive Newton-Euler algorithm, the forward dynamics, and the semi-implicit Euler step.
//
// References :
// - Carpentier and Mansard, Analytical Derivatives of Rigid Body Dynamics Algorithms (RSS 2018),
//   Sec. III-C and IV-B.
// - Featherstone, Rigid Body Dynamics Algorithms (2008), Ch. 5-6.
//
// =================================================================================================

#pragma once

#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/algebra_spatial/transform.hpp"
#include "peach_featherstone/adjoint/base.cuh"
#include "peach_featherstone/base.cuh"
#include "peach_featherstone/quadruped/bodies.cuh"
#include "peach_featherstone/quadruped/leg.cuh"
#include "peach_featherstone/quadruped/mass.cuh"
#include "peach_featherstone/quadruped/state.cuh"
#include "peach_featherstone/rigid_body_inertia.cuh"


namespace peach::featherstone::quadruped::adjoint {

    /**
     * @brief Gradients of a scalar objective on the inputs of the inverse dynamics.
     * 
     * @details
     * The gradients match the layout and frames of `Bodies::inverse_dynamics`.
     */
    struct InverseDynamicsGradient {

        State state;
        GeneralizedAcceleration acceleration;
        peach::math::Vector3f gravity;
        ExternalForces lambda;

        __host__ __device__ __forceinline__ static InverseDynamicsGradient zero() { return {}; }
    };


    /**
     * @brief Gradients of a scalar objective on the inputs of the forward dynamics.
     * 
     * @details
     * The gradients match the layout and frames of `Bodies::forward_dynamics`.
     */
    struct ForwardDynamicsGradient {

        State state;
        peach::math::Vector3f gravity;
        float tau[LEGS][3];
        ExternalForces lambda;

        __host__ __device__ __forceinline__ static ForwardDynamicsGradient zero() { return {}; }
    };


    namespace impl {

        /**
         * @brief Adds the gradients of the motion transform u = X(q) m on m and on the joint angle.
         * 
         * @tparam A Axis of the joint.
         * 
         * @param x Joint transform from the parent to the body.
         * @param u Transformed motion from the forward pass.
         * @param u_gradient Gradient on u.
         * @param[out] m_gradient_out Gradient on the motion m in the parent frame.
         * @param[out] q_gradient_out Gradient on the joint angle.
         */
        template <typename A>
        __host__ __device__ __forceinline__ void motion_to_child(
            const peach::math::JointTransform<A>& x,
            peach::math::Motion6f u,
            peach::math::Motion6f u_gradient,
            peach::math::Motion6f& m_gradient_out,
            float& q_gradient_out
        )
        {
            const peach::math::Vector3f shifted_gradient = peach::math::to_parent(x.rotation, u_gradient.linear);

            m_gradient_out.angular += peach::math::to_parent(x.rotation, u_gradient.angular) + x.origin.cross(shifted_gradient);
            m_gradient_out.linear += shifted_gradient;
            q_gradient_out += u_gradient.angular.dot(A::cross_axis(u.angular)) + u_gradient.linear.dot(A::cross_axis(u.linear));
        }


        /**
         * @brief Adds the gradients of the motion of a body across one revolute joint on the parent motion and the joint.
         * 
         * @tparam A Axis of the joint.
         * 
         * @param x Joint transform from the parent to the body.
         * @param v_parent Velocity of the parent.
         * @param a_parent Acceleration of the parent.
         * @param v Velocity of the body from the forward pass.
         * @param qd Joint velocity in radians per second.
         * @param v_gradient Gradient on the velocity of the body.
         * @param a_gradient Gradient on the acceleration of the body.
         * @param[out] v_parent_gradient_out Gradient on the velocity of the parent.
         * @param[out] a_parent_gradient_out Gradient on the acceleration of the parent.
         * @param[out] q_gradient_out Gradient on the joint angle.
         * @param[out] qd_gradient_out Gradient on the joint velocity.
         * @param[out] qdd_gradient_out Gradient on the joint acceleration.
         */
        template <typename A>
        __host__ __device__ __forceinline__ void joint_motion(
            const peach::math::JointTransform<A>& x,
            peach::math::Motion6f v_parent,
            peach::math::Motion6f a_parent,
            peach::math::Motion6f v,
            float qd,
            peach::math::Motion6f v_gradient,
            peach::math::Motion6f a_gradient,
            peach::math::Motion6f& v_parent_gradient_out,
            peach::math::Motion6f& a_parent_gradient_out,
            float& q_gradient_out,
            float& qd_gradient_out,
            float& qdd_gradient_out
        )
        {
            const peach::math::Vector3f axis = A::template unit<float>();

            v_gradient.angular += axis.cross(a_gradient.angular) * qd;
            v_gradient.linear += axis.cross(a_gradient.linear) * qd;
            qd_gradient_out += a_gradient.angular.dot(A::cross_axis(v.angular)) + a_gradient.linear.dot(A::cross_axis(v.linear));
            qdd_gradient_out += A::component(a_gradient.angular);
            motion_to_child(x, x.motion_to_child(a_parent), a_gradient, a_parent_gradient_out, q_gradient_out);

            qd_gradient_out += A::component(v_gradient.angular);
            motion_to_child(x, x.motion_to_child(v_parent), v_gradient, v_parent_gradient_out, q_gradient_out);
        }


        /**
         * @brief Adds the gradients of the cross product r = a x b on its two inputs.
         * 
         * @param a First input of the product.
         * @param b Second input of the product.
         * @param r_gradient Gradient on the product.
         * @param[out] a_gradient_out Gradient on a.
         * @param[out] b_gradient_out Gradient on b.
         */
        __host__ __device__ __forceinline__ void cross(
            peach::math::Vector3f a,
            peach::math::Vector3f b,
            peach::math::Vector3f r_gradient,
            peach::math::Vector3f& a_gradient_out,
            peach::math::Vector3f& b_gradient_out
        )
        {
            a_gradient_out += b.cross(r_gradient);
            b_gradient_out += r_gradient.cross(a);
        }


        /**
         * @brief Returns the gradient on the motion m of the product f = I m.
         * 
         * @param inertia Spatial inertia.
         * @param f_gradient Gradient on the force f.
         * 
         * @return The gradient on the motion m.
         */
        __host__ __device__ __forceinline__ peach::math::Motion6f inertia(
            const RigidBodyInertia6f& inertia,
            peach::math::Force6f f_gradient
        )
        {
            const peach::math::Force6f m = inertia.multiply_motion(peach::math::Motion6f{f_gradient.angular, f_gradient.linear});

            return {m.angular, m.linear};
        }


        /**
         * @brief Adds the gradients of the net force f = I a + v x* (I v) on the velocity and the acceleration.
         * 
         * @param inertia Spatial inertia of the body.
         * @param v Velocity of the body.
         * @param f_gradient Gradient on the net force.
         * @param[out] v_gradient_out Gradient on the velocity.
         * @param[out] a_gradient_out Gradient on the acceleration.
         */
        __host__ __device__ __forceinline__ void body_force(
            const RigidBodyInertia6f& inertia,
            peach::math::Motion6f v,
            peach::math::Force6f f_gradient,
            peach::math::Motion6f& v_gradient_out,
            peach::math::Motion6f& a_gradient_out
        )
        {
            a_gradient_out += impl::inertia(inertia, f_gradient);

            const peach::math::Force6f momentum = inertia.multiply_motion(v);
            peach::math::Force6f momentum_gradient{};

            cross(v.angular, momentum.angular, f_gradient.angular, v_gradient_out.angular, momentum_gradient.angular);
            cross(v.linear, momentum.linear, f_gradient.angular, v_gradient_out.linear, momentum_gradient.linear);
            cross(v.angular, momentum.linear, f_gradient.linear, v_gradient_out.angular, momentum_gradient.linear);

            v_gradient_out += impl::inertia(inertia, momentum_gradient);
        }


        /**
         * @brief Adds the gradients of the force transform w = X(q)^T f on f and on the joint angle.
         * 
         * @tparam A Axis of the joint.
         * 
         * @param x Joint transform from the parent to the body.
         * @param f Force on the body in the body frame.
         * @param w_gradient Gradient on the force w in the parent frame.
         * @param[out] f_gradient_out Gradient on f.
         * @param[out] q_gradient_out Gradient on the joint angle.
         */
        template <typename A>
        __host__ __device__ __forceinline__ void force_to_parent(
            const peach::math::JointTransform<A>& x,
            peach::math::Force6f f,
            peach::math::Force6f w_gradient,
            peach::math::Force6f& f_gradient_out,
            float& q_gradient_out
        )
        {
            const peach::math::Vector3f linear = peach::math::to_parent(x.rotation, f.linear);
            const peach::math::Vector3f angular = peach::math::to_parent(x.rotation, f.angular);
            const peach::math::Vector3f linear_gradient = w_gradient.linear + w_gradient.angular.cross(x.origin);

            f_gradient_out.linear += peach::math::to_child(x.rotation, linear_gradient);
            f_gradient_out.angular += peach::math::to_child(x.rotation, w_gradient.angular);
            q_gradient_out -= linear_gradient.dot(A::cross_axis(linear)) + w_gradient.angular.dot(A::cross_axis(angular));
        }


        /**
         * @brief Returns the spatial force of a pure torque about the joint axis.
         * 
         * @tparam A Axis of the joint.
         * 
         * @param tau Torque about the axis.
         * 
         * @return The spatial force S tau.
         */
        template <typename A>
        __host__ __device__ __forceinline__ peach::math::Force6f axis_force(
            float tau
        )
        {
            return {A::template unit<float>() * tau, peach::math::Vector3f::zero()};
        }


        /**
         * @brief Adds the gradients of the recursive Newton-Euler algorithm of one leg on its inputs.
         * 
         * @param leg Leg.
         * @param x Joint transforms of the leg.
         * @param qd Joint velocities in radians per second.
         * @param qdd Joint accelerations in radians per second squared.
         * @param v0 Velocity of the base.
         * @param a0 Acceleration of the base including gravity.
         * @param lambda External forces on the hip, the thigh, and the calf.
         * @param base_force_gradient Gradient on the force of the leg on the base.
         * @param tau_gradient Gradient on the joint torques of the leg.
         * @param[out] v0_gradient_out Gradient on the velocity of the base.
         * @param[out] a0_gradient_out Gradient on the acceleration of the base including gravity.
         * @param[out] q_gradient_out Gradient on the joint angles of the leg.
         * @param[out] qd_gradient_out Gradient on the joint velocities of the leg.
         * @param[out] qdd_gradient_out Gradient on the joint accelerations of the leg.
         * @param[out] lambda_gradient_out Gradient on the external forces on the hip, the thigh, and the calf.
         */
        __host__ __device__ __forceinline__ void leg_inverse_dynamics(
            const Leg& leg,
            const LegTransforms& x,
            const float* qd,
            const float* qdd,
            peach::math::Motion6f v0,
            peach::math::Motion6f a0,
            const peach::math::Force6f* lambda,
            peach::math::Force6f base_force_gradient,
            const float* tau_gradient,
            peach::math::Motion6f& v0_gradient_out,
            peach::math::Motion6f& a0_gradient_out,
            float* q_gradient_out,
            float* qd_gradient_out,
            float* qdd_gradient_out,
            peach::math::Force6f* lambda_gradient_out
        )
        {
            const auto [v1, a1] = quadruped::impl::joint_motion(x.hip, v0, a0, qd[0], qdd[0]);
            const auto [v2, a2] = quadruped::impl::joint_motion(x.thigh, v1, a1, qd[1], qdd[1]);
            const auto [v3, a3] = quadruped::impl::joint_motion(x.calf, v2, a2, qd[2], qdd[2]);
            const peach::math::Force6f f3 = quadruped::impl::body_force(leg.inertia[2], v3, a3) - lambda[2];
            const peach::math::Force6f f2 = quadruped::impl::body_force(leg.inertia[1], v2, a2) - lambda[1] + x.calf.force_to_parent(f3);
            const peach::math::Force6f f1 = quadruped::impl::body_force(leg.inertia[0], v1, a1) - lambda[0] + x.thigh.force_to_parent(f2);

            peach::math::Force6f f1_gradient = axis_force<HipAxis>(tau_gradient[0]);
            force_to_parent(x.hip, f1, base_force_gradient, f1_gradient, q_gradient_out[0]);
            qdd_gradient_out[0] += leg.armature[0] * tau_gradient[0];
            lambda_gradient_out[0] -= f1_gradient;

            peach::math::Force6f f2_gradient = axis_force<ThighAxis>(tau_gradient[1]);
            force_to_parent(x.thigh, f2, f1_gradient, f2_gradient, q_gradient_out[1]);
            qdd_gradient_out[1] += leg.armature[1] * tau_gradient[1];
            lambda_gradient_out[1] -= f2_gradient;

            peach::math::Force6f f3_gradient = axis_force<CalfAxis>(tau_gradient[2]);
            force_to_parent(x.calf, f3, f2_gradient, f3_gradient, q_gradient_out[2]);
            qdd_gradient_out[2] += leg.armature[2] * tau_gradient[2];
            lambda_gradient_out[2] -= f3_gradient;

            peach::math::Motion6f v1_gradient{};
            peach::math::Motion6f a1_gradient{};
            peach::math::Motion6f v2_gradient{};
            peach::math::Motion6f a2_gradient{};
            peach::math::Motion6f v3_gradient{};
            peach::math::Motion6f a3_gradient{};

            body_force(leg.inertia[2], v3, f3_gradient, v3_gradient, a3_gradient);
            body_force(leg.inertia[1], v2, f2_gradient, v2_gradient, a2_gradient);
            body_force(leg.inertia[0], v1, f1_gradient, v1_gradient, a1_gradient);

            joint_motion(x.calf, v2, a2, v3, qd[2], v3_gradient, a3_gradient, v2_gradient, a2_gradient, q_gradient_out[2], qd_gradient_out[2], qdd_gradient_out[2]);
            joint_motion(x.thigh, v1, a1, v2, qd[1], v2_gradient, a2_gradient, v1_gradient, a1_gradient, q_gradient_out[1], qd_gradient_out[1], qdd_gradient_out[1]);
            joint_motion(x.hip, v0, a0, v1, qd[0], v1_gradient, a1_gradient, v0_gradient_out, a0_gradient_out, q_gradient_out[0], qd_gradient_out[0], qdd_gradient_out[0]);
        }


        /**
         * @brief Adds the gradients of the recursive Newton-Euler algorithm directly into the output arguments.
         * 
         * @details
         * When `acceleration_gradient_out` is null, the gradients on the base and joint accelerations are discarded.
         * 
         * @param bodies Rigid bodies.
         * @param transforms Joint transforms of each leg.
         * @param state State.
         * @param gravity Gravitational acceleration in the base frame.
         * @param acceleration Generalized acceleration.
         * @param lambda External forces.
         * @param force_gradient Gradient on the generalized force.
         * @param[out] state_gradient_out Gradient on the state.
         * @param[out] acceleration_gradient_out Gradient on the generalized acceleration, or null.
         * @param[out] gravity_gradient_out Gradient on the gravitational acceleration.
         * @param[out] lambda_gradient_out Gradient on the external forces.
         */
        __host__ __device__ __forceinline__ void inverse_dynamics(
            const Bodies& bodies,
            const LegTransforms* transforms,
            const State& state,
            peach::math::Vector3f gravity,
            const GeneralizedAcceleration& acceleration,
            const ExternalForces& lambda,
            const GeneralizedForce& force_gradient,
            State& state_gradient_out,
            GeneralizedAcceleration* acceleration_gradient_out,
            peach::math::Vector3f& gravity_gradient_out,
            ExternalForces& lambda_gradient_out
        )
        {
            const peach::math::Motion6f v0 = state.base_velocity;
            const peach::math::Motion6f a0{acceleration.base_acceleration.angular, acceleration.base_acceleration.linear - gravity};
            peach::math::Motion6f v0_gradient{};
            peach::math::Motion6f a0_gradient{};

            body_force(bodies.base, v0, force_gradient.base_force, v0_gradient, a0_gradient);
            lambda_gradient_out.base_force -= force_gradient.base_force;

            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {
                float qdd_gradient_discard[3] = {};
                float* qdd_gradient = acceleration_gradient_out != nullptr ? acceleration_gradient_out->qdd[l] : qdd_gradient_discard;

                leg_inverse_dynamics(
                    bodies.legs[l],
                    transforms[l],
                    state.qd[l],
                    acceleration.qdd[l],
                    v0,
                    a0,
                    lambda.leg_forces[l],
                    force_gradient.base_force,
                    force_gradient.tau[l],
                    v0_gradient,
                    a0_gradient,
                    state_gradient_out.q[l],
                    state_gradient_out.qd[l],
                    qdd_gradient,
                    lambda_gradient_out.leg_forces[l]
                );
            }

            state_gradient_out.base_velocity += v0_gradient;

            if (acceleration_gradient_out != nullptr) {
                acceleration_gradient_out->base_acceleration += a0_gradient;
            }

            gravity_gradient_out -= a0_gradient.linear;
        }

    } // namespace impl


    /**
     * @brief Adds the gradients of the recursive Newton-Euler algorithm on its inputs.
     * 
     * @param bodies Rigid bodies.
     * @param transforms Joint transforms of each leg.
     * @param state State.
     * @param gravity Gravitational acceleration in the base frame.
     * @param acceleration Generalized acceleration.
     * @param lambda External forces.
     * @param force_gradient Gradient on the generalized force.
     * @param[out] gradient_out Gradients on the inputs.
     */
    __host__ __device__ __forceinline__ void inverse_dynamics(
        const Bodies& bodies,
        const LegTransforms* transforms,
        const State& state,
        peach::math::Vector3f gravity,
        const GeneralizedAcceleration& acceleration,
        const ExternalForces& lambda,
        const GeneralizedForce& force_gradient,
        InverseDynamicsGradient& gradient_out
    )
    {
        impl::inverse_dynamics(
            bodies,
            transforms,
            state,
            gravity,
            acceleration,
            lambda,
            force_gradient,
            gradient_out.state,
            &gradient_out.acceleration,
            gradient_out.gravity,
            gradient_out.lambda
        );
    }


    /**
     * @brief Forward pass of the forward dynamics that its adjoint reuses : the factored mass matrix with hd on the diagonal, and the acceleration.
     */
    struct ForwardDynamicsPass {

        MassFactor factor;
        GeneralizedAcceleration acceleration;
    };


    /**
     * @brief Returns the forward pass of the forward dynamics with the implicit term hd, as `Bodies::forward_dynamics` computes it.
     * 
     * @param bodies Rigid bodies.
     * @param transforms Joint transforms of each leg.
     * @param state State.
     * @param gravity Gravitational acceleration in the base frame.
     * @param tau Joint torques in newton meters.
     * @param lambda External forces.
     * @param hd Step times the velocity gain of each joint.
     * 
     * @return The factored mass matrix and the generalized acceleration.
     */
    __host__ __device__ __forceinline__ ForwardDynamicsPass forward_dynamics_pass(
        const Bodies& bodies,
        const LegTransforms* transforms,
        const State& state,
        peach::math::Vector3f gravity,
        const float (&tau)[LEGS][3],
        const ExternalForces& lambda,
        const float (&hd)[LEGS][3]
    )
    {
        const GeneralizedForce bias = bodies.inverse_dynamics(transforms, state, gravity, GeneralizedAcceleration::zero(), lambda);
        float joints[LEGS][3];

        #pragma unroll
        for (int l = 0; l < LEGS; ++l) {

            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                joints[l][j] = tau[l][j] - bias.tau[l][j] - bodies.legs[l].damping[j] * state.qd[l][j];
            }
        }

        MassMatrix mass = bodies.mass_matrix(transforms);

        #pragma unroll
        for (int l = 0; l < LEGS; ++l) {
            mass.legs[l].xx += hd[l][0];
            mass.legs[l].yy += hd[l][1];
            mass.legs[l].zz += hd[l][2];
        }

        const MassFactor factor = mass.factor();

        return {factor, factor.solve(-bias.base_force, joints)};
    }


    /**
     * @brief Adds the gradients of the forward dynamics with the implicit term hd on its inputs, from its forward pass.
     * 
     * @details
     * The factored mass matrix of the pass is solved for `w`.
     * The gradient on `tau` is `w`, and the remaining gradients come from one reverse sweep of the inverse dynamics with `-w` plus `-D w` on `qd`.
     * The term `hd` is treated as constant.
     * 
     * @param bodies Rigid bodies.
     * @param transforms Joint transforms of each leg.
     * @param state State.
     * @param gravity Gravitational acceleration in the base frame.
     * @param lambda External forces.
     * @param pass Forward pass of the forward dynamics.
     * @param acceleration_gradient Gradient on the generalized acceleration.
     * @param[out] gradient_out Gradients on the inputs.
     */
    __host__ __device__ __forceinline__ void forward_dynamics(
        const Bodies& bodies,
        const LegTransforms* transforms,
        const State& state,
        peach::math::Vector3f gravity,
        const ExternalForces& lambda,
        const ForwardDynamicsPass& pass,
        const GeneralizedAcceleration& acceleration_gradient,
        ForwardDynamicsGradient& gradient_out
    )
    {
        const GeneralizedAcceleration w = pass.factor.solve(
            peach::math::Force6f{acceleration_gradient.base_acceleration.angular, acceleration_gradient.base_acceleration.linear},
            acceleration_gradient.qdd
        );
        GeneralizedForce seed{};

        seed.base_force = peach::math::Force6f{-w.base_acceleration.angular, -w.base_acceleration.linear};

        #pragma unroll
        for (int l = 0; l < LEGS; ++l) {

            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                gradient_out.tau[l][j] += w.qdd[l][j];
                gradient_out.state.qd[l][j] -= bodies.legs[l].damping[j] * w.qdd[l][j];
                seed.tau[l][j] = -w.qdd[l][j];
            }
        }

        impl::inverse_dynamics(
            bodies,
            transforms,
            state,
            gravity,
            pass.acceleration,
            lambda,
            seed,
            gradient_out.state,
            nullptr,
            gradient_out.gravity,
            gradient_out.lambda
        );
    }


    /**
     * @brief Adds the gradients of the forward dynamics with the implicit term hd on its inputs.
     * 
     * @details
     * The mass matrix with `hd` on the diagonal is factored once and solved for both the acceleration and `w`.
     * 
     * @param bodies Rigid bodies.
     * @param transforms Joint transforms of each leg.
     * @param state State.
     * @param gravity Gravitational acceleration in the base frame.
     * @param tau Joint torques in newton meters.
     * @param lambda External forces.
     * @param hd Step times the velocity gain of each joint.
     * @param acceleration_gradient Gradient on the generalized acceleration.
     * @param[out] gradient_out Gradients on the inputs.
     * 
     * @return The generalized acceleration of the forward pass.
     */
    __host__ __device__ __forceinline__ GeneralizedAcceleration forward_dynamics(
        const Bodies& bodies,
        const LegTransforms* transforms,
        const State& state,
        peach::math::Vector3f gravity,
        const float (&tau)[LEGS][3],
        const ExternalForces& lambda,
        const float (&hd)[LEGS][3],
        const GeneralizedAcceleration& acceleration_gradient,
        ForwardDynamicsGradient& gradient_out
    )
    {
        const ForwardDynamicsPass pass = forward_dynamics_pass(bodies, transforms, state, gravity, tau, lambda, hd);

        forward_dynamics(bodies, transforms, state, gravity, lambda, pass, acceleration_gradient, gradient_out);

        return pass.acceleration;
    }


    /**
     * @brief Adds the gradients of the semi-implicit Euler step of the robot on its inputs.
     * 
     * @param pose Floating base pose.
     * @param state State.
     * @param acceleration Generalized acceleration.
     * @param h Step size in seconds.
     * @param pose_next_gradient Gradient on the pose after the step.
     * @param state_next_gradient Gradient on the state after the step.
     * @param[out] pose_gradient_out Gradient on the pose.
     * @param[out] state_gradient_out Gradient on the state.
     * @param[out] acceleration_gradient_out Gradient on the generalized acceleration.
     */
    __host__ __device__ __forceinline__ void semi_implicit_euler_step(
        const base::Pose& pose,
        const State& state,
        const GeneralizedAcceleration& acceleration,
        float h,
        const base::Pose& pose_next_gradient,
        const State& state_next_gradient,
        base::Pose& pose_gradient_out,
        State& state_gradient_out,
        GeneralizedAcceleration& acceleration_gradient_out
    )
    {
        base::adjoint::semi_implicit_euler_step(
            pose,
            state.base_velocity,
            acceleration.base_acceleration,
            h,
            pose_next_gradient,
            state_next_gradient.base_velocity,
            pose_gradient_out,
            state_gradient_out.base_velocity,
            acceleration_gradient_out.base_acceleration
        );

        #pragma unroll
        for (int l = 0; l < LEGS; ++l) {

            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const float qd_gradient = state_next_gradient.qd[l][j] + h * state_next_gradient.q[l][j];

                state_gradient_out.q[l][j] += state_next_gradient.q[l][j];
                state_gradient_out.qd[l][j] += qd_gradient;
                acceleration_gradient_out.qdd[l][j] += h * qd_gradient;
            }
        }
    }

} // namespace peach::featherstone::quadruped::adjoint
