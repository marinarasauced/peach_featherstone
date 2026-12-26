// =================================================================================================
// foot.cuh
//
// Date : 2026-12-24
// Created by : Marina NELSON
//
// This file contains the reverse-mode adjoint of the foot point of a leg, of its Jacobian 
// and of the mapping of a world force on the foot to a spatial force on the calf.
//
// =================================================================================================

#pragma once

#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/algebra_spatial/transform.hpp"
#include "peach_math/rotation.hpp"
#include "peach_featherstone/adjoint/base.cuh"
#include "peach_featherstone/base.cuh"
#include "peach_featherstone/quadruped/foot.cuh"
#include "peach_featherstone/quadruped/leg.cuh"


namespace peach::featherstone::quadruped::adjoint {

    namespace impl {

        /**
         * @brief Adds the gradients of r = to_parent(rotation, v) on v and on the joint angle.
         * 
         * @tparam A Axis of the joint.
         * 
         * @param rotation Rotation of the joint.
         * @param v Vector in the child frame.
         * @param r_gradient Gradient on the vector in the parent frame.
         * @param[out] v_gradient_out Gradient on v.
         * @param[out] q_gradient_out Gradient on the joint angle.
         */
        template <typename A>
        __host__ __device__ __forceinline__ void to_parent(
            const peach::math::AxisRotation<A>& rotation,
            peach::math::Vector3f v,
            peach::math::Vector3f r_gradient,
            peach::math::Vector3f& v_gradient_out,
            float& q_gradient_out
        )
        {
            const peach::math::Vector3f r = peach::math::to_parent(rotation, v);

            v_gradient_out += peach::math::to_child(rotation, r_gradient);
            q_gradient_out -= r_gradient.dot(A::cross_axis(r));
        }


        /**
         * @brief Adds the gradients of r = to_child(rotation, v) on v and on the joint angle.
         * 
         * @tparam A Axis of the joint.
         * 
         * @param rotation Rotation of the joint.
         * @param v Vector in the parent frame.
         * @param r_gradient Gradient on the vector in the child frame.
         * @param[out] v_gradient_out Gradient on v.
         * @param[out] q_gradient_out Gradient on the joint angle.
         */
        template <typename A>
        __host__ __device__ __forceinline__ void to_child(
            const peach::math::AxisRotation<A>& rotation,
            peach::math::Vector3f v,
            peach::math::Vector3f r_gradient,
            peach::math::Vector3f& v_gradient_out,
            float& q_gradient_out
        )
        {
            const peach::math::Vector3f r = peach::math::to_child(rotation, v);

            v_gradient_out += peach::math::to_parent(rotation, r_gradient);
            q_gradient_out += r_gradient.dot(A::cross_axis(r));
        }


        /**
         * @brief Returns the gradient on a of c = -A::cross_axis(a) ; i.e., of c = e x a.
         * 
         * @tparam A Axis of the joint.
         * 
         * @param c_gradient Gradient on c.
         * 
         * @return The gradient on a.
         */
        template <typename A>
        __host__ __device__ __forceinline__ peach::math::Vector3f negative_cross_axis(
            peach::math::Vector3f c_gradient
        )
        {
            return A::cross_axis(c_gradient);
        }

    } // namespace impl


    /**
     * @brief Adds the gradients of the foot point and of the foot Jacobian on the joint angles.
     * 
     * @param leg Leg.
     * @param x Joint transforms of the leg.
     * @param position_gradient Gradient on the foot point in the base frame.
     * @param columns_gradient Gradients on the three columns of the foot Jacobian.
     * @param[out] q_gradient_out Gradient on the joint angles of the leg.
     */
    __host__ __device__ __forceinline__ void foot_jacobian(
        const Leg& leg,
        const LegTransforms& x,
        peach::math::Vector3f position_gradient,
        const peach::math::Vector3f* columns_gradient,
        float* q_gradient_out
    )
    {
        const peach::math::Vector3f from_calf_in_thigh = peach::math::to_parent(x.calf.rotation, leg.foot_in_calf);
        const peach::math::Vector3f from_thigh_in_hip = peach::math::to_parent(x.thigh.rotation, x.calf.origin + from_calf_in_thigh);
        const peach::math::Vector3f thigh_column = -ThighAxis::cross_axis(from_thigh_in_hip);
        const peach::math::Vector3f calf_column_in_thigh = -CalfAxis::cross_axis(from_calf_in_thigh);
        const peach::math::Vector3f calf_column_in_hip = peach::math::to_parent(x.thigh.rotation, calf_column_in_thigh);

        peach::math::Vector3f hip_gradient = position_gradient + impl::negative_cross_axis<HipAxis>(columns_gradient[0]);
        peach::math::Vector3f thigh_gradient = peach::math::Vector3f::zero();
        peach::math::Vector3f calf_gradient = peach::math::Vector3f::zero();
        peach::math::Vector3f thigh_column_gradient = peach::math::Vector3f::zero();
        peach::math::Vector3f calf_column_in_hip_gradient = peach::math::Vector3f::zero();
        peach::math::Vector3f calf_column_in_thigh_gradient = peach::math::Vector3f::zero();

        impl::to_parent(x.hip.rotation, thigh_column, columns_gradient[1], thigh_column_gradient, q_gradient_out[0]);
        impl::to_parent(x.hip.rotation, calf_column_in_hip, columns_gradient[2], calf_column_in_hip_gradient, q_gradient_out[0]);
        impl::to_parent(x.thigh.rotation, calf_column_in_thigh, calf_column_in_hip_gradient, calf_column_in_thigh_gradient, q_gradient_out[1]);

        impl::to_parent(x.hip.rotation, x.thigh.origin + from_thigh_in_hip, hip_gradient, thigh_gradient, q_gradient_out[0]);
        thigh_gradient += impl::negative_cross_axis<ThighAxis>(thigh_column_gradient);

        impl::to_parent(x.thigh.rotation, x.calf.origin + from_calf_in_thigh, thigh_gradient, calf_gradient, q_gradient_out[1]);
        calf_gradient += impl::negative_cross_axis<CalfAxis>(calf_column_in_thigh_gradient);

        peach::math::Vector3f foot_in_calf_gradient = peach::math::Vector3f::zero();

        impl::to_parent(x.calf.rotation, leg.foot_in_calf, calf_gradient, foot_in_calf_gradient, q_gradient_out[2]);
    }


    /**
     * @brief Adds the gradients of the foot point and the foot velocity in the world frame on their inputs.
     * 
     * @param leg Leg.
     * @param x Joint transforms of the leg.
     * @param pose Floating base pose.
     * @param velocity Floating base velocity in the base frame.
     * @param qd Joint velocities of the leg in radians per second.
     * @param foot_gradient Gradients on the foot point and on the foot velocity in the world frame.
     * @param[out] pose_gradient_out Gradient on the pose.
     * @param[out] velocity_gradient_out Gradient on the base velocity.
     * @param[out] q_gradient_out Gradient on the joint angles of the leg.
     * @param[out] qd_gradient_out Gradient on the joint velocities of the leg.
     * 
     * @return The foot of the forward pass.
     */
    __host__ __device__ __forceinline__ Foot foot_from_leg(
        const Leg& leg,
        const LegTransforms& x,
        const base::Pose& pose,
        const peach::math::Motion6f& velocity,
        const float* qd,
        const Foot& foot_gradient,
        base::Pose& pose_gradient_out,
        peach::math::Motion6f& velocity_gradient_out,
        float* q_gradient_out,
        float* qd_gradient_out
    )
    {
        peach::math::Vector3f columns[3];
        const peach::math::Vector3f p = quadruped::foot_jacobian(leg, x, columns);
        const peach::math::Vector3f v = velocity.linear + velocity.angular.cross(p) + columns[0] * qd[0] + columns[1] * qd[1] + columns[2] * qd[2];

        peach::math::Vector3f p_gradient = peach::math::Vector3f::zero();
        peach::math::Vector3f v_gradient = peach::math::Vector3f::zero();

        pose_gradient_out.position += foot_gradient.position;
        base::adjoint::impl::to_world(pose.orientation, p, foot_gradient.position, pose_gradient_out.orientation, p_gradient);
        base::adjoint::impl::to_world(pose.orientation, v, foot_gradient.velocity, pose_gradient_out.orientation, v_gradient);

        velocity_gradient_out.linear += v_gradient;
        velocity_gradient_out.angular += p.cross(v_gradient);
        p_gradient += v_gradient.cross(velocity.angular);

        const peach::math::Vector3f columns_gradient[3] = {v_gradient * qd[0], v_gradient * qd[1], v_gradient * qd[2]};

        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            qd_gradient_out[j] += v_gradient.dot(columns[j]);
        }

        foot_jacobian(leg, x, p_gradient, columns_gradient, q_gradient_out);

        return {pose.position + pose.orientation.to_world(p), pose.orientation.to_world(v)};
    }


    /**
     * @brief Adds the gradients of the spatial force on the calf of a world force on the foot on its inputs.
     * 
     * @param leg Leg.
     * @param x Joint transforms of the leg.
     * @param pose Floating base pose.
     * @param offset Offset of the point of application from the foot point in the world frame.
     * @param force Force in the world frame.
     * @param calf_force_gradient Gradient on the spatial force on the calf.
     * @param[out] pose_gradient_out Gradient on the pose.
     * @param[out] q_gradient_out Gradient on the joint angles of the leg.
     * @param[out] offset_gradient_out Gradient on the offset.
     * @param[out] force_gradient_out Gradient on the force.
     */
    __host__ __device__ __forceinline__ void calf_force(
        const Leg& leg,
        const LegTransforms& x,
        const base::Pose& pose,
        peach::math::Vector3f offset,
        peach::math::Vector3f force,
        peach::math::Force6f calf_force_gradient,
        base::Pose& pose_gradient_out,
        float* q_gradient_out,
        peach::math::Vector3f& offset_gradient_out,
        peach::math::Vector3f& force_gradient_out
    )
    {
        const auto to_calf_adjoint = [&](peach::math::Vector3f w, peach::math::Vector3f r_gradient, peach::math::Vector3f& w_gradient_out) {
            const peach::math::Vector3f in_base = pose.orientation.to_body(w);
            const peach::math::Vector3f in_hip = peach::math::to_child(x.hip.rotation, in_base);
            const peach::math::Vector3f in_thigh = peach::math::to_child(x.thigh.rotation, in_hip);
            peach::math::Vector3f in_thigh_gradient = peach::math::Vector3f::zero();
            peach::math::Vector3f in_hip_gradient = peach::math::Vector3f::zero();
            peach::math::Vector3f in_base_gradient = peach::math::Vector3f::zero();

            impl::to_child(x.calf.rotation, in_thigh, r_gradient, in_thigh_gradient, q_gradient_out[2]);
            impl::to_child(x.thigh.rotation, in_hip, in_thigh_gradient, in_hip_gradient, q_gradient_out[1]);
            impl::to_child(x.hip.rotation, in_base, in_hip_gradient, in_base_gradient, q_gradient_out[0]);
            base::adjoint::impl::to_body(pose.orientation, w, in_base_gradient, pose_gradient_out.orientation, w_gradient_out);
        };
        const auto to_calf = [&](peach::math::Vector3f w) {
            return peach::math::to_child(x.calf.rotation, peach::math::to_child(x.thigh.rotation, peach::math::to_child(x.hip.rotation, pose.orientation.to_body(w))));
        };

        const peach::math::Vector3f point = leg.foot_in_calf + to_calf(offset);
        const peach::math::Vector3f force_in_calf = to_calf(force);
        const peach::math::Vector3f point_gradient = force_in_calf.cross(calf_force_gradient.angular);
        const peach::math::Vector3f force_in_calf_gradient = calf_force_gradient.linear + calf_force_gradient.angular.cross(point);

        to_calf_adjoint(offset, point_gradient, offset_gradient_out);
        to_calf_adjoint(force, force_in_calf_gradient, force_gradient_out);
    }

} // namespace peach::featherstone::quadruped::adjoint
