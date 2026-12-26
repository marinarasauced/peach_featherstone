// =================================================================================================
// base.cuh
//
// Date : 2026-12-24
// Created by : Marina NELSON
//
// This file contains the reverse-mode adjoint of the floating base ; i.e., of the gravity 
// in the base frame and of the semi-implicit Euler step of the base.
//
// =================================================================================================

#pragma once

#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/quaternion.hpp"
#include "peach_featherstone/base.cuh"


namespace peach::featherstone::base::adjoint {

    namespace impl {

        /**
         * @brief Returns the component-wise sum of two quaternions.
         * 
         * @param a First quaternion.
         * @param b Second quaternion.
         * 
         * @return The sum a + b.
         */
        __host__ __device__ __forceinline__ peach::math::Quaternionf add(
            const peach::math::Quaternionf& a,
            const peach::math::Quaternionf& b
        )
        {
            return {a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z};
        }


        /**
         * @brief Adds the gradients of the rotation r = q.to_world(v) on the quaternion and the vector.
         * 
         * @param q Quaternion.
         * @param v Vector.
         * @param r_gradient Gradient on the rotated vector.
         * @param[out] q_gradient_out Gradient on the quaternion.
         * @param[out] v_gradient_out Gradient on the vector.
         */
        __host__ __device__ __forceinline__ void to_world(
            const peach::math::Quaternionf& q,
            peach::math::Vector3f v,
            peach::math::Vector3f r_gradient,
            peach::math::Quaternionf& q_gradient_out,
            peach::math::Vector3f& v_gradient_out
        )
        {
            const peach::math::Vector3f u = q.vector3();
            const peach::math::Vector3f u_gradient = (v.cross(r_gradient) * q.w + r_gradient * u.dot(v) + v * u.dot(r_gradient) - u * (2.0f * v.dot(r_gradient))) * 2.0f;

            q_gradient_out = add(q_gradient_out, {2.0f * r_gradient.dot(u.cross(v)), u_gradient.x, u_gradient.y, u_gradient.z});
            v_gradient_out += q.to_body(r_gradient);
        }


        /**
         * @brief Adds the gradients of the rotation r = q.to_body(v) on the quaternion and the vector.
         * 
         * @param q Quaternion.
         * @param v Vector.
         * @param r_gradient Gradient on the rotated vector.
         * @param[out] q_gradient_out Gradient on the quaternion.
         * @param[out] v_gradient_out Gradient on the vector.
         */
        __host__ __device__ __forceinline__ void to_body(
            const peach::math::Quaternionf& q,
            peach::math::Vector3f v,
            peach::math::Vector3f r_gradient,
            peach::math::Quaternionf& q_gradient_out,
            peach::math::Vector3f& v_gradient_out
        )
        {
            peach::math::Quaternionf conjugate_gradient{0.0f, 0.0f, 0.0f, 0.0f};

            to_world(q.conjugate(), v, r_gradient, conjugate_gradient, v_gradient_out);
            q_gradient_out = add(q_gradient_out, conjugate_gradient.conjugate());
        }


        /**
         * @brief Adds the gradients of the product p = a * b on its two quaternions.
         * 
         * @param a Left quaternion.
         * @param b Right quaternion.
         * @param p_gradient Gradient on the product.
         * @param[out] a_gradient_out Gradient on a.
         * @param[out] b_gradient_out Gradient on b.
         */
        __host__ __device__ __forceinline__ void multiply(
            const peach::math::Quaternionf& a,
            const peach::math::Quaternionf& b,
            const peach::math::Quaternionf& p_gradient,
            peach::math::Quaternionf& a_gradient_out,
            peach::math::Quaternionf& b_gradient_out
        )
        {
            a_gradient_out = add(a_gradient_out, p_gradient * b.conjugate());
            b_gradient_out = add(b_gradient_out, a.conjugate() * p_gradient);
        }


        /**
         * @brief Adds the gradient of the normalization n = p / |p| on p.
         * 
         * @param p Quaternion before the normalization.
         * @param n_gradient Gradient on the unit quaternion.
         * @param[out] p_gradient_out Gradient on p.
         */
        __host__ __device__ __forceinline__ void normalized(
            const peach::math::Quaternionf& p,
            const peach::math::Quaternionf& n_gradient,
            peach::math::Quaternionf& p_gradient_out
        )
        {
            const float norm_sq = p.w * p.w + p.x * p.x + p.y * p.y + p.z * p.z;

            if (!(norm_sq > 0.0f)) {
                return;
            }

            const float k = 1.0f / sqrtf(norm_sq);
            const peach::math::Quaternionf n{p.w * k, p.x * k, p.y * k, p.z * k};
            const float along = n.w * n_gradient.w + n.x * n_gradient.x + n.y * n_gradient.y + n.z * n_gradient.z;

            p_gradient_out = add(p_gradient_out, {(n_gradient.w - n.w * along) * k, (n_gradient.x - n.x * along) * k, (n_gradient.y - n.y * along) * k, (n_gradient.z - n.z * along) * k});
        }


        /**
         * @brief Adds the gradient of q = Quaternionf::from_rotation_vector(phi) on the rotation vector.
         * 
         * @details
         * Below `SERIES_ANGLE_SQ`, the series is used to avoid cancellation in float.
         * 
         * @param phi Rotation vector in radians.
         * @param q_gradient Gradient on the quaternion.
         * @param[out] phi_gradient_out Gradient on the rotation vector.
         */
        __host__ __device__ __forceinline__ void from_rotation_vector(
            peach::math::Vector3f phi,
            const peach::math::Quaternionf& q_gradient,
            peach::math::Vector3f& phi_gradient_out
        )
        {
            constexpr float SERIES_ANGLE_SQ = 1.0e-2f;
            const float theta2 = phi.norm_squared();
            float k;
            float slope;

            if (theta2 > SERIES_ANGLE_SQ) {
                const float theta = sqrtf(theta2);
                float s;
                float c;

                PEACH_SINCOSF(0.5f * theta, s, c);
                k = s / theta;
                slope = (0.5f * theta * c - s) / (theta2 * theta);
            }
            else {
                k = 0.5f - theta2 / 48.0f + theta2 * theta2 / 3840.0f;
                slope = -1.0f / 24.0f + theta2 / 960.0f;
            }

            const peach::math::Vector3f u_gradient = q_gradient.vector3();

            phi_gradient_out += phi * (-0.5f * k * q_gradient.w) + u_gradient * k + phi * (slope * phi.dot(u_gradient));
        }

    } // namespace impl


    /**
     * @brief Adds the gradients of the gravity in the base frame on the pose and on the gravity in the world frame.
     * 
     * @details
     * The orientation gradient is on the four components (w, x, y, z).
     * 
     * @param pose Floating base pose.
     * @param g Gravitational acceleration in the world frame.
     * @param gravity_gradient Gradient on the gravitational acceleration in the base frame.
     * @param[out] pose_gradient_out Gradient on the pose.
     * @param[out] g_gradient_out Gradient on the gravitational acceleration in the world frame.
     */
    __host__ __device__ __forceinline__ void gravity(
        const Pose& pose,
        peach::math::Vector3f g,
        peach::math::Vector3f gravity_gradient,
        Pose& pose_gradient_out,
        peach::math::Vector3f& g_gradient_out
    )
    {
        impl::to_body(pose.orientation, g, gravity_gradient, pose_gradient_out.orientation, g_gradient_out);
    }


    /**
     * @brief Adds the gradients of the semi-implicit Euler step of the floating base on its inputs.
     * 
     * @details
     * The orientation gradient is on the four components (w, x, y, z).
     * 
     * @param pose Floating base pose.
     * @param velocity Floating base velocity in the base frame.
     * @param acceleration Floating base acceleration in the base frame.
     * @param h Step size in seconds.
     * @param pose_next_gradient Gradient on the pose after the step.
     * @param velocity_next_gradient Gradient on the velocity after the step.
     * @param[out] pose_gradient_out Gradient on the pose.
     * @param[out] velocity_gradient_out Gradient on the velocity.
     * @param[out] acceleration_gradient_out Gradient on the acceleration.
     */
    __host__ __device__ __forceinline__ void semi_implicit_euler_step(
        const Pose& pose,
        peach::math::Motion6f velocity,
        peach::math::Motion6f acceleration,
        float h,
        const Pose& pose_next_gradient,
        peach::math::Motion6f velocity_next_gradient,
        Pose& pose_gradient_out,
        peach::math::Motion6f& velocity_gradient_out,
        peach::math::Motion6f& acceleration_gradient_out
    )
    {
        const peach::math::Vector3f velocity_angular = velocity.angular + acceleration.angular * h;
        const peach::math::Vector3f velocity_linear = velocity.linear + (acceleration.linear + velocity.angular.cross(velocity.linear)) * h;
        const peach::math::Vector3f phi = velocity_angular * h;
        const peach::math::Quaternionf diff = peach::math::Quaternionf::from_rotation_vector(phi);
        const peach::math::Quaternionf product = pose.orientation * diff;

        peach::math::Vector3f velocity_angular_gradient = velocity_next_gradient.angular;
        peach::math::Vector3f velocity_linear_gradient = peach::math::Vector3f::zero();
        peach::math::Quaternionf diff_gradient{0.0f, 0.0f, 0.0f, 0.0f};
        peach::math::Quaternionf product_gradient{0.0f, 0.0f, 0.0f, 0.0f};
        peach::math::Vector3f phi_gradient = peach::math::Vector3f::zero();

        impl::to_body(diff, velocity_linear, velocity_next_gradient.linear, diff_gradient, velocity_linear_gradient);
        impl::normalized(product, pose_next_gradient.orientation, product_gradient);
        impl::multiply(pose.orientation, diff, product_gradient, pose_gradient_out.orientation, diff_gradient);

        pose_gradient_out.position += pose_next_gradient.position;
        impl::to_world(pose.orientation, velocity_linear, pose_next_gradient.position * h, pose_gradient_out.orientation, velocity_linear_gradient);

        impl::from_rotation_vector(phi, diff_gradient, phi_gradient);
        velocity_angular_gradient += phi_gradient * h;

        const peach::math::Vector3f cross_gradient = velocity_linear_gradient * h;

        velocity_gradient_out.linear += velocity_linear_gradient + cross_gradient.cross(velocity.angular);
        velocity_gradient_out.angular += velocity_angular_gradient + velocity.linear.cross(cross_gradient);
        acceleration_gradient_out.linear += cross_gradient;
        acceleration_gradient_out.angular += velocity_angular_gradient * h;
    }

} // namespace peach::featherstone::base::adjoint
