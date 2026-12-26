// =================================================================================================
// sphere.cuh
//
// Date : 2026-12-24
// Created by : Marina NELSON
//
// This file contains the reverse-mode adjoint of the world point and velocity of a collision
// sphere, and of the mapping of a contact on a sphere to a spatial force on its body.
//
// =================================================================================================

#pragma once

#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/algebra_spatial/transform.hpp"
#include "peach_math/rotation.hpp"
#include "peach_featherstone/adjoint/base.cuh"
#include "peach_featherstone/base.cuh"
#include "peach_featherstone/contact/contact.cuh"
#include "peach_featherstone/quadruped/adjoint/foot.cuh"
#include "peach_featherstone/quadruped/foot.cuh"
#include "peach_featherstone/quadruped/leg.cuh"
#include "peach_featherstone/quadruped/sphere.cuh"
#include "peach_featherstone/quadruped/state.cuh"


namespace peach::featherstone::quadruped::adjoint {

    namespace impl {

        /**
         * @brief Returns the leg whose foot point is the center of a leg sphere.
         *
         * @param leg Leg of the sphere.
         * @param sphere Sphere on a segment of the leg.
         *
         * @return The leg with the sphere center as its foot point.
         */
        __host__ __device__ __forceinline__ Leg sphere_leg(
            const Leg& leg,
            const BodySphere& sphere
        )
        {
            Leg out = leg;

            out.foot_in_calf = sphere.center;

            return out;
        }


        /**
         * @brief Returns the leg transforms with identity joints below the segment of a leg sphere.
         *
         * @param x Joint transforms of the leg.
         * @param segment Segment of the sphere in its leg : 0 hip, 1 thigh, 2 calf.
         *
         * @return The transforms in which the foot point is the sphere center.
         */
        __host__ __device__ __forceinline__ LegTransforms sphere_transforms(
            const LegTransforms& x,
            int segment
        )
        {
            LegTransforms out = x;

            if (segment < 2) { out.calf = {peach::math::AxisRotation<CalfAxis>::from_angle(0.0f), peach::math::Vector3f::zero()}; }
            if (segment < 1) { out.thigh = {peach::math::AxisRotation<ThighAxis>::from_angle(0.0f), peach::math::Vector3f::zero()}; }

            return out;
        }


        /**
         * @brief Adds the gradients of the joints at and above a segment to the gradients of a leg.
         *
         * @param segment_gradient Gradients of the three joints, with the identity joints below the segment.
         * @param segment Segment of the sphere in its leg : 0 hip, 1 thigh, 2 calf.
         * @param[out] gradient_out Gradients of the joints of the leg.
         */
        __host__ __device__ __forceinline__ void add_segment_gradient(
            const float (&segment_gradient)[3],
            int segment,
            float* gradient_out
        )
        {
            for (int j = 0; j <= segment; ++j) {
                gradient_out[j] += segment_gradient[j];
            }
        }

    } // namespace impl


    /**
     * @brief Adds the gradients of the world position and velocity of a sphere center on its inputs.
     *
     * @param leg Leg of the sphere, unused for a sphere on the base.
     * @param sphere Sphere on the base or on a leg segment.
     * @param x Joint transforms of the leg of the sphere, unused for a sphere on the base.
     * @param pose Pose of the base in the world frame.
     * @param velocity Spatial velocity of the base in the base frame.
     * @param qd Joint velocities of the leg of the sphere in radians per second.
     * @param point_gradient Gradients on the world position and velocity.
     * @param[out] pose_gradient_out Gradient on the pose.
     * @param[out] velocity_gradient_out Gradient on the base velocity.
     * @param[out] q_gradient_out Gradients on the joint positions of the leg.
     * @param[out] qd_gradient_out Gradients on the joint velocities of the leg.
     */
    __host__ __device__ __forceinline__ void sphere_point(
        const Leg& leg,
        const BodySphere& sphere,
        const LegTransforms& x,
        const base::Pose& pose,
        const peach::math::Motion6f& velocity,
        const float* qd,
        const SpherePoint& point_gradient,
        base::Pose& pose_gradient_out,
        peach::math::Motion6f& velocity_gradient_out,
        float* q_gradient_out,
        float* qd_gradient_out
    )
    {
        if (sphere.on_base()) {
            const peach::math::Vector3f& p = sphere.center;
            const peach::math::Vector3f body_velocity = velocity.linear + velocity.angular.cross(p);
            peach::math::Vector3f body_velocity_gradient = peach::math::Vector3f::zero();
            peach::math::Vector3f p_gradient = peach::math::Vector3f::zero();

            pose_gradient_out.position += point_gradient.position;
            base::adjoint::impl::to_world(pose.orientation, p, point_gradient.position, pose_gradient_out.orientation, p_gradient);
            base::adjoint::impl::to_world(pose.orientation, body_velocity, point_gradient.velocity, pose_gradient_out.orientation, body_velocity_gradient);
            velocity_gradient_out.linear += body_velocity_gradient;
            velocity_gradient_out.angular += p.cross(body_velocity_gradient);

            return;
        }

        const int k = sphere.leg_segment();
        const float segment_qd[3] = {qd[0], k >= 1 ? qd[1] : 0.0f, k == 2 ? qd[2] : 0.0f};
        float q_gradient[3] = {};
        float qd_gradient[3] = {};

        foot_from_leg(impl::sphere_leg(leg, sphere), impl::sphere_transforms(x, k), pose, velocity, segment_qd, Foot{point_gradient.position, point_gradient.velocity}, pose_gradient_out, velocity_gradient_out, q_gradient, qd_gradient);
        impl::add_segment_gradient(q_gradient, k, q_gradient_out);
        impl::add_segment_gradient(qd_gradient, k, qd_gradient_out);
    }


    /**
     * @brief Adds the gradients of the spatial force of a contact on a sphere on its inputs.
     *
     * @param leg Leg of the sphere, unused for a sphere on the base.
     * @param sphere Sphere on the base or on a leg segment.
     * @param x Joint transforms of the leg of the sphere, unused for a sphere on the base.
     * @param pose Pose of the base in the world frame.
     * @param contact Active contact on the sphere, in the world frame.
     * @param force_gradient Gradient on the spatial force on the body of the sphere.
     * @param[out] pose_gradient_out Gradient on the pose.
     * @param[out] q_gradient_out Gradients on the joint positions of the leg.
     * @param[out] normal_gradient_out Gradient on the contact normal.
     * @param[out] contact_force_gradient_out Gradient on the contact force.
     */
    __host__ __device__ __forceinline__ void add_sphere_force(
        const Leg& leg,
        const BodySphere& sphere,
        const LegTransforms& x,
        const base::Pose& pose,
        const contact::Sample& contact,
        const peach::math::Force6f& force_gradient,
        base::Pose& pose_gradient_out,
        float* q_gradient_out,
        peach::math::Vector3f& normal_gradient_out,
        peach::math::Vector3f& contact_force_gradient_out
    )
    {
        const peach::math::Vector3f offset = -contact.normal * sphere.radius;

        if (sphere.on_base()) {
            const peach::math::Vector3f point = sphere.center + pose.orientation.to_body(offset);
            const peach::math::Vector3f body_force = pose.orientation.to_body(contact.force);
            const peach::math::Vector3f point_gradient = body_force.cross(force_gradient.angular);
            const peach::math::Vector3f body_force_gradient = force_gradient.linear + force_gradient.angular.cross(point);
            peach::math::Vector3f offset_gradient = peach::math::Vector3f::zero();

            base::adjoint::impl::to_body(pose.orientation, offset, point_gradient, pose_gradient_out.orientation, offset_gradient);
            base::adjoint::impl::to_body(pose.orientation, contact.force, body_force_gradient, pose_gradient_out.orientation, contact_force_gradient_out);
            normal_gradient_out -= offset_gradient * sphere.radius;

            return;
        }

        const int k = sphere.leg_segment();
        float q_gradient[3] = {};
        peach::math::Vector3f offset_gradient = peach::math::Vector3f::zero();

        calf_force(impl::sphere_leg(leg, sphere), impl::sphere_transforms(x, k), pose, offset, contact.force, force_gradient, pose_gradient_out, q_gradient, offset_gradient, contact_force_gradient_out);
        impl::add_segment_gradient(q_gradient, k, q_gradient_out);
        normal_gradient_out -= offset_gradient * sphere.radius;
    }

} // namespace peach::featherstone::quadruped::adjoint
