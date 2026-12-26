// =================================================================================================
// sphere.cuh
//
// Date : 2026-12-24
// Created by : Marina NELSON
//
// This file contains the collision spheres on the base and on the leg segments, 
// their world point and velocity, and the mapping of a contact on a sphere to a spatial force 
// on its body.
//
// =================================================================================================

#pragma once

#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/algebra_spatial/transform.hpp"
#include "peach_math/rotation.hpp"
#include "peach_featherstone/base.cuh"
#include "peach_featherstone/contact/contact.cuh"
#include "peach_featherstone/quadruped/leg.cuh"
#include "peach_featherstone/quadruped/segment.cuh"
#include "peach_featherstone/quadruped/state.cuh"


namespace peach::featherstone::quadruped {

    /**
     * @brief Collision sphere fixed on the base or on a leg segment.
     *
     * @details
     * The segment is numbered as in segment.cuh.
     * A negative segment turns the sphere off.
     * The center is in the frame of the segment in meters, and the radius is in meters.
     */
    struct BodySphere {

        int segment;
        peach::math::Vector3f center;
        float radius;

        /// Returns true if the sphere is on the base.
        __host__ __device__ __forceinline__ bool on_base() const { return segment == BASE_SEGMENT; }


        /// Returns true if the sphere is on a leg segment.
        __host__ __device__ __forceinline__ bool on_leg() const { return segment > BASE_SEGMENT && segment <= LEGS * LEG_SEGMENTS; }


        /// Returns the leg of a sphere on a leg segment.
        __host__ __device__ __forceinline__ int leg() const { return (segment - 1) / LEG_SEGMENTS; }


        /// Returns the segment in its leg of a sphere on a leg segment : 0 hip, 1 thigh, 2 calf.
        __host__ __device__ __forceinline__ int leg_segment() const { return (segment - 1) % LEG_SEGMENTS; }
    };


    /**
     * @brief Point of a sphere center defined by its world position and velocity.
     *
     * @details
     * The position is in meters and the velocity is in meters per second.
     */
    struct SpherePoint {

        peach::math::Vector3f position;
        peach::math::Vector3f velocity;
    };


    /**
     * @brief Returns the world position and velocity of the center of a sphere.
     *
     * @param sphere Sphere on the base or on a leg segment.
     * @param transforms Joint transforms of the legs.
     * @param pose Pose of the base in the world frame.
     * @param velocity Spatial velocity of the base in the base frame.
     * @param qd Joint velocities in radians per second.
     *
     * @return The world position and velocity of the sphere center.
     */
    __host__ __device__ __forceinline__ SpherePoint sphere_point(
        const BodySphere& sphere,
        const LegTransforms (&transforms)[LEGS],
        const base::Pose& pose,
        const peach::math::Motion6f& velocity,
        const float (&qd)[LEGS][3]
    )
    {
        const peach::math::Quaternionf& orientation = pose.orientation;
        const peach::math::Vector3f& p = sphere.center;

        if (sphere.on_base()) {
            return {pose.position + orientation.to_world(p), orientation.to_world(velocity.linear + velocity.angular.cross(p))};
        }

        const int k = sphere.leg_segment();
        const LegTransforms& x = transforms[sphere.leg()];
        const float (&leg_qd)[3] = qd[sphere.leg()];
        peach::math::Vector3f in_parent = p;

        if (k == 2) { in_parent = x.calf.origin + peach::math::to_parent(x.calf.rotation, in_parent); }
        if (k >= 1) { in_parent = x.thigh.origin + peach::math::to_parent(x.thigh.rotation, in_parent); }

        const peach::math::Vector3f point_base = x.hip.origin + peach::math::to_parent(x.hip.rotation, in_parent);
        peach::math::Vector3f v = velocity.linear + velocity.angular.cross(point_base) + HipAxis::unit<float>().cross(point_base - x.hip.origin) * leg_qd[0];

        if (k >= 1) {
            const peach::math::Vector3f axis = peach::math::to_parent(x.hip.rotation, ThighAxis::unit<float>());
            const peach::math::Vector3f origin = x.hip.origin + peach::math::to_parent(x.hip.rotation, x.thigh.origin);

            v += axis.cross(point_base - origin) * leg_qd[1];

            if (k == 2) {
                const peach::math::Vector3f calf_axis = peach::math::to_parent(x.hip.rotation, peach::math::to_parent(x.thigh.rotation, CalfAxis::unit<float>()));
                const peach::math::Vector3f calf_origin = origin + peach::math::to_parent(x.hip.rotation, peach::math::to_parent(x.thigh.rotation, x.calf.origin));

                v += calf_axis.cross(point_base - calf_origin) * leg_qd[2];
            }
        }

        return {pose.position + orientation.to_world(point_base), orientation.to_world(v)};
    }


    /**
     * @brief Adds the spatial force of a contact on a sphere to the external forces on its body.
     *
     * @details
     * The contact force acts at the center minus the normal times the radius.
     * A force on the base is in the base frame, and a force on a leg segment is in the frame of the segment.
     *
     * @param sphere Sphere on the base or on a leg segment.
     * @param transforms Joint transforms of the legs.
     * @param pose Pose of the base in the world frame.
     * @param contact Active contact on the sphere, in the world frame.
     * @param[out] lambda_out External forces that receive the force.
     */
    __host__ __device__ __forceinline__ void add_sphere_force(
        const BodySphere& sphere,
        const LegTransforms (&transforms)[LEGS],
        const base::Pose& pose,
        const contact::Sample& contact,
        ExternalForces& lambda_out
    )
    {
        const peach::math::Quaternionf& orientation = pose.orientation;

        if (sphere.on_base()) {
            const peach::math::Vector3f point = sphere.center + orientation.to_body(-contact.normal * sphere.radius);

            lambda_out.base_force += peach::math::Force6f::from_point_force(point, orientation.to_body(contact.force));

            return;
        }

        const int l = sphere.leg();
        const int k = sphere.leg_segment();
        const LegTransforms& x = transforms[l];
        const auto to_segment = [&](peach::math::Vector3f w) {
            peach::math::Vector3f b = peach::math::to_child(x.hip.rotation, orientation.to_body(w));

            if (k >= 1) { b = peach::math::to_child(x.thigh.rotation, b); }
            if (k == 2) { b = peach::math::to_child(x.calf.rotation, b); }

            return b;
        };

        lambda_out.leg_forces[l][k] += peach::math::Force6f::from_point_force(sphere.center + to_segment(-contact.normal * sphere.radius), to_segment(contact.force));
    }

} // namespace peach::featherstone::quadruped
