// =================================================================================================
// huntcrossley.cuh
//
// Date : 2026-11-19
// Created by : Marina NELSON
//
// This file contains the Hunt-Crossley contact model of the normal force, with regularized
// Coulomb friction.
//
// =================================================================================================

#pragma once

#include <cmath>

#include "peach_math/algebra_linear/matrix3.hpp"
#include "peach_math/algebra_linear/symmetric3.hpp"
#include "peach_math/algebra_linear/symmetric6.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_featherstone/contact/contact.cuh"
#include "peach_featherstone/terrain.cuh"


namespace peach::featherstone {

    namespace contact {

        /**
         * @brief Hunt-Crossley contact model of normal force with regularized Coulomb friction.
         */
        struct HuntCrossley {

            float stiffness = 5.0e5f;
            float damping = 5.0f;
            float friction = 0.8f;
            float slip_velocity = 0.1f;
            float epsilon = 1.0e-4f;


            /**
             * @brief Returns the contact between a sphere and the terrain.
             * 
             * @param surface Height and unit normal of the terrain below the sphere center.
             * @param center Center of the sphere in the world frame.
             * @param velocity Velocity of the sphere center in the world frame.
             * @param radius Radius of the sphere.
             * @param inverse_mass Inverse mass of the foot along the vertical.
             * @param h Step size in seconds.
             * 
             * @return The contact.
             */
            __host__ __device__ __forceinline__ Sample force(
                const terrain::HeightSample& surface,
                peach::math::Vector3f center,
                peach::math::Vector3f velocity,
                float radius,
                float inverse_mass,
                float h
            ) const
            {
                return respond(radius - (center.z - surface.height) * surface.normal.z, surface.normal, center, velocity, radius, inverse_mass, h);
            }


            /**
             * @brief Returns the contact between a sphere and the closest point of one terrain surface.
             * 
             * @param surface Signed distance from the sphere center to the terrain, with the closest point of the terrain surface.
             * @param center Center of the sphere in the world frame.
             * @param velocity Velocity of the sphere center in the world frame.
             * @param radius Radius of the sphere.
             * @param inverse_mass Inverse mass of the foot along the surface normal.
             * @param h Step size in seconds.
             * 
             * @return The contact.
             */
            __host__ __device__ __forceinline__ Sample force(
                const terrain::DistanceSample& surface,
                peach::math::Vector3f center,
                peach::math::Vector3f velocity,
                float radius,
                float inverse_mass,
                float h
            ) const
            {
                return respond(radius - surface.distance, surface.normal, center, velocity, radius, inverse_mass, h);
            }

        private:

            __host__ __device__ __forceinline__ Sample respond(
                float penetration,
                peach::math::Vector3f normal,
                peach::math::Vector3f center,
                peach::math::Vector3f velocity,
                float radius,
                float inverse_mass,
                float h
            ) const
            {
                const peach::math::Vector3f point = center - normal * radius;
                if (!(penetration > 0.0f)) { return {peach::math::Vector3f::zero(), point, normal, penetration, false}; }

                const float penetration_root = sqrtf(penetration);
                const float speed_along_normal = velocity.dot(normal);
                const float spring_force = stiffness * penetration * penetration_root;
                const float damper_coefficient = spring_force * damping;
                const float damper_gain = damper_coefficient / (1.0f + h * damper_coefficient * inverse_mass);
                const float normal_force = fmaxf(spring_force - damper_gain * speed_along_normal, 0.0f);

                if (normal_force == 0.0f) { return {peach::math::Vector3f::zero(), point, normal, penetration, true}; }

                const peach::math::Vector3f tangential_velocity = velocity - normal * speed_along_normal;
                const float slip_speed_sq = tangential_velocity.norm_squared();
                const float slip_speed = sqrtf(slip_speed_sq);
                const float friction_slope = friction * normal_force * tanhf(slip_speed / slip_velocity) / sqrtf(slip_speed_sq + epsilon * epsilon);
                const float friction_gain = friction_slope / (1.0f + h * friction_slope * inverse_mass);

                return {normal * normal_force - tangential_velocity * friction_gain, point, normal, penetration, true};
            }
        };

    } // namespace contact


    static_assert(HeightContact<contact::HuntCrossley> && DistanceContact<contact::HuntCrossley>);

} // namespace peach::featherstone
