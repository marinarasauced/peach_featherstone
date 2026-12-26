// =================================================================================================
// contact.cuh
//
// Date : 2026-11-19
// Created by : Marina NELSON
//
// This file contains the contact sample of one sphere and the concept of a contact model.
//
// =================================================================================================

#pragma once

#include <concepts>

#include "peach_math/algebra_linear/matrix3.hpp"
#include "peach_math/algebra_linear/symmetric3.hpp"
#include "peach_math/algebra_linear/symmetric6.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_featherstone/terrain.cuh"


namespace peach::featherstone {

    namespace contact {

        /**
         * @brief Contact of one sphere.
         * 
         * @details
         * The force acts on the sphere at the world frame point in newtons.
         * The point is the lowest point on the sphere normal to the terrain, and the normal is the unit normal of the terrain below the sphere center.
         * The penetration is in meters and is negative without contact.
         * The contact is active only when the penetration is positive.
         */
        struct Sample {

            peach::math::Vector3f force = peach::math::Vector3f::zero();
            peach::math::Vector3f point = peach::math::Vector3f::zero();
            peach::math::Vector3f normal = peach::math::Vector3f::zero();
            float penetration = 0.0f;
            bool active = false;
        };

    } // namespace contact


    /**
     * @brief Requirements on a contact model that computes the force acting on a sphere from the terrain surface below it.
     * 
     * @tparam M Type to check.
     */
    template <typename M>
    concept HeightContact = 
        requires(
            const M& model,
            const terrain::HeightSample& surface,
            peach::math::Vector3f center,
            peach::math::Vector3f velocity,
            float radius,
            float inverse_mass,
            float h
        )
        {
            { model.force(surface, center, velocity, radius, inverse_mass, h) } -> std::same_as<contact::Sample>;
        };

    
    /**
     * @brief Requirements on a contact model that computes the force acting on a sphere from the closest point of the terrain surface.
     * 
     * @tparam M Type to check.
     */
    template <typename M>
    concept DistanceContact =
        requires(
            const M& model,
            const terrain::DistanceSample& surface,
            peach::math::Vector3f center,
            peach::math::Vector3f velocity,
            float radius,
            float inverse_mass,
            float h
        )
        {
            { model.force(surface, center, velocity, radius, inverse_mass, h) } -> std::same_as<contact::Sample>;
        };

} // namespace peach::featherstone
