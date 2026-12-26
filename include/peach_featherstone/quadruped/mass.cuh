// =================================================================================================
// mass.cuh
//
// Date : 2026-11-19
// Created by : Marina NELSON
//
// This file contains the factor of the floating-base mass matrix, with the legs eliminated onto
// the base, and the solve for the generalized acceleration.
//
// References :
// - Featherstone, Rigid Body Dynamics Algorithms (2008), Sec. 6.5 and 9.3.
//
// =================================================================================================

#pragma once

#include "peach_math/algebra_linear/matrix3.hpp"
#include "peach_math/algebra_linear/symmetric3.hpp"
#include "peach_math/algebra_linear/symmetric6.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/algebra_spatial/transform.hpp"
#include "peach_featherstone/quadruped/leg.cuh"
#include "peach_featherstone/quadruped/state.cuh"
#include "peach_featherstone/rigid_body_inertia.cuh"


namespace peach::featherstone::quadruped {

    /**
     * @brief Factor of one leg, with the LDLT of its joint block and the columns that couple it to the base.
     */
    struct LegFactor {

        peach::math::Ldl3f ldl;
        peach::math::Force6f g[3];
    };


    /**
     * @brief Factor of the mass matrix with the legs eliminated onto the base.
     * 
     * @details
     * The base factor is the LDLT of the Schur complement `A = Ic - sum F_L H_L^-1 F_L^T`.
     */
    struct MassFactor {

        LegFactor legs[LEGS];
        peach::math::Ldl6f base;


        /**
         * @brief Returns the smallest pivot of the base and the leg factors.
         * 
         * @return The smallest pivot.
         */
        __host__ __device__ __forceinline__ float min_pivot(
        ) const
        {
            using std::isnan;
            float p = base.pivot(0);
            const auto take = [&](float d) { if (isnan(d) || d < p) { p = d; } };

            #pragma unroll
            for (int i = 1; i < 6; ++i) {
                take(base.pivot(i));
            }

            #pragma unroll
            for (const LegFactor& leg : legs) {

                #pragma unroll
                for (const float d : leg.ldl.pivots) {
                    take(d);
                }
            }

            return p;
        }


        /**
         * @brief Solves for the generalized acceleration.
         * 
         * @details
         * The legs are eliminated onto the base.
         * Then the base acceleration is solved.
         * Then the acceleration of each leg is solved.
         * 
         * @param base_force Spatial force on the base in the base frame.
         * @param tau Joint torques in newton meters.
         * 
         * @return The generalized acceleration.
         */
        __host__ __device__ __forceinline__ GeneralizedAcceleration solve(
            peach::math::Force6f base_force,
            const float (&tau)[LEGS][3]
        ) const
        {
            peach::math::Force6f b = base_force;
            float y[LEGS][3];

            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {

                const LegFactor& leg = legs[l];
                leg.ldl.forward(tau[l], y[l]);

                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    b -= leg.g[j] * (leg.ldl.inverse_pivots[j] * y[l][j]);
                }
            }

            peach::math::Vector3f angular;
            peach::math::Vector3f linear;
            base.solve(b.angular, b.linear, angular, linear);

            GeneralizedAcceleration out{};
            out.base_acceleration = peach::math::Motion6f{angular, linear};

            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {

                const LegFactor& leg = legs[l];
                float z[3];

                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    z[j] = leg.ldl.inverse_pivots[j] * (y[l][j] - peach::math::power(out.base_acceleration, leg.g[j]));
                }

                leg.ldl.backward(z, out.qdd[l]);
            }

            return out;
        }
    };


    /**
     * @brief Non-zero blocks of the mass matrix.
     * 
     * @details
     * The base block is the composite inertia of the whole robot in the base frame.
     * The coupling of each leg joint to the base is in the base frame.
     * The joint block of each leg includes the armature.
     */
    struct MassMatrix {

        RigidBodyInertia6f base;
        peach::math::Force6f coupling[LEGS][3];
        peach::math::Symmetric3f legs[LEGS];


        /**
         * @brief Factors the mass matrix.
         * 
         * @return The factor with the legs eliminated onto the base.
         */
        __host__ __device__ __forceinline__ MassFactor factor(
        ) const
        {
            peach::math::Symmetric6f a = base.to_symmetric6();
            MassFactor out{};

            #pragma unroll
            for (int l = 0; l < LEGS; ++l) {

                LegFactor& leg = out.legs[l];

                leg.ldl = legs[l].ldlt();
                leg.ldl.forward(coupling[l], leg.g);

                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    a.subtract_scaled_outer(leg.ldl.inverse_pivots[j], leg.g[j].angular, leg.g[j].linear);
                }
            }

            out.base = a.ldlt();

            return out;
        }
    };

} // namespace peach::featherstone::quadruped
