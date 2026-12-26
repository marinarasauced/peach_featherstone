#pragma once

#include <cstdint>
#include <random>

#include "peach_math/algebra_linear/matrix3.hpp"
#include "peach_math/algebra_linear/symmetric3.hpp"
#include "peach_math/algebra_linear/symmetric6.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/algebra_spatial/transform.hpp"
#include "peach_math/quaternion.hpp"
#include "peach_featherstone/rigid_body_inertia.cuh"


namespace support {

    /// Number of random trials in a property test.
    inline constexpr int TRIALS = 200;

    /// Number of random trials in a property test of the quadruped.
    inline constexpr int QUADRUPED_TRIALS = 40;


    /**
     * @brief Generates random values for the tests.
     * 
     * @details
     * The sequence depends only on the seed.
     */
    class Generator {

    public:

        explicit Generator(
            std::uint64_t seed
        ) : engine_(seed)
        {
        }


        float scalar(
            float scale
        )
        {
            return std::uniform_real_distribution<float>(-scale, scale)(engine_);
        }


        float positive(
            float low,
            float high
        )
        {
            return std::uniform_real_distribution<float>(low, high)(engine_);
        }


        peach::math::Vector3f vector3(
            float scale
        )
        {
            return {scalar(scale), scalar(scale), scalar(scale)};
        }


        peach::math::Matrix3f matrix3(
            float scale
        )
        {
            peach::math::Matrix3f a{};

            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    a.m[i][j] = scalar(scale);
                }
            }

            return a;
        }


        peach::math::Symmetric3f symmetric3(
            float scale
        )
        {
            return {scalar(scale), scalar(scale), scalar(scale), scalar(scale), scalar(scale), scalar(scale)};
        }


        /**
         * @brief Generates `B B^T + 0.5 1` for a random `B`.
         */
        peach::math::Symmetric3f positive_definite3(
        )
        {
            const peach::math::Matrix3f b = matrix3(1.0f);
            const peach::math::Symmetric3f s = peach::math::Symmetric3f::from_matrix3(b.multiply_matrix3(b.transpose()));

            return s + peach::math::Symmetric3f{0.5f, 0.5f, 0.5f, 0.0f, 0.0f, 0.0f};
        }


        /**
         * @brief Generates `B B^T + 0.5 1` for a random six by six `B`.
         */
        peach::math::Symmetric6f positive_definite6(
        )
        {
            double b[6][6];

            for (int i = 0; i < 6; ++i) {
                for (int j = 0; j < 6; ++j) {
                    b[i][j] = scalar(1.0f);
                }
            }

            peach::math::Symmetric6f s = peach::math::Symmetric6f::zero();

            for (int i = 0; i < 6; ++i) {
                for (int j = i; j < 6; ++j) {
                    double sum = i == j ? 0.5 : 0.0;

                    for (int k = 0; k < 6; ++k) {
                        sum += b[i][k] * b[j][k];
                    }

                    s.set(i, j, static_cast<float>(sum));
                }
            }

            return s;
        }

        peach::math::Quaternionf quaternion()
        {
            const float w = scalar(1.0f);
            const float x = scalar(1.0f);
            const float y = scalar(1.0f);
            const float z = scalar(1.0f);

            return peach::math::Quaternionf{w, x, y, z}.normalized();
        }


        peach::math::Matrix3f rotation()
        {
            return quaternion().to_matrix3();
        }

        peach::math::Transform<peach::math::Matrix3f> transform()
        {
            return {rotation(), vector3(0.5f)};
        }


        template <typename S>
        S spatial(
            float scale
        )
        {
            return {vector3(scale), vector3(scale)};
        }

        peach::math::Motion6f motion(float scale) { return spatial<peach::math::Motion6f>(scale); }
        peach::math::Force6f force(float scale) { return spatial<peach::math::Force6f>(scale); }


        /**
         * @brief Generates a physical inertia.
         * 
         * @details
         * The mass is in [0.2, 2] kg and the center of mass is within 0.2 m.
         * The principal moments are in [1e-3, 1e-2] kg m^2 and rotated by a random rotation.
         */
        peach::featherstone::RigidBodyInertia6f inertia(
        )
        {
            const peach::math::Matrix3f r = rotation();
            const peach::math::Matrix3f d{{{positive(1e-3f, 1e-2f), 0.0f, 0.0f}, {0.0f, positive(1e-3f, 1e-2f), 0.0f}, {0.0f, 0.0f, positive(1e-3f, 1e-2f)}}};
            const peach::math::Symmetric3f about_com = peach::math::Symmetric3f::from_matrix3(r.multiply_matrix3(d).multiply_matrix3(r.transpose()));

            return peach::featherstone::RigidBodyInertia6f::from_com(positive(0.2f, 2.0f), vector3(0.2f), about_com);
        }

    private:

        std::mt19937_64 engine_;
    };


} // namespace support
