#pragma once

#include <gtest/gtest.h>

#include "peach_math/algebra_linear/matrix3.hpp"
#include "peach_math/algebra_linear/symmetric3.hpp"
#include "peach_math/algebra_linear/symmetric6.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/algebra_spatial/transform.hpp"
#include "peach_featherstone/rigid_body_inertia.cuh"
#include "support/math.cuh"


namespace support {

    inline void expect_near(
        const peach::math::Vector3f& a,
        const peach::math::Vector3f& b,
        double tolerance
    )
    {
        EXPECT_TRUE(near(a.x, b.x, tolerance) && near(a.y, b.y, tolerance) && near(a.z, b.z, tolerance))
            << "(" << a.x << ", " << a.y << ", " << a.z << ") against (" << b.x << ", " << b.y << ", " << b.z << ")";
    }


    inline void expect_near(
        const peach::math::Matrix3f& a,
        const peach::math::Matrix3f& b,
        double tolerance
    )
    {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                EXPECT_TRUE(near(a.m[i][j], b.m[i][j], tolerance)) << "entry (" << i << ", " << j << "): " << a.m[i][j] << " against " << b.m[i][j];
            }
        }
    }


    inline void expect_near(
        const peach::math::Symmetric3f& a,
        const peach::math::Symmetric3f& b,
        double tolerance
    )
    {
        expect_near(a.to_matrix3(), b.to_matrix3(), tolerance);
    }


    inline void expect_near(
        const peach::math::Symmetric6f& a,
        const peach::math::Symmetric6f& b,
        double tolerance
    )
    {
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                EXPECT_TRUE(near(a.get(i, j), b.get(i, j), tolerance)) << "entry (" << i << ", " << j << "): " << a.get(i, j) << " against " << b.get(i, j);
            }
        }
    }


    template <typename Tag>
    inline void expect_near(
        const peach::math::Spatial6f<Tag>& a,
        const peach::math::Spatial6f<Tag>& b,
        double tolerance
    )
    {
        expect_near(a.angular, b.angular, tolerance);
        expect_near(a.linear, b.linear, tolerance);
    }


    inline void expect_near(
        const peach::featherstone::RigidBodyInertia6f& a,
        const peach::featherstone::RigidBodyInertia6f& b,
        double tolerance
    )
    {
        EXPECT_TRUE(near(a.mass, b.mass, tolerance)) << "mass: " << a.mass << " against " << b.mass;
        expect_near(a.first_moment, b.first_moment, tolerance);
        expect_near(a.rotational, b.rotational, tolerance);
    }


    inline void expect_symmetric(
        const float (&a)[6][6]
    )
    {
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                EXPECT_EQ(a[i][j], a[j][i]) << "entry (" << i << ", " << j << ")";
            }
        }
    }

} // namespace support
