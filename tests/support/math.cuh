#pragma once

#include <cmath>

#include "peach_math/algebra_linear/matrix3.hpp"
#include "peach_math/algebra_linear/symmetric3.hpp"
#include "peach_math/algebra_linear/symmetric6.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/algebra_spatial/transform.hpp"
#include "peach_featherstone/rigid_body_inertia.cuh"


namespace support {

    inline bool near(
        double a,
        double b,
        double tolerance
    )
    {
        return std::abs(a - b) <= tolerance * (1.0 + std::abs(a) + std::abs(b));
    }


    inline double determinant(
        const peach::math::Matrix3f& a
    )
    {
        const auto& m = a.m;

        return static_cast<double>(m[0][0]) * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
             - static_cast<double>(m[0][1]) * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
             + static_cast<double>(m[0][2]) * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    }


    inline double trace(
        const peach::math::Symmetric3f& s
    )
    {
        return static_cast<double>(s.xx) + s.yy + s.zz;
    }


    /**
     * @brief Writes the product of a dense six by six matrix and a vector, summed in double.
     */
    inline void multiply_dense(
        const float (&a)[6][6],
        const float (&x)[6],
        float (&out)[6]
    )
    {
        for (int i = 0; i < 6; ++i) {
            double sum = 0.0;

            for (int j = 0; j < 6; ++j) {
                sum += static_cast<double>(a[i][j]) * x[j];
            }

            out[i] = static_cast<float>(sum);
        }
    }


    __host__ __device__ __forceinline__ void to_dense(
        const peach::math::Symmetric6f& s,
        float out[6][6]
    )
    {
        #pragma unroll
        for (int i = 0; i < 6; ++i) {

            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                out[i][j] = s.get(i, j);
            }
        }
    }


    __host__ __device__ __forceinline__ void to_dense(
        const peach::featherstone::RigidBodyInertia6f& inertia,
        float out[6][6]
    )
    {
        to_dense(inertia.to_symmetric6(), out);
    }


    template <typename R>
    __host__ __device__ __forceinline__ void to_dense(
        const peach::math::Transform<R>& x,
        float out[6][6]
    )
    {
        const peach::math::Matrix3f e = peach::math::to_matrix3(x.rotation);
        const peach::math::Matrix3f er = e.multiply_matrix3(peach::math::Matrix3f::skew(x.origin));

        #pragma unroll
        for (int i = 0; i < 6; ++i) {

            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                out[i][j] = 0.0f;
            }
        }

        #pragma unroll
        for (int i = 0; i < 3; ++i) {

            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                out[i][j] = e.m[i][j];
                out[3 + i][3 + j] = e.m[i][j];
                out[3 + i][j] = -er.m[i][j];
            }
        }
    }

} // namespace support
