// =================================================================================================
// rigid_body_inertia.cuh
//
// Date : 2026-12-19
// Created by : Marina NELSON
//
// This file contains the spatial inertia of a rigid body: mass, first moment, and rotational
// inertia about the frame origin, with the parallel-axis shift and the transform to the parent
// frame.
//
// References :
// - Featherstone, Rigid Body Dynamics Algorithms (2008), Ch. 2.
//
// =================================================================================================

#pragma once

#include <concepts>

#include "peach_math/qualifiers.hpp"
#include "peach_math/algebraic.hpp"
#include "peach_math/algebra_linear/matrix3.hpp"
#include "peach_math/algebra_linear/symmetric3.hpp"
#include "peach_math/algebra_linear/symmetric6.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/algebra_spatial/transform.hpp"


namespace peach::featherstone {

    /**
     * @brief Spatial inertia of a rigid body in the coordinates of a frame.
     *
     * @details
     * The first moment is `h = m c` for the center of mass `c`.
     * The rotational inertia is about the frame origin.
     *
     * @tparam T Scalar type (`float` or `double`).
     */
    template <typename T>
    struct RigidBodyInertia6 {

        using Scalar = T;
        static constexpr bool ALGEBRAIC = true;

        T mass;
        peach::math::Vector3<T> first_moment;
        peach::math::Symmetric3<T> rotational;

        PEACH_HD PEACH_FORCEINLINE static constexpr RigidBodyInertia6 zero() {
            return {T{0}, peach::math::Vector3<T>::zero(), peach::math::Symmetric3<T>::zero()};
        }

        PEACH_HD PEACH_FORCEINLINE peach::math::Vector3<T> com() const { return first_moment * (T{1} / mass); }

        template <typename A>
        PEACH_HD PEACH_FORCEINLINE peach::math::Force6<T> multiply_axis() const {
            return {A::symmetric_column(rotational), -A::cross_axis(first_moment)};
        }

        PEACH_HD PEACH_FORCEINLINE peach::math::Force6<T> multiply_motion(peach::math::Motion6<T> m) const {
            return {
                rotational.multiply_vector3(m.angular) + first_moment.cross(m.linear),
                m.linear * mass - first_moment.cross(m.angular)
            };
        }

        template <typename R>
        PEACH_HD PEACH_FORCEINLINE RigidBodyInertia6 to_parent(const peach::math::Transform<R>& x) const requires std::same_as<typename R::Scalar, T> {
            const T m = mass;
            const peach::math::Vector3<T> r = x.origin;
            const peach::math::Vector3<T> y = peach::math::to_parent(x.rotation, first_moment);
            const peach::math::Vector3<T> z = y + r * (static_cast<T>(0.5) * m);
            const T rz2 = T{2} * r.dot(z);
            const peach::math::Symmetric3<T> rot = peach::math::symmetric_to_parent(x.rotation, rotational);

            const peach::math::Symmetric3<T> shifted{
                rot.xx + rz2 - T{2} * r.x * z.x,
                rot.yy + rz2 - T{2} * r.y * z.y,
                rot.zz + rz2 - T{2} * r.z * z.z,
                rot.xy - (z.x * r.y + r.x * z.y),
                rot.xz - (z.x * r.z + r.x * z.z),
                rot.yz - (z.y * r.z + r.y * z.z)
            };

            return {m, y + r * m, shifted};
        }

        PEACH_HD PEACH_FORCEINLINE static RigidBodyInertia6 from_com(T mass, peach::math::Vector3<T> com, const peach::math::Symmetric3<T>& inertia_com) {
            const peach::math::Symmetric3<T> parallel{
                com.y * com.y + com.z * com.z,
                com.x * com.x + com.z * com.z,
                com.x * com.x + com.y * com.y,
                -com.x * com.y,
                -com.x * com.z,
                -com.y * com.z
            };

            return {mass, com * mass, inertia_com + parallel * mass};
        }

        PEACH_HD PEACH_FORCEINLINE peach::math::Symmetric6<T> to_symmetric6() const {
            const T z = T{0};
            const T m = mass;

            return {rotational, peach::math::Matrix3<T>::skew(first_moment), {m, m, m, z, z, z}};
        }

        PEACH_HD PEACH_FORCEINLINE friend RigidBodyInertia6 operator+(const RigidBodyInertia6& a, const RigidBodyInertia6& b) {
            return RigidBodyInertia6{a.mass + b.mass, a.first_moment + b.first_moment, a.rotational + b.rotational};
        }

        PEACH_HD PEACH_FORCEINLINE friend RigidBodyInertia6 operator*(const RigidBodyInertia6& a, T k) {
            return RigidBodyInertia6{a.mass * k, a.first_moment * k, a.rotational * k};
        }

        PEACH_HD PEACH_FORCEINLINE friend RigidBodyInertia6 operator*(T k, const RigidBodyInertia6& a) { return a * k; }

        PEACH_HD PEACH_FORCEINLINE friend RigidBodyInertia6 operator-(const RigidBodyInertia6& a) { return a * static_cast<T>(-1); }

        PEACH_HD PEACH_FORCEINLINE friend RigidBodyInertia6 operator-(const RigidBodyInertia6& a, const RigidBodyInertia6& b) { return a + -b; }

        PEACH_HD PEACH_FORCEINLINE friend RigidBodyInertia6& operator+=(RigidBodyInertia6& a, const RigidBodyInertia6& b) { return a = a + b; }

        PEACH_HD PEACH_FORCEINLINE friend RigidBodyInertia6& operator-=(RigidBodyInertia6& a, const RigidBodyInertia6& b) { return a = a + -b; }
    };


    using RigidBodyInertia6f = RigidBodyInertia6<float>;
    using RigidBodyInertia6d = RigidBodyInertia6<double>;

} // namespace peach::featherstone
