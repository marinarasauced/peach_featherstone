// =================================================================================================
// terrain.cuh
//
// Date : 2026-12-24
// Created by : Marina NELSON
//
// This file contains the reverse-mode adjoint of the distance sample of a distance field.
//
// =================================================================================================

#pragma once

#include <cstddef>

#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/scalar.hpp"
#include "peach_featherstone/terrain.cuh"


namespace peach::featherstone::terrain::adjoint {

    /**
     * @brief Adds the gradients of the distance sample of a distance field on the sphere center.
     * 
     * @details
     * Clamped x and y have no gradient; clamped z has slope one on the distance.
     * The normal has no gradient when the field slope norm is at most `1e-9`.
     * 
     * @param field Distance field.
     * @param center Sphere center in the world frame.
     * @param sample_gradient Gradients on the closest point, the normal, and the distance.
     * @param[out] center_gradient_out Gradient on the sphere center.
     * 
     * @return The distance sample of the forward pass.
     */
    __host__ __device__ __forceinline__ DistanceSample distance(
        const DistanceField& field,
        peach::math::Vector3f center,
        const DistanceSample& sample_gradient,
        peach::math::Vector3f& center_gradient_out
    )
    {
        const float top = static_cast<float>(field.layers - 1);
        const float u_free = (center.x - field.field.origin[0]) / field.voxel;
        const float v_free = (center.y - field.field.origin[1]) / field.voxel;
        const float w_free = (center.z - field.bottom) / field.voxel;
        const float u = peach::math::clamp(u_free, 0.0f, static_cast<float>(field.voxels_x - 1));
        const float v = peach::math::clamp(v_free, 0.0f, static_cast<float>(field.voxels_y - 1));
        const float w = peach::math::clamp(w_free, 0.0f, top);
        std::size_t x = impl::grid_index(u);
        std::size_t y = impl::grid_index(v);
        std::size_t z = impl::grid_index(w);

        x = x < field.voxels_x - 2 ? x : field.voxels_x - 2;
        y = y < field.voxels_y - 2 ? y : field.voxels_y - 2;
        z = z < field.layers - 2 ? z : field.layers - 2;

        const float fx = u - static_cast<float>(x);
        const float fy = v - static_cast<float>(y);
        const float fz = w - static_cast<float>(z);
        const std::size_t at = (z * field.voxels_y + y) * field.voxels_x + x;
        const std::size_t row = field.voxels_x;
        const std::size_t up = field.voxels_y * field.voxels_x;
        const float* d = field.distances;
        const float d000 = d[at];
        const float d100 = d[at + 1];
        const float d010 = d[at + row];
        const float d110 = d[at + row + 1];
        const float d001 = d[at + up];
        const float d101 = d[at + up + 1];
        const float d011 = d[at + up + row];
        const float d111 = d[at + up + row + 1];
        const float x00 = d000 + fx * (d100 - d000);
        const float x10 = d010 + fx * (d110 - d010);
        const float x01 = d001 + fx * (d101 - d001);
        const float x11 = d011 + fx * (d111 - d011);
        const float y0 = x00 + fy * (x10 - x00);
        const float y1 = x01 + fy * (x11 - x01);
        const float distance = y0 + fz * (y1 - y0) + (w_free - w) * field.voxel;
        const float gx = ((d100 - d000) * (1.0f - fy) + (d110 - d010) * fy) * (1.0f - fz) + ((d101 - d001) * (1.0f - fy) + (d111 - d011) * fy) * fz;
        const float gy = (x10 - x00) * (1.0f - fz) + (x11 - x01) * fz;
        const float gz = y1 - y0;
        const peach::math::Vector3f slope{gx, gy, gz};
        const float norm = sqrtf(slope.norm_squared());
        const bool has_normal = norm > 1.0e-9f;
        const peach::math::Vector3f normal = has_normal ? slope * (1.0f / norm) : peach::math::Vector3f{0.0f, 0.0f, 1.0f};

        const float distance_gradient = sample_gradient.distance - normal.dot(sample_gradient.point);
        const peach::math::Vector3f normal_gradient = sample_gradient.normal - sample_gradient.point * distance;
        peach::math::Vector3f fraction_gradient{gx * distance_gradient, gy * distance_gradient, gz * distance_gradient};

        if (has_normal) {
            const peach::math::Vector3f slope_gradient = (normal_gradient - normal * normal.dot(normal_gradient)) * (1.0f / norm);
            const float hxy = ((d110 - d010) - (d100 - d000)) * (1.0f - fz) + ((d111 - d011) - (d101 - d001)) * fz;
            const float hxz = ((d101 - d001) * (1.0f - fy) + (d111 - d011) * fy) - ((d100 - d000) * (1.0f - fy) + (d110 - d010) * fy);
            const float hyz = (x11 - x01) - (x10 - x00);

            fraction_gradient += peach::math::Vector3f{hxy * slope_gradient.y + hxz * slope_gradient.z, hxy * slope_gradient.x + hyz * slope_gradient.z, hxz * slope_gradient.x + hyz * slope_gradient.y};
        }

        const float inverse_voxel = 1.0f / field.voxel;
        const bool inside_u = u_free > 0.0f && u_free < static_cast<float>(field.voxels_x - 1);
        const bool inside_v = v_free > 0.0f && v_free < static_cast<float>(field.voxels_y - 1);
        const bool inside_w = w_free > 0.0f && w_free < top;

        center_gradient_out += sample_gradient.point;
        center_gradient_out.x += inside_u ? fraction_gradient.x * inverse_voxel : 0.0f;
        center_gradient_out.y += inside_v ? fraction_gradient.y * inverse_voxel : 0.0f;
        center_gradient_out.z += inside_w ? fraction_gradient.z * inverse_voxel : distance_gradient;

        return {center - normal * distance, normal, distance};
    }

} // namespace peach::featherstone::terrain::adjoint
