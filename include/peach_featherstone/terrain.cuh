// =================================================================================================
// terrain.cuh
//
// Date : 2026-11-19
// Created by : Marina NELSON
//
// This file contains the terrain samples, the height field on a regular grid with bilinear
// interpolation, and the signed distance field of the terrain on a regular 3D grid.
//
// =================================================================================================

#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>

#include "peach_math/algebra_linear/matrix3.hpp"
#include "peach_math/algebra_linear/symmetric3.hpp"
#include "peach_math/algebra_linear/symmetric6.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/scalar.hpp"


namespace peach::featherstone {

    namespace terrain {

        /**
         * @brief Height and unit normal of the terrain at one point.
         * 
         * @details
         * The height is in the world frame in meters.
         * The unit normal points up.
         */
        struct HeightSample {

            float height;
            peach::math::Vector3f normal;
        };

        /**
         * @brief Closest point on the terrain surface to a sphere center.
         * 
         * @details
         * The point is on the terrain surface in the world frame in meters.
         * The unit normal points out of the terrain.
         * The distance is the signed distance in meters from the surface to the sphere center along the normal, negative below the surface.
         */
        struct DistanceSample {

            peach::math::Vector3f point;
            peach::math::Vector3f normal;
            float distance;
        };

        
        namespace impl {

            /**
             * @brief Returns the index of the grid cell that contains a coordinate.
             * 
             * @param coordinate Coordinate along an axis in cells, at most the number of cells.
             * 
             * @return The index of the cell that contains the coordinate, or 0 if the coordinate is not positive or not a number.
             */
            __host__ __device__ __forceinline__ std::size_t grid_index(
                float coordinate
            )
            {
                if (!(coordinate > 0.0f)) { return 0; }

                return static_cast<std::size_t>(coordinate);
            }


            /**
             * @brief Returns a height sample from a height and its slopes.
             * 
             * @param height Height in meters.
             * @param slope_x Slope of the height along x.
             * @param slope_y Slope of the height along y.
             * 
             * @return The height and its unit normal.
             */
            __host__ __device__ __forceinline__ HeightSample from_slopes(
                float height,
                float slope_x,
                float slope_y
            )
            {
                const float scale = 1.0f / sqrtf(1.0f + slope_x * slope_x + slope_y * slope_y);

                return {height, {-slope_x * scale, -slope_y * scale, scale}};
            }

        } // namespace impl


        /**
         * @brief Heights on a regular grid with bilinear interpolation.
         * 
         * @details
         * The origin is the (x, y) in the world frame of the grid point (0, 0) in meters.
         * The spacing is the distance in meters between neighboring grid points.
         * There must be at least two columns along x and two rows along y.
         * The points are stored in a single array in row order with `VALUES_PER_POINT` entries per grid point.
         * Each grid point stores one height and two slopes.
         */
        struct HeightField {

            float origin[2];
            float spacing;
            std::size_t columns;
            std::size_t rows;
            const float* points;

            /// Number of values per grid point.
            static constexpr std::size_t VALUES_PER_POINT = 3;

            /// Number of values in the points array of a grid.
            __host__ __device__ static constexpr std::size_t points_length(std::size_t columns, std::size_t rows) { return VALUES_PER_POINT * columns * rows; }


            /**
             * @brief Builds a height field from plain heights.
             * 
             * @param heights Heights in meters in row order.
             * @param columns Number of grid points along x.
             * @param rows Number of grid points along y.
             * @param spacing Distance between neighboring grid points in meters.
             * @param origin_x World frame x of the grid point (0, 0) in meters.
             * @param origin_y World frame y of the grid point (0, 0) in meters.
             * @param[out] points_out Array of points_length(columns, rows) floats.
             * 
             * @return The height field that reads points_out.
             */
            __host__ __device__ static HeightField from_heights(
                const float* heights,
                std::size_t columns,
                std::size_t rows,
                float spacing,
                float origin_x,
                float origin_y,
                float* points_out
            )
            {
                for (std::size_t row = 0; row < rows; ++row) {
                    for (std::size_t column = 0; column < columns; ++column) {
                        write_point(heights, columns, rows, spacing, column, row, points_out);
                    }
                }

                return {{origin_x, origin_y}, spacing, columns, rows, points_out};
            }


            /**
             * @brief Writes the height and the two slopes of one grid point.
             * 
             * @param heights Heights in meters in row order.
             * @param columns Number of grid points along x.
             * @param rows Number of grid points along y.
             * @param spacing Distance between neighboring grid points in meters.
             * @param column Column of the grid point.
             * @param row Row of the grid point.
             * @param[out] points_out Array of points_length(columns, rows) floats.
             */
            __host__ __device__ static void write_point(
                const float* heights,
                std::size_t columns,
                std::size_t rows,
                float spacing,
                std::size_t column,
                std::size_t row,
                float* points_out
            )
            {
                const auto at = [&](std::size_t r, std::size_t c) { return heights[r * columns + c]; };
                const std::size_t north = row + 1 < rows ? row + 1 : rows - 1;
                const std::size_t east = column + 1 < columns ? column + 1 : columns - 1;
                const std::size_t south = row > 0 ? row - 1 : 0;
                const std::size_t west = column > 0 ? column - 1 : 0;
                const std::size_t point = VALUES_PER_POINT * (row * columns + column);

                points_out[point] = at(row, column);
                points_out[point + 1] = (at(row, east) - at(row, west)) / (spacing * static_cast<float>(east - west));
                points_out[point + 2] = (at(north, column) - at(south, column)) / (spacing * static_cast<float>(north - south));
            }


            /**
             * @brief Returns the height and the unit normal of the terrain at (x, y).
             * 
             * @param x World frame x of the point.
             * @param y World frame y of the point.
             * 
             * @return The height and its unit normal.
             */
            __host__ __device__ __forceinline__ HeightSample height(
                float x,
                float y
            ) const
            {
                const float u = peach::math::clamp((x - origin[0]) / spacing, 0.0f, static_cast<float>(columns - 1));
                const float v = peach::math::clamp((y - origin[1]) / spacing, 0.0f, static_cast<float>(rows - 1));
                std::size_t column = impl::grid_index(u);
                std::size_t row = impl::grid_index(v);

                column = column < columns - 2 ? column : columns - 2;
                row = row < rows - 2 ? row : rows - 2;

                const float fx = u - static_cast<float>(column);
                const float fy = v - static_cast<float>(row);
                const float weights[4] = {(1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy};
                const std::size_t corners[4] = {row * columns + column, row * columns + column + 1, (row + 1) * columns + column, (row + 1) * columns + column + 1};
                float z = 0.0f;
                float slope_x = 0.0f;
                float slope_y = 0.0f;

                #pragma unroll
                for (int k = 0; k < 4; ++k) {

                    const std::size_t at = VALUES_PER_POINT * corners[k];
                    z += weights[k] * points[at];
                    slope_x += weights[k] * points[at + 1];
                    slope_y += weights[k] * points[at + 2];
                }

                return impl::from_slopes(z, slope_x, slope_y);
            }
        };


        /**
         * @brief Infinite planar terrain.
         * 
         * @details
         * The origin height is the height in meters at (0, 0) in the world frame.
         */
        struct HeightPlane {

            float origin_height = 0.0f;
            float slope_x = 0.0f;
            float slope_y = 0.0f;


            /**
             * @brief Returns the height and the unit normal of the terrain at (x, y).
             * 
             * @param x World frame x of the point.
             * @param y World frame y of the point.
             * 
             * @return The height and its unit normal.
             */
            __host__ __device__ __forceinline__ HeightSample height(
                float x,
                float y
            ) const
            {
                return impl::from_slopes(origin_height + slope_x * x + slope_y * y, slope_x, slope_y);
            }
        };

        /**
         * @brief Signed distance to the terrain on a regular 3D grid, with the height field of the same heights.
         * 
         * @details
         * The terrain is the solid below the heights.
         * A height difference larger than `riser` between two neighboring grid points is a vertical step at the middle of the cell, else the surface is the bilinear interpolation of the heights.
         * The distance is stored on cubic voxels of side `voxel`, from the grid point (0, 0) of the height field at height `bottom`, in layer, then row, then column order.
         * It is positive above the terrain, negative below, and clamped to plus or minus `band(radius, voxel)`, so that the voxels around a sphere in contact are not clamped.
         * The layers must cover the lowest height and the highest height plus the sphere radius.
         * Where the terrain is outside the layers, the tread keeps its height, but the steps have no faces.
         * The distance query interpolates the distance and its gradient trilinearly, so it gives the tread, the step face, or the step edge that is closest to the point.
         * The height query is the height query of the height field.
         */
        struct DistanceField {

            HeightField field;
            float bottom;
            float voxel;
            std::size_t voxels_x;
            std::size_t voxels_y;
            std::size_t layers;
            const float* distances;

            /// Largest absolute distance that is stored: the sphere radius plus the voxel diagonal.
            __host__ __device__ static float band(float radius, float voxel) { return radius + 1.7320508f * voxel; }

            /// Number of voxels along an axis of the height field with a number of grid points.
            __host__ __device__ static std::size_t voxels_along(std::size_t points, float spacing, float voxel) { return static_cast<std::size_t>(static_cast<float>(points - 1) * spacing / voxel + 0.5f) + 1; }

            /// Number of values in the distances array.
            __host__ __device__ static std::size_t distances_length(std::size_t columns, std::size_t rows, float spacing, float voxel, std::size_t layers) { return voxels_along(columns, spacing, voxel) * voxels_along(rows, spacing, voxel) * layers; }


            /**
             * @brief Builds a distance field from plain heights.
             * 
             * @param heights Heights in meters in row order.
             * @param columns Number of grid points along x.
             * @param rows Number of grid points along y.
             * @param spacing Distance between neighboring grid points in meters.
             * @param origin_x World frame x of the grid point (0, 0) in meters.
             * @param origin_y World frame y of the grid point (0, 0) in meters.
             * @param riser Smallest height difference in meters between neighboring grid points that is a vertical step.
             * @param bottom World frame z of the first layer in meters.
             * @param voxel Side of the voxels in meters, at most the spacing.
             * @param layers Number of layers, at least two.
             * @param radius Largest radius in meters of the spheres that touch the terrain.
             * @param[out] points_out Array of HeightField::points_length(columns, rows) floats.
             * @param[out] distances_out Array of distances_length(columns, rows, spacing, voxel, layers) floats.
             * 
             * @return The distance field that reads points_out and distances_out.
             */
            __host__ __device__ static DistanceField from_heights(
                const float* heights,
                std::size_t columns,
                std::size_t rows,
                float spacing,
                float origin_x,
                float origin_y,
                float riser,
                float bottom,
                float voxel,
                std::size_t layers,
                float radius,
                float* points_out,
                float* distances_out
            )
            {
                const HeightField field = HeightField::from_heights(heights, columns, rows, spacing, origin_x, origin_y, points_out);
                const std::size_t nx = voxels_along(columns, spacing, voxel);
                const std::size_t ny = voxels_along(rows, spacing, voxel);
                const float b = band(radius, voxel);

                for (std::size_t y = 0; y < ny; ++y) {
                    for (std::size_t x = 0; x < nx; ++x) {
                        column_distances(heights, columns, rows, spacing, riser, b, static_cast<float>(x) * voxel, static_cast<float>(y) * voxel, bottom, voxel, layers, distances_out + y * nx + x, nx * ny);
                    }
                }

                return {field, bottom, voxel, nx, ny, layers, distances_out};
            }


            /**
             * @brief Returns the signed distance from a point to the terrain, clamped to the band.
             * 
             * @param heights Heights in meters in row order.
             * @param columns Number of grid points along x.
             * @param rows Number of grid points along y.
             * @param spacing Distance between neighboring grid points in meters.
             * @param riser Smallest height difference in meters between neighboring grid points that is a vertical step.
             * @param b Largest absolute distance in meters.
             * @param p Point with x and y relative to the grid point (0, 0) in meters, and z in the world frame.
             * 
             * @return The signed distance in meters.
             */
            __host__ __device__ static float signed_distance(
                const float* heights,
                std::size_t columns,
                std::size_t rows,
                float spacing,
                float riser,
                float b,
                peach::math::Vector3f p
            )
            {
                float out;
                column_distances(heights, columns, rows, spacing, riser, b, p.x, p.y, p.z, 0.0f, 1, &out, 0);

                return out;
            }


            /**
             * @brief Writes the signed distances to the terrain at the layers of one vertical column of voxels, clamped to the band.
             * 
             * @details
             * The distance is the smallest of the distance to the tread along its normal and the distances to the walls within the band.
             * The tread distance is exact on planes and approximate on curved bilinear treads.
             * Each jump of the tread is a vertical wall: a step at the middle of a cell, and a border between a cell with a step and a cell without one.
             * Each wall is taken in two halves along the cell, because a cell with steps along x and along y has a different tread in each quarter.
             * The walls do not depend on the height, so they are found once for the column.
             * If the tread is above the top layer or below the bottom layer, the two layers nearest to it hold the unclamped distance to the tread, because the query extrapolates from them.
             * 
             * @param heights Heights in meters in row order.
             * @param columns Number of grid points along x.
             * @param rows Number of grid points along y.
             * @param spacing Distance between neighboring grid points in meters.
             * @param riser Smallest height difference in meters between neighboring grid points that is a vertical step.
             * @param b Largest absolute distance in meters.
             * @param x Column x relative to the grid point (0, 0) in meters.
             * @param y Column y relative to the grid point (0, 0) in meters.
             * @param bottom World frame z of the first layer in meters.
             * @param voxel Distance between neighboring layers in meters.
             * @param layers Number of layers.
             * @param[out] out First distance of the column.
             * @param stride Stride in floats between neighboring layers in out.
             */
            __host__ __device__ static void column_distances(
                const float* heights,
                std::size_t columns,
                std::size_t rows,
                float spacing,
                float riser,
                float b,
                float x,
                float y,
                float bottom,
                float voxel,
                std::size_t layers,
                float* out,
                std::size_t stride
            )
            {
                const Tread t = tread(heights, columns, rows, spacing, riser, x, y);
                const float scale = 1.0f / sqrtf(1.0f + t.slope_x * t.slope_x + t.slope_y * t.slope_y);
                const int last_column = static_cast<int>(columns) - 2;
                const int last_row = static_cast<int>(rows) - 2;
                const int raw_first_x = static_cast<int>(floorf((x - b) / spacing - 0.5f));
                const int raw_last_x = static_cast<int>(floorf((x + b) / spacing - 0.5f)) + 1;
                const int raw_first_y = static_cast<int>(floorf((y - b) / spacing - 0.5f));
                const int raw_last_y = static_cast<int>(floorf((y + b) / spacing - 0.5f)) + 1;
                const int first_x = raw_first_x > 0 ? raw_first_x : 0;
                const int last_x = raw_last_x < last_column ? raw_last_x : last_column;
                const int first_y = raw_first_y > 0 ? raw_first_y : 0;
                const int last_y = raw_last_y < last_row ? raw_last_y : last_row;

                Wall walls[MAX_WALLS];
                int count = 0;

                const auto add = [&](float d, float along, float before, float after) {
                    const float horizontal = d * d + along * along;

                    if (!(fabsf(after - before) > 0.0f) || !(horizontal < b * b)) { return; }

                    const Wall w{horizontal, fmaxf(before, after), fminf(before, after), d > 0.0f ? after > before : before > after};

                    if (count < MAX_WALLS) { walls[count++] = w; return; }

                    int far = 0;
                    for (int k = 1; k < MAX_WALLS; ++k) { if (walls[k].horizontal > walls[far].horizontal) { far = k; } }
                    if (horizontal < walls[far].horizontal) { walls[far] = w; }
                };

                for (int row = first_y; row <= last_y; ++row) {
                    for (int column = first_x; column <= last_x; ++column) {

                        const float x0 = static_cast<float>(column) * spacing;
                        const float y0 = static_cast<float>(row) * spacing;
                        const Steps steps = cell_steps(heights, columns, riser, column, row);

                        for (int half = 0; half < 2; ++half) {

                            const float low_end = 0.5f * static_cast<float>(half);
                            // Stay below 0.5 so cell_tread stays on the first side of a step.
                            const float high_end = half == 0 ? 0.4999f : 1.0f;
                            const float fy = peach::math::clamp((y - y0) / spacing, low_end, high_end);
                            const float fx = peach::math::clamp((x - x0) / spacing, low_end, high_end);
                            const float along_x = y - (y0 + fy * spacing);
                            const float along_y = x - (x0 + fx * spacing);

                            if (steps.x) { add(x - (x0 + 0.5f * spacing), along_x, cell_tread(heights, columns, riser, column, row, 0.25f, fy), cell_tread(heights, columns, riser, column, row, 0.75f, fy)); }
                            if (steps.y) { add(y - (y0 + 0.5f * spacing), along_y, cell_tread(heights, columns, riser, column, row, fx, 0.25f), cell_tread(heights, columns, riser, column, row, fx, 0.75f)); }

                            if (column > 0) { add(x - x0, along_x, cell_tread(heights, columns, riser, column - 1, row, 1.0f, fy), cell_tread(heights, columns, riser, column, row, 0.0f, fy)); }
                            if (row > 0) { add(y - y0, along_y, cell_tread(heights, columns, riser, column, row - 1, fx, 1.0f), cell_tread(heights, columns, riser, column, row, fx, 0.0f)); }
                        }
                    }
                }

                const bool over = layers > 1 && t.height > bottom + static_cast<float>(layers - 1) * voxel;
                const bool under = layers > 1 && t.height < bottom;

                for (std::size_t layer = 0; layer < layers; ++layer) {

                    const float z = bottom + static_cast<float>(layer) * voxel;

                    if ((over && layer + 2 >= layers) || (under && layer < 2)) {
                        out[layer * stride] = (z - t.height) * scale;
                        continue;
                    }

                    const bool above = z >= t.height;
                    float best = fminf(fabsf(z - t.height) * scale, b);

                    for (int k = 0; k < count; ++k) {
                        const Wall& w = walls[k];

                        // Above the tread, only rising walls matter; below it, only dropping walls.
                        if (above != w.on_high) {
                            const float dz = above ? fmaxf(z - w.top, 0.0f) : fmaxf(w.low - z, 0.0f);
                            best = fminf(best, sqrtf(w.horizontal + dz * dz));
                        }
                    }

                    out[layer * stride] = above ? best : -best;
                }
            }


            /**
             * @brief Returns the height and the unit normal of the terrain at (x, y).
             * 
             * @param x World frame x of the point.
             * @param y World frame y of the point.
             * 
             * @return The height and its unit normal.
             */
            __host__ __device__ __forceinline__ HeightSample height(
                float x,
                float y
            ) const
            {
                return field.height(x, y);
            }


            /**
             * @brief Returns the signed distance from a point to the terrain, with the closest point of the terrain surface and its unit normal.
             * 
             * @details
             * Above the top layer, the distance grows with the height above the top layer. Below the bottom layer, it decreases.
             * 
             * @param center Point in the world frame, for example a sphere center.
             * 
             * @return The distance, the closest point, and the normal along the gradient of the distance.
             */
            __host__ __device__ __forceinline__ DistanceSample distance(
                peach::math::Vector3f center
            ) const
            {
                const float top = static_cast<float>(layers - 1);
                const float u = peach::math::clamp((center.x - field.origin[0]) / voxel, 0.0f, static_cast<float>(voxels_x - 1));
                const float v = peach::math::clamp((center.y - field.origin[1]) / voxel, 0.0f, static_cast<float>(voxels_y - 1));
                const float w_free = (center.z - bottom) / voxel;
                const float w = peach::math::clamp(w_free, 0.0f, top);
                std::size_t x = impl::grid_index(u);
                std::size_t y = impl::grid_index(v);
                std::size_t z = impl::grid_index(w);

                x = x < voxels_x - 2 ? x : voxels_x - 2;
                y = y < voxels_y - 2 ? y : voxels_y - 2;
                z = z < layers - 2 ? z : layers - 2;

                const float fx = u - static_cast<float>(x);
                const float fy = v - static_cast<float>(y);
                const float fz = w - static_cast<float>(z);
                const std::size_t at = (z * voxels_y + y) * voxels_x + x;
                const std::size_t row = voxels_x;
                const std::size_t up = voxels_y * voxels_x;
                const float d000 = distances[at];
                const float d100 = distances[at + 1];
                const float d010 = distances[at + row];
                const float d110 = distances[at + row + 1];
                const float d001 = distances[at + up];
                const float d101 = distances[at + up + 1];
                const float d011 = distances[at + up + row];
                const float d111 = distances[at + up + row + 1];

                const float x00 = d000 + fx * (d100 - d000);
                const float x10 = d010 + fx * (d110 - d010);
                const float x01 = d001 + fx * (d101 - d001);
                const float x11 = d011 + fx * (d111 - d011);
                const float y0 = x00 + fy * (x10 - x00);
                const float y1 = x01 + fy * (x11 - x01);
                const float distance = y0 + fz * (y1 - y0) + (w_free - w) * voxel;

                const float gx = ((d100 - d000) * (1.0f - fy) + (d110 - d010) * fy) * (1.0f - fz) + ((d101 - d001) * (1.0f - fy) + (d111 - d011) * fy) * fz;
                const float gy = (x10 - x00) * (1.0f - fz) + (x11 - x01) * fz;
                const float gz = y1 - y0;
                const peach::math::Vector3f gradient{gx, gy, gz};
                const float norm = sqrtf(gradient.norm_squared());
                const peach::math::Vector3f normal = norm > 1.0e-9f ? gradient * (1.0f / norm) : peach::math::Vector3f{0.0f, 0.0f, 1.0f};

                return {center - normal * distance, normal, distance};
            }

        private:

            /// Largest number of walls near one column of voxels; the farthest walls are dropped past it.
            static constexpr int MAX_WALLS = 32;


            /// Vertical wall near a column of voxels: squared horizontal distance, top and bottom heights, and whether the high side is on the side of the column.
            struct Wall {

                float horizontal;
                float top;
                float low;
                bool on_high;
            };


            /// Tread height and slopes at a point.
            struct Tread {

                float height;
                float slope_x;
                float slope_y;
            };


            /// Whether a cell has a step along x and along y.
            struct Steps {

                bool x;
                bool y;
            };


            /// Steps of one cell: a height difference larger than the riser between two neighboring grid points.
            __host__ __device__ static Steps cell_steps(
                const float* heights,
                std::size_t columns,
                float riser,
                int column,
                int row
            )
            {
                const std::size_t at = static_cast<std::size_t>(row) * columns + static_cast<std::size_t>(column);
                const float h0 = heights[at];
                const float h1 = heights[at + 1];
                const float h2 = heights[at + columns];
                const float h3 = heights[at + columns + 1];

                return {fabsf(h1 - h0) > riser || fabsf(h3 - h2) > riser, fabsf(h2 - h0) > riser || fabsf(h3 - h1) > riser};
            }


            /// Tread height at (fx, fy) in [0, 1] in one cell: bilinear, but flat on each side of a step in a cell with a step.
            __host__ __device__ static float cell_tread(
                const float* heights,
                std::size_t columns,
                float riser,
                int column,
                int row,
                float fx,
                float fy
            )
            {
                const std::size_t at = static_cast<std::size_t>(row) * columns + static_cast<std::size_t>(column);
                const float h0 = heights[at];
                const float h1 = heights[at + 1];
                const float h2 = heights[at + columns];
                const float h3 = heights[at + columns + 1];
                const Steps steps = cell_steps(heights, columns, riser, column, row);
                const float gx = steps.x ? (fx < 0.5f ? 0.0f : 1.0f) : fx;
                const float gy = steps.y ? (fy < 0.5f ? 0.0f : 1.0f) : fy;

                return (1.0f - gx) * (1.0f - gy) * h0 + gx * (1.0f - gy) * h1 + (1.0f - gx) * gy * h2 + gx * gy * h3;
            }


            /// Tread at a point relative to the grid point (0, 0): bilinear, but flat on each side of a step in a cell with a step.
            __host__ __device__ static Tread tread(
                const float* heights,
                std::size_t columns,
                std::size_t rows,
                float spacing,
                float riser,
                float x,
                float y
            )
            {
                const float u = peach::math::clamp(x / spacing, 0.0f, static_cast<float>(columns - 1));
                const float v = peach::math::clamp(y / spacing, 0.0f, static_cast<float>(rows - 1));
                std::size_t column = impl::grid_index(u);
                std::size_t row = impl::grid_index(v);

                column = column < columns - 2 ? column : columns - 2;
                row = row < rows - 2 ? row : rows - 2;

                const float h0 = heights[row * columns + column];
                const float h1 = heights[row * columns + column + 1];
                const float h2 = heights[(row + 1) * columns + column];
                const float h3 = heights[(row + 1) * columns + column + 1];
                const float fx = u - static_cast<float>(column);
                const float fy = v - static_cast<float>(row);
                const Steps steps = cell_steps(heights, columns, riser, static_cast<int>(column), static_cast<int>(row));
                const float gx = steps.x ? (fx < 0.5f ? 0.0f : 1.0f) : fx;
                const float gy = steps.y ? (fy < 0.5f ? 0.0f : 1.0f) : fy;

                return {
                    (1.0f - gx) * (1.0f - gy) * h0 + gx * (1.0f - gy) * h1 + (1.0f - gx) * gy * h2 + gx * gy * h3,
                    steps.x ? 0.0f : ((1.0f - gy) * (h1 - h0) + gy * (h3 - h2)) / spacing,
                    steps.y ? 0.0f : ((1.0f - gx) * (h2 - h0) + gx * (h3 - h1)) / spacing
                };
            }
        };


#ifdef __CUDACC__
        namespace impl {

            /**
             * @brief Builds the height field points and the distances of a distance field on the device, one thread per grid point and per column of voxels.
             */
            static __global__ void build_distance_field(
                const float* heights,
                std::size_t columns,
                std::size_t rows,
                float spacing,
                float riser,
                float bottom,
                float voxel,
                std::size_t voxels_x,
                std::size_t voxels_y,
                std::size_t layers,
                float band,
                float* points_out,
                float* distances_out
            )
            {
                const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

                if (i < columns * rows) {
                    HeightField::write_point(heights, columns, rows, spacing, i % columns, i / columns, points_out);
                }

                if (i < voxels_x * voxels_y) {
                    const std::size_t x = i % voxels_x;
                    const std::size_t y = i / voxels_x;
                    DistanceField::column_distances(heights, columns, rows, spacing, riser, band, static_cast<float>(x) * voxel, static_cast<float>(y) * voxel, bottom, voxel, layers, distances_out + i, voxels_x * voxels_y);
                }
            }

        } // namespace impl


        /**
         * @brief Builds a distance field on the device from plain heights, without waiting for the result.
         * 
         * @details
         * All arrays are in device memory. The result is ready when the work on the stream ends.
         * The arguments are those of DistanceField::from_heights.
         * 
         * @param stream CUDA stream of the build.
         * 
         * @return The distance field that reads points_out and distances_out.
         */
        inline DistanceField build_on_device(
            const float* heights,
            std::size_t columns,
            std::size_t rows,
            float spacing,
            float origin_x,
            float origin_y,
            float riser,
            float bottom,
            float voxel,
            std::size_t layers,
            float radius,
            float* points_out,
            float* distances_out,
            cudaStream_t stream = 0
        )
        {
            constexpr unsigned int BLOCK = 64;
            const std::size_t voxels_x = DistanceField::voxels_along(columns, spacing, voxel);
            const std::size_t voxels_y = DistanceField::voxels_along(rows, spacing, voxel);
            const std::size_t threads = voxels_x * voxels_y > columns * rows ? voxels_x * voxels_y : columns * rows;
            const unsigned int blocks = static_cast<unsigned int>((threads + BLOCK - 1) / BLOCK);

            impl::build_distance_field<<<blocks, BLOCK, 0, stream>>>(heights, columns, rows, spacing, riser, bottom, voxel, voxels_x, voxels_y, layers, DistanceField::band(radius, voxel), points_out, distances_out);

            return {{{origin_x, origin_y}, spacing, columns, rows, points_out}, bottom, voxel, voxels_x, voxels_y, layers, distances_out};
        }
#endif

    } // namespace terrain


    /**
     * @brief Requirements on the terrain.
     * 
     * @details
     * The terrain must give both the height and unit normal at every point (x, y).
     * 
     * @tparam T Type to check.
     */
    template <typename T>
    concept HeightTerrainModel = 
        requires(
            const T& terrain,
            float x,
            float y
        )
        {
            { terrain.height(x, y) } -> std::same_as<terrain::HeightSample>;
        };


    /**
     * @brief Requirements on a terrain that also gives the signed distance and the closest point of its surface from any point.
     * 
     * @tparam T Type to check.
     */
    template <typename T>
    concept DistanceTerrainModel = 
        HeightTerrainModel<T> &&
        requires(
            const T& terrain,
            peach::math::Vector3f center
        )
        {
            { terrain.distance(center) } -> std::same_as<terrain::DistanceSample>;
        };


    static_assert(HeightTerrainModel<terrain::HeightField> && HeightTerrainModel<terrain::HeightPlane> && DistanceTerrainModel<terrain::DistanceField>);
    static_assert(!DistanceTerrainModel<terrain::HeightField> && !DistanceTerrainModel<terrain::HeightPlane>);

} // namespace peach::featherstone
