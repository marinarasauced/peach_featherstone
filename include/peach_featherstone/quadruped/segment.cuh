// =================================================================================================
// segment.cuh
//
// Date : 2026-12-25
// Created by : Marina NELSON
//
// This file contains the numbering of the bodies of the quadruped as segments, 
// and the map of a world vector to the frame of a segment.
//
// =================================================================================================

#pragma once

#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/rotation.hpp"
#include "peach_featherstone/base.cuh"
#include "peach_featherstone/quadruped/leg.cuh"


namespace peach::featherstone::quadruped {

    // The segment of a body is 0 for the base, and 1 + 3 l + k for segment k (0 hip, 1 thigh, 2 calf) of leg l.

    /// Segment number of the base.
    inline constexpr int BASE_SEGMENT = 0;

    /// Number of segments of one leg : hip, thigh, and calf.
    inline constexpr int LEG_SEGMENTS = 3;


    /**
     * @brief Returns a world vector in the frame of a body.
     *
     * @param segment Segment of the body.
     * @param transforms Joint transforms of each leg.
     * @param pose Pose of the base.
     * @param w World vector.
     *
     * @return The vector in the frame of the segment.
     */
    __host__ __device__ __forceinline__ peach::math::Vector3f to_segment(
        int segment,
        const LegTransforms (&transforms)[LEGS],
        const base::Pose& pose,
        peach::math::Vector3f w
    )
    {
        peach::math::Vector3f b = pose.orientation.to_body(w);

        if (segment == BASE_SEGMENT) { return b; }

        const LegTransforms& x = transforms[(segment - 1) / LEG_SEGMENTS];
        const int k = (segment - 1) % LEG_SEGMENTS;

        b = peach::math::to_child(x.hip.rotation, b);

        if (k >= 1) { b = peach::math::to_child(x.thigh.rotation, b); }
        if (k == 2) { b = peach::math::to_child(x.calf.rotation, b); }

        return b;
    }


} // namespace peach::featherstone::quadruped
