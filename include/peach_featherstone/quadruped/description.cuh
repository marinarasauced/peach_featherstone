// =================================================================================================
// description.cuh
//
// Date : 2026-11-19
// Created by : Marina NELSON
//
// This file contains the description of a generated model that is selected at runtime.
//
// =================================================================================================

#pragma once

#include <span>
#include <string_view>

#include "peach_featherstone/quadruped/model.cuh"
#include "peach_featherstone/quadruped/state.cuh"


namespace peach::featherstone::quadruped {

    /**
     * @brief Constants of a generated model that is selected at runtime.
     */
    struct Description {

        const char* name;
        Model (*dynamics)();
        const float* home_positions;
        const char* const (*joint_names)[3];


        /**
         * @brief Returns the robot at rest in the home pose.
         */
        RobotState home_state(
        ) const
        {
            RobotState s{};

            s.pose.position = peach::math::Vector3f::from_array(home_positions);
            s.pose.orientation = peach::math::Quaternionf{home_positions[3], home_positions[4], home_positions[5], home_positions[6]};
            home_joint_positions(home_positions, s.state.q);

            return s;
        }
    };


    /**
     * @brief Finds a model by name.
     * 
     * @param models Models.
     * @param name Model name.
     * 
     * @return The model, or null if no model has that name.
     */
    inline const Description* find_model(
        std::span<const Description> models,
        std::string_view name
    )
    {
        for (const Description& d : models) {
            if (name == d.name) {
                return &d;
            }
        }

        return nullptr;
    }

} // namespace peach::featherstone::quadruped
