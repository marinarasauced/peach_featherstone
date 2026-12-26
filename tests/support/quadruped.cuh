#pragma once

#include <cmath>
#include <utility>
#include <vector>

#include "peach_math/quaternion.hpp"
#include "peach_featherstone/contact/huntcrossley.cuh"
#include "peach_featherstone/quadruped.cuh"
#include "peach_featherstone/quadruped/models/unitree_go2.cuh"
#include "support/generator.cuh"
#include "support/math.cuh"


namespace support {

    /**
     * @brief Generates a state near a home pose.
     * 
     * @param g Generator.
     * @param home Joint angles of the home pose in radians.
     * @param angle Largest deviation of a joint angle from the home pose in radians.
     * @param rate Largest joint rate and base velocity component.
     */
    inline peach::featherstone::quadruped::State random_state_around(
        Generator& g,
        const float (&home)[peach::featherstone::quadruped::LEGS][3],
        float angle,
        float rate
    )
    {
        namespace quadruped = peach::featherstone::quadruped;

        quadruped::State s{};

        s.base_velocity = {g.vector3(rate), g.vector3(rate)};

        for (int l = 0; l < quadruped::LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                s.q[l][j] = home[l][j] + g.scalar(angle);
                s.qd[l][j] = g.scalar(rate);
            }
        }

        return s;
    }


    /**
     * @brief Generates a state near the home pose of the Go2.
     */
    inline peach::featherstone::quadruped::State random_state(
        Generator& g,
        float angle,
        float rate
    )
    {
        float home[peach::featherstone::quadruped::LEGS][3];

        peach::featherstone::quadruped::unitree_go2::home_joint_positions(home);

        return random_state_around(g, home, angle, rate);
    }


    /**
     * @brief Generates a robot state near the home pose of the Go2, with the base at a height and nearly upright.
     */
    inline peach::featherstone::quadruped::RobotState random_robot_state(
        Generator& g,
        float angle,
        float rate,
        float height
    )
    {
        peach::featherstone::quadruped::RobotState s{};

        s.state = random_state(g, angle, rate);
        s.pose.position = {g.scalar(1.0f), g.scalar(1.0f), height};
        s.pose.orientation = peach::math::Quaternionf{1.0f, g.scalar(0.1f), g.scalar(0.1f), g.scalar(0.1f)}.normalized();

        return s;
    }


    /**
     * @brief Generates a command near the home pose of the Go2.
     */
    inline peach::featherstone::quadruped::Command random_command(
        Generator& g,
        float angle = 0.4f
    )
    {
        namespace quadruped = peach::featherstone::quadruped;

        float home[quadruped::LEGS][3];
        quadruped::Command c{};

        quadruped::unitree_go2::home_joint_positions(home);

        for (int l = 0; l < quadruped::LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                c.joint[3 * l + j].q_des = home[l][j] + g.scalar(angle);
                c.joint[3 * l + j].qd_des = g.scalar(1.0f);
                c.joint[3 * l + j].kp = 60.0f;
                c.joint[3 * l + j].kd = 5.0f;
                c.joint[3 * l + j].tau_ff = g.scalar(2.0f);
            }
        }

        return c;
    }


    /**
     * @brief Command that holds a home pose.
     * 
     * @param home Joint angles of the home pose in radians.
     * @param kp Position gain.
     * @param kd Velocity gain.
     */
    inline peach::featherstone::quadruped::Command hold_home(
        const float (&home)[peach::featherstone::quadruped::LEGS][3],
        float kp,
        float kd
    )
    {
        namespace quadruped = peach::featherstone::quadruped;

        quadruped::Command c{};

        for (int l = 0; l < quadruped::LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                c.joint[3 * l + j].q_des = home[l][j];
                c.joint[3 * l + j].kp = kp;
                c.joint[3 * l + j].kd = kd;
            }
        }

        return c;
    }


    /**
     * @brief Command that holds the home pose of the Go2.
     */
    inline peach::featherstone::quadruped::Command hold_home(
        float kp,
        float kd
    )
    {
        float home[peach::featherstone::quadruped::LEGS][3];

        peach::featherstone::quadruped::unitree_go2::home_joint_positions(home);

        return hold_home(home, kp, kd);
    }


    /**
     * @brief Foot point of a leg in the base frame at joint positions.
     */
    inline peach::math::Vector3f foot_point(
        const peach::featherstone::quadruped::Leg& leg,
        const float (&q)[3]
    )
    {
        const peach::featherstone::quadruped::LegTransforms x = peach::featherstone::quadruped::LegTransforms::from_positions(leg, q);
        peach::math::Vector3f columns[3];

        return peach::featherstone::quadruped::foot_jacobian(leg, x, columns);
    }


    /**
     * @brief Base height at which the feet of a home pose rest on the ground with the static penetration of a quarter of the weight.
     * 
     * @param model Dynamics model.
     * @param home Joint angles of the home pose in radians.
     * @param total_mass Mass of the robot in kilograms.
     * @param contact Contact model.
     */
    template <peach::featherstone::quadruped::StepOptions Options>
    inline float standing_height(
        const peach::featherstone::quadruped::BasicModel<Options>& model,
        const float (&home)[peach::featherstone::quadruped::LEGS][3],
        float total_mass,
        const peach::featherstone::contact::HuntCrossley& contact
    )
    {
        namespace quadruped = peach::featherstone::quadruped;

        float low = 1e9f;

        for (int l = 0; l < quadruped::LEGS; ++l) {
            low = std::fmin(low, foot_point(model.bodies.legs[l], home[l]).z);
        }

        const float quarter = total_mass * 9.81f / quadruped::LEGS;
        const float delta = std::pow(quarter / contact.stiffness, 2.0f / 3.0f);

        return -low + model.foot_radius - delta;
    }


    /**
     * @brief Robot state at rest in a home pose, upright at the standing height.
     */
    template <peach::featherstone::quadruped::StepOptions Options>
    inline peach::featherstone::quadruped::RobotState standing(
        const peach::featherstone::quadruped::BasicModel<Options>& model,
        const float (&home)[peach::featherstone::quadruped::LEGS][3],
        float total_mass,
        const peach::featherstone::contact::HuntCrossley& contact
    )
    {
        peach::featherstone::quadruped::RobotState s{};

        for (int l = 0; l < peach::featherstone::quadruped::LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                s.state.q[l][j] = home[l][j];
            }
        }

        s.pose.position = {0.0f, 0.0f, standing_height(model, home, total_mass, contact)};
        s.pose.orientation = peach::math::Quaternionf::identity();

        return s;
    }


    /**
     * @brief Go2 state at rest in its home pose, with the default contact model.
     */
    template <peach::featherstone::quadruped::StepOptions Options>
    inline peach::featherstone::quadruped::RobotState standing(
        const peach::featherstone::quadruped::BasicModel<Options>& model
    )
    {
        float home[peach::featherstone::quadruped::LEGS][3];

        peach::featherstone::quadruped::unitree_go2::home_joint_positions(home);

        return standing(model, home, peach::featherstone::quadruped::unitree_go2::TOTAL_MASS, peach::featherstone::contact::HuntCrossley{});
    }


    /**
     * @brief Generates a generalized force with each component in [-5, 5].
     */
    inline peach::featherstone::quadruped::GeneralizedForce random_generalized_force(
        Generator& g
    )
    {
        namespace quadruped = peach::featherstone::quadruped;

        quadruped::GeneralizedForce f{};

        f.base_force = {g.vector3(5.0f), g.vector3(5.0f)};

        for (int l = 0; l < quadruped::LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                f.tau[l][j] = g.scalar(5.0f);
            }
        }

        return f;
    }


    /**
     * @brief Solves a dense system by Gaussian elimination with partial pivoting in double.
     */
    inline std::vector<double> solve_dense(
        const float (&m)[peach::featherstone::quadruped::NV][peach::featherstone::quadruped::NV],
        const std::vector<double>& b
    )
    {
        const int n = peach::featherstone::quadruped::NV;
        std::vector<std::vector<double>> a(n, std::vector<double>(n + 1));

        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                a[i][j] = m[i][j];
            }

            a[i][n] = b[i];
        }

        for (int c = 0; c < n; ++c) {
            int pivot = c;

            for (int r = c + 1; r < n; ++r) {
                if (std::abs(a[r][c]) > std::abs(a[pivot][c])) { pivot = r; }
            }

            std::swap(a[c], a[pivot]);

            for (int r = c + 1; r < n; ++r) {
                const double k = a[r][c] / a[c][c];

                for (int j = c; j <= n; ++j) {
                    a[r][j] -= k * a[c][j];
                }
            }
        }

        std::vector<double> x(n);

        for (int i = n - 1; i >= 0; --i) {
            double sum = a[i][n];

            for (int j = i + 1; j < n; ++j) {
                sum -= a[i][j] * x[j];
            }

            x[i] = sum / a[i][i];
        }

        return x;
    }


    /**
     * @brief Generalized acceleration with one unit component and the others zero.
     * 
     * @param j Index of the unit component in the layout of `GeneralizedAcceleration::to_array`.
     */
    inline peach::featherstone::quadruped::GeneralizedAcceleration unit_acceleration(
        int j
    )
    {
        float values[peach::featherstone::quadruped::NV] = {};

        values[j] = 1.0f;

        return peach::featherstone::quadruped::GeneralizedAcceleration::from_array(values);
    }


    /**
     * @brief Writes the dense mass matrix.
     */
    inline void to_dense(
        const peach::featherstone::quadruped::MassMatrix& mass,
        float out[peach::featherstone::quadruped::NV][peach::featherstone::quadruped::NV]
    )
    {
        namespace quadruped = peach::featherstone::quadruped;

        for (int i = 0; i < quadruped::NV; ++i) {
            for (int j = 0; j < quadruped::NV; ++j) {
                out[i][j] = 0.0f;
            }
        }

        float ic[6][6];

        to_dense(mass.base, ic);

        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                out[i][j] = ic[i][j];
            }
        }

        for (int l = 0; l < quadruped::LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                const int c = 6 + 3 * l + j;
                float column[6];

                mass.coupling[l][j].to_array(column);

                for (int i = 0; i < 6; ++i) {
                    out[i][c] = column[i];
                    out[c][i] = column[i];
                }

                for (int k = 0; k < 3; ++k) {
                    out[6 + 3 * l + k][c] = mass.legs[l].get(k, j);
                }
            }
        }
    }

} // namespace support
