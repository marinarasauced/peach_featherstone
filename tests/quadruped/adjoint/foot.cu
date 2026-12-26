
#include <gtest/gtest.h>

#include <cmath>

#include "peach_featherstone/quadruped.cuh"
#include "peach_featherstone/quadruped/models/unitree_go2.cuh"
#include "support/generator.cuh"


namespace {

namespace base = peach::featherstone::base;
namespace quadruped = peach::featherstone::quadruped;
namespace go2 = quadruped::unitree_go2;

using quadruped::LEGS;

constexpr int TRIALS = 10;
constexpr int FOOT_INPUTS = 19;
constexpr int CALF_INPUTS = 13;
constexpr float STEP = 1e-3f;


/// Returns the pose of seven floats : position, orientation (w, x, y, z).
base::Pose pose(
    const float* v
)
{
    return {{v[0], v[1], v[2]}, {v[3], v[4], v[5], v[6]}};
}


/// Returns u^T of the foot point and velocity, from 19 floats : pose 7, base velocity 6, q 3, qd 3.
double foot_objective(
    int l,
    const float* v,
    const float* u
)
{
    const quadruped::Leg& leg = go2::BODIES.legs[l];
    const quadruped::LegTransforms x = quadruped::LegTransforms::from_positions(leg, v + 13);
    const peach::math::Motion6f velocity{{v[7], v[8], v[9]}, {v[10], v[11], v[12]}};
    const quadruped::Foot f = quadruped::Foot::from_leg(leg, x, pose(v), velocity, v + 16);

    return static_cast<double>(f.position.dot({u[0], u[1], u[2]})) + f.velocity.dot({u[3], u[4], u[5]});
}


/// Returns u^T of the spatial force on the calf, from 13 floats : orientation 4, q 3, offset 3, force 3.
double calf_objective(
    int l,
    const float* v,
    const float* u
)
{
    const quadruped::Leg& leg = go2::BODIES.legs[l];
    const quadruped::LegTransforms x = quadruped::LegTransforms::from_positions(leg, v + 4);
    const base::Pose p{{0.0f, 0.0f, 0.0f}, {v[0], v[1], v[2], v[3]}};
    const peach::math::Force6f f = quadruped::calf_force(leg, x, p, {v[7], v[8], v[9]}, {v[10], v[11], v[12]});

    return static_cast<double>(f.angular.dot({u[0], u[1], u[2]})) + f.linear.dot({u[3], u[4], u[5]});
}


/// Returns the central difference of an objective along one input.
template <typename F>
double central_difference(
    F objective,
    const float* v,
    int count,
    int i
)
{
    float plus[FOOT_INPUTS];
    float minus[FOOT_INPUTS];

    for (int k = 0; k < count; ++k) {
        plus[k] = v[k];
        minus[k] = v[k];
    }

    plus[i] += STEP;
    minus[i] -= STEP;

    return (objective(plus) - objective(minus)) / (2.0 * STEP);
}

} // namespace


TEST(FootAdjoint, FootPointAndVelocityMatchCentralDifferences)
{
    support::Generator g(51);

    for (int t = 0; t < TRIALS; ++t) {
        for (int l = 0; l < LEGS; ++l) {
            const peach::math::Quaternionf q = g.quaternion();
            const float v[FOOT_INPUTS] = {
                g.scalar(1.0f), g.scalar(1.0f), g.scalar(1.0f), q.w, q.x, q.y, q.z,
                g.scalar(3.0f), g.scalar(3.0f), g.scalar(3.0f), g.scalar(2.0f), g.scalar(2.0f), g.scalar(2.0f),
                g.scalar(1.0f), g.scalar(1.5f), g.scalar(2.5f), g.scalar(10.0f), g.scalar(10.0f), g.scalar(10.0f)
            };
            float u[6];

            for (int i = 0; i < 6; ++i) {
                u[i] = g.scalar(1.0f);
            }

            const quadruped::Leg& leg = go2::BODIES.legs[l];
            const quadruped::LegTransforms x = quadruped::LegTransforms::from_positions(leg, v + 13);
            const quadruped::Foot foot_gradient{{u[0], u[1], u[2]}, {u[3], u[4], u[5]}};
            base::Pose pose_gradient{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            peach::math::Motion6f velocity_gradient{};
            float q_gradient[3] = {};
            float qd_gradient[3] = {};

            quadruped::adjoint::foot_from_leg(leg, x, pose(v), {{v[7], v[8], v[9]}, {v[10], v[11], v[12]}}, v + 16, foot_gradient, pose_gradient, velocity_gradient, q_gradient, qd_gradient);

            const float analytic[FOOT_INPUTS] = {
                pose_gradient.position.x, pose_gradient.position.y, pose_gradient.position.z,
                pose_gradient.orientation.w, pose_gradient.orientation.x, pose_gradient.orientation.y, pose_gradient.orientation.z,
                velocity_gradient.angular.x, velocity_gradient.angular.y, velocity_gradient.angular.z,
                velocity_gradient.linear.x, velocity_gradient.linear.y, velocity_gradient.linear.z,
                q_gradient[0], q_gradient[1], q_gradient[2], qd_gradient[0], qd_gradient[1], qd_gradient[2]
            };
            const auto objective = [&](const float* w) { return foot_objective(l, w, u); };

            for (int i = 0; i < FOOT_INPUTS; ++i) {
                const double numeric = central_difference(objective, v, FOOT_INPUTS, i);

                EXPECT_NEAR(analytic[i], numeric, 2e-3 + 1e-3 * std::fabs(numeric)) << "leg " << l << ", input " << i;
            }
        }
    }
}

TEST(FootAdjoint, CalfForceMatchesCentralDifferences)
{
    support::Generator g(52);

    for (int t = 0; t < TRIALS; ++t) {
        for (int l = 0; l < LEGS; ++l) {
            const peach::math::Quaternionf q = g.quaternion();
            const float v[CALF_INPUTS] = {
                q.w, q.x, q.y, q.z, g.scalar(1.0f), g.scalar(1.5f), g.scalar(2.5f),
                g.scalar(0.02f), g.scalar(0.02f), g.scalar(0.02f), g.scalar(50.0f), g.scalar(50.0f), g.scalar(100.0f)
            };
            float u[6];

            for (int i = 0; i < 6; ++i) {
                u[i] = g.scalar(1.0f);
            }

            const quadruped::Leg& leg = go2::BODIES.legs[l];
            const quadruped::LegTransforms x = quadruped::LegTransforms::from_positions(leg, v + 4);
            const base::Pose p{{0.0f, 0.0f, 0.0f}, {v[0], v[1], v[2], v[3]}};
            base::Pose pose_gradient{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float q_gradient[3] = {};
            peach::math::Vector3f offset_gradient = peach::math::Vector3f::zero();
            peach::math::Vector3f force_gradient = peach::math::Vector3f::zero();

            quadruped::adjoint::calf_force(leg, x, p, {v[7], v[8], v[9]}, {v[10], v[11], v[12]}, {{u[0], u[1], u[2]}, {u[3], u[4], u[5]}}, pose_gradient, q_gradient, offset_gradient, force_gradient);

            const float analytic[CALF_INPUTS] = {
                pose_gradient.orientation.w, pose_gradient.orientation.x, pose_gradient.orientation.y, pose_gradient.orientation.z,
                q_gradient[0], q_gradient[1], q_gradient[2],
                offset_gradient.x, offset_gradient.y, offset_gradient.z, force_gradient.x, force_gradient.y, force_gradient.z
            };
            const auto objective = [&](const float* w) { return calf_objective(l, w, u); };

            for (int i = 0; i < CALF_INPUTS; ++i) {
                const double numeric = central_difference(objective, v, CALF_INPUTS, i);

                EXPECT_NEAR(analytic[i], numeric, 2e-2 + 1e-3 * std::fabs(numeric)) << "leg " << l << ", input " << i;
            }
        }
    }
}
