
#include <gtest/gtest.h>

#include "peach_math/quaternion.hpp"
#include "peach_featherstone/base.cuh"
#include "peach_featherstone/quadruped.cuh"
#include "peach_featherstone/quadruped/models/unitree_go2.cuh"
#include "support/compare.cuh"
#include "support/generator.cuh"
#include "support/quadruped.cuh"


namespace {

namespace base = peach::featherstone::base;
namespace quadruped = peach::featherstone::quadruped;
namespace go2 = quadruped::unitree_go2;

using quadruped::LEGS;

} // namespace


TEST(Foot, JacobianColumnsAreTheDerivativesOfTheFootPoint)
{
    support::Generator g(1);
    const float eps = 1e-2f;

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const quadruped::State state = support::random_state(g, 0.4f, 0.0f);

        for (int leg = 0; leg < LEGS; ++leg) {
            const quadruped::LegTransforms x = quadruped::LegTransforms::from_positions(go2::BODIES.legs[leg], state.q[leg]);
            peach::math::Vector3f columns[3];

            quadruped::foot_jacobian(go2::BODIES.legs[leg], x, columns);

            for (int j = 0; j < 3; ++j) {
                float plus[3] = {state.q[leg][0], state.q[leg][1], state.q[leg][2]};
                float minus[3] = {state.q[leg][0], state.q[leg][1], state.q[leg][2]};

                plus[j] += eps;
                minus[j] -= eps;

                const peach::math::Vector3f numeric = (support::foot_point(go2::BODIES.legs[leg], plus) - support::foot_point(go2::BODIES.legs[leg], minus)) * (0.5f / eps);

                support::expect_near(columns[j], numeric, 5e-3);
            }
        }
    }
}

TEST(Foot, VelocityOfAFixedBodyWithMovingJointsIsTheJacobianTimesTheRates)
{
    support::Generator g(2);

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const quadruped::State state = support::random_state(g, 0.4f, 2.0f);
        const base::Pose pose{{0.0f, 0.0f, 0.3f}, peach::math::Quaternionf::identity()};

        for (int leg = 0; leg < LEGS; ++leg) {
            const quadruped::LegTransforms x = quadruped::LegTransforms::from_positions(go2::BODIES.legs[leg], state.q[leg]);
            peach::math::Vector3f columns[3];

            quadruped::foot_jacobian(go2::BODIES.legs[leg], x, columns);

            const peach::math::Vector3f want = columns[0] * state.qd[leg][0] + columns[1] * state.qd[leg][1] + columns[2] * state.qd[leg][2];
            const quadruped::Foot f = quadruped::Foot::from_leg(go2::BODIES.legs[leg], x, pose, peach::math::Motion6f::zero(), state.qd[leg]);

            support::expect_near(f.velocity, want, 1e-5);
        }
    }
}

TEST(Foot, BaseMotionMovesTheFootLikeARigidBody)
{
    support::Generator g(3);

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const quadruped::State state = support::random_state(g, 0.4f, 0.0f);
        const base::Pose pose{g.vector3(1.0f), g.quaternion()};
        const peach::math::Motion6f velocity{g.vector3(2.0f), g.vector3(2.0f)};

        for (int leg = 0; leg < LEGS; ++leg) {
            const quadruped::LegTransforms x = quadruped::LegTransforms::from_positions(go2::BODIES.legs[leg], state.q[leg]);
            const peach::math::Vector3f p = support::foot_point(go2::BODIES.legs[leg], state.q[leg]);
            const float no_rates[3] = {0.0f, 0.0f, 0.0f};
            const quadruped::Foot f = quadruped::Foot::from_leg(go2::BODIES.legs[leg], x, pose, velocity, no_rates);

            support::expect_near(f.position, pose.position + pose.orientation.to_world(p), 1e-5);
            support::expect_near(f.velocity, pose.orientation.to_world(velocity.linear + velocity.angular.cross(p)), 1e-5);
        }
    }
}

TEST(Foot, AFootForceLoadsTheJointsThroughTheTransposedJacobian)
{
    support::Generator g(4);
    const quadruped::Bodies& robot = go2::BODIES;

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const quadruped::State state = support::random_state(g, 0.4f, 0.0f);
        const base::Pose pose{g.vector3(1.0f), g.quaternion()};
        quadruped::LegTransforms transforms[LEGS];

        robot.transforms(state.q, transforms);

        for (int leg = 0; leg < LEGS; ++leg) {
            const peach::math::Vector3f force = g.vector3(30.0f);
            quadruped::ExternalForces external = quadruped::ExternalForces::zero();

            external.leg_forces[leg][2] = quadruped::calf_force(robot.legs[leg], transforms[leg], pose, peach::math::Vector3f::zero(), force);

            const quadruped::GeneralizedForce free = robot.inverse_dynamics(transforms, state, peach::math::Vector3f::zero(), quadruped::GeneralizedAcceleration::zero(), quadruped::ExternalForces::zero());
            const quadruped::GeneralizedForce loaded = robot.inverse_dynamics(transforms, state, peach::math::Vector3f::zero(), quadruped::GeneralizedAcceleration::zero(), external);
            peach::math::Vector3f columns[3];

            quadruped::foot_jacobian(robot.legs[leg], transforms[leg], columns);

            const peach::math::Vector3f in_base = pose.orientation.to_body(force);

            for (int j = 0; j < 3; ++j) {
                EXPECT_TRUE(support::near(loaded.tau[leg][j] - free.tau[leg][j], -columns[j].dot(in_base), 1e-3)) << "leg " << leg << " joint " << j;
            }
        }
    }
}

TEST(Foot, AFootForceChangesOnlyItsOwnLegsTorques)
{
    support::Generator g(5);
    const quadruped::Bodies& robot = go2::BODIES;
    const quadruped::State state = support::random_state(g, 0.4f, 0.0f);
    const base::Pose pose{{0.0f, 0.0f, 0.3f}, peach::math::Quaternionf::identity()};
    quadruped::LegTransforms transforms[LEGS];

    robot.transforms(state.q, transforms);

    quadruped::ExternalForces external = quadruped::ExternalForces::zero();

    external.leg_forces[2][2] = quadruped::calf_force(robot.legs[2], transforms[2], pose, peach::math::Vector3f::zero(), {0.0f, 0.0f, 25.0f});

    const quadruped::GeneralizedForce free = robot.inverse_dynamics(transforms, state, peach::math::Vector3f::zero(), quadruped::GeneralizedAcceleration::zero(), quadruped::ExternalForces::zero());
    const quadruped::GeneralizedForce loaded = robot.inverse_dynamics(transforms, state, peach::math::Vector3f::zero(), quadruped::GeneralizedAcceleration::zero(), external);

    for (int l = 0; l < LEGS; ++l) {
        for (int j = 0; j < 3; ++j) {
            if (l == 2) {
                EXPECT_NE(loaded.tau[l][j], free.tau[l][j]) << "leg " << l << " joint " << j;
            } else {
                EXPECT_EQ(loaded.tau[l][j], free.tau[l][j]) << "leg " << l << " joint " << j;
            }
        }
    }
}
