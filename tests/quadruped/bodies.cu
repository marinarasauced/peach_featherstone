
#include <gtest/gtest.h>

#include <cmath>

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
using quadruped::NV;

} // namespace


TEST(Bodies, MassMatrixIsSymmetric)
{
    support::Generator g(2);

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const quadruped::State state = support::random_state(g, 0.5f, 0.0f);
        quadruped::LegTransforms transforms[LEGS];
        float dense[NV][NV];

        go2::BODIES.transforms(state.q, transforms);
        support::to_dense(go2::BODIES.mass_matrix(transforms), dense);

        for (int i = 0; i < NV; ++i) {
            for (int j = 0; j < NV; ++j) {
                EXPECT_TRUE(support::near(dense[i][j], dense[j][i], 1e-5)) << "entry (" << i << ", " << j << ")";
            }
        }
    }
}

TEST(Bodies, StaticGravityLoadOnTheBaseIsTheWeightOfTheRobot)
{
    support::Generator g(7);

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const quadruped::State state = support::random_state(g, 0.5f, 0.0f);
        const peach::math::Vector3f gravity = g.vector3(10.0f);
        quadruped::LegTransforms transforms[LEGS];

        go2::BODIES.transforms(state.q, transforms);

        const quadruped::GeneralizedForce f = go2::BODIES.inverse_dynamics(transforms, state, gravity, quadruped::GeneralizedAcceleration::zero(), quadruped::ExternalForces::zero());

        support::expect_near(f.base_force.linear, gravity * -go2::TOTAL_MASS, 1e-4);
    }
}

TEST(Bodies, JointTransformsFollowTheJointAnglesAndOffsets)
{
    support::Generator g(8);
    const quadruped::State state = support::random_state(g, 0.5f, 0.0f);
    quadruped::LegTransforms transforms[LEGS];

    go2::BODIES.transforms(state.q, transforms);

    for (int l = 0; l < LEGS; ++l) {
        support::expect_near(transforms[l].hip.origin, go2::BODIES.legs[l].offset[0], 0.0);
        support::expect_near(transforms[l].thigh.origin, go2::BODIES.legs[l].offset[1], 0.0);
        support::expect_near(transforms[l].calf.origin, go2::BODIES.legs[l].offset[2], 0.0);
        EXPECT_NEAR(transforms[l].thigh.rotation.cos, std::cos(state.q[l][1]), 1e-6);
        EXPECT_NEAR(transforms[l].thigh.rotation.sin, std::sin(state.q[l][1]), 1e-6);
    }
}

TEST(Bodies, EulerStepKeepsAUnitQuaternion)
{
    support::Generator g(9);
    base::Pose pose{{0.0f, 0.0f, 1.0f}, peach::math::Quaternionf::identity()};
    quadruped::State state = support::random_state(g, 0.3f, 1.0f);
    quadruped::GeneralizedAcceleration acceleration = quadruped::GeneralizedAcceleration::zero();

    for (int step = 0; step < 500; ++step) {
        base::Pose next_pose;
        quadruped::State next;

        acceleration.base_acceleration = {g.vector3(5.0f), g.vector3(5.0f)};

        quadruped::semi_implicit_euler_step(pose, state, acceleration, 0.002f, next_pose, next);

        pose = next_pose;
        state = next;
    }

    const peach::math::Quaternionf q = pose.orientation;

    EXPECT_NEAR(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z, 1.0, 1e-5);
}

TEST(Bodies, EulerStepWithZeroAccelerationMovesTheBaseAtItsVelocity)
{
    const base::Pose pose{{1.0f, 2.0f, 3.0f}, peach::math::Quaternionf::identity()};
    quadruped::State state{};

    state.base_velocity = {{0.0f, 0.0f, 0.0f}, {1.0f, -2.0f, 0.5f}};

    base::Pose next_pose;
    quadruped::State next;

    quadruped::semi_implicit_euler_step(pose, state, quadruped::GeneralizedAcceleration::zero(), 0.1f, next_pose, next);

    support::expect_near(next_pose.position, peach::math::Vector3f{1.1f, 1.8f, 3.05f}, 1e-6);
}

TEST(Bodies, EulerStepIntegratesTheJointsSemiImplicitly)
{
    const base::Pose pose{{0.0f, 0.0f, 0.0f}, peach::math::Quaternionf::identity()};
    quadruped::State state{};
    quadruped::GeneralizedAcceleration acceleration = quadruped::GeneralizedAcceleration::zero();

    state.qd[1][2] = 1.0f;
    acceleration.qdd[1][2] = 10.0f;

    base::Pose next_pose;
    quadruped::State next;

    quadruped::semi_implicit_euler_step(pose, state, acceleration, 0.1f, next_pose, next);

    EXPECT_NEAR(next.qd[1][2], 2.0f, 1e-6);
    EXPECT_NEAR(next.q[1][2], 0.2f, 1e-6);
}
