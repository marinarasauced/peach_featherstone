
#include <gtest/gtest.h>

#include <cstddef>

#include "peach_featherstone/base.cuh"
#include "peach_featherstone/quadruped/state.cuh"
#include "support/compare.cuh"
#include "support/generator.cuh"
#include "support/quadruped.cuh"


namespace {

namespace base = peach::featherstone::base;
namespace quadruped = peach::featherstone::quadruped;
namespace offset = quadruped::offset;

using quadruped::NX;

} // namespace


TEST(State, WritingAndReadingTheStateVectorKeepsEveryValue)
{
    support::Generator g(1);

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const quadruped::RobotState s = support::random_robot_state(g, 0.5f, 2.0f, 0.3f);
        float x[NX];

        s.to_array(x);

        const quadruped::RobotState back = quadruped::RobotState::from_array(x);
        float y[NX];

        back.to_array(y);

        for (std::size_t i = 0; i < NX; ++i) {
            EXPECT_EQ(x[i], y[i]) << "value " << i;
        }
    }
}

TEST(State, WrittenValuesAreAtTheDocumentedOffsets)
{
    quadruped::RobotState s{};

    s.pose.position = {1.0f, 2.0f, 3.0f};
    s.pose.orientation = {0.5f, 0.5f, 0.5f, 0.5f};
    s.state.base_velocity = {{4.0f, 5.0f, 6.0f}, {7.0f, 8.0f, 9.0f}};
    s.state.q[2][1] = 10.0f;
    s.state.qd[3][0] = 11.0f;

    float x[NX];

    s.to_array(x);

    EXPECT_EQ(x[offset::QUAT], 0.5f);
    EXPECT_EQ(x[offset::POS + 2], 3.0f);
    EXPECT_EQ(x[offset::OMEGA], 4.0f);
    EXPECT_EQ(x[offset::VEL + 2], 9.0f);
    EXPECT_EQ(x[offset::Q + 3 * 2 + 1], 10.0f);
    EXPECT_EQ(x[offset::QD + 3 * 3], 11.0f);
}

TEST(State, GravityInTheBaseFrameIsTheWorldVectorRotatedBack)
{
    support::Generator g(2);

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const base::Pose pose{g.vector3(1.0f), g.quaternion()};
        const peach::math::Vector3f gravity = g.vector3(10.0f);

        support::expect_near(pose.orientation.to_world(pose.gravity(gravity)), gravity, 1e-5);
    }
}

TEST(State, AccelerationArrayHasTheBaseThenTheJoints)
{
    quadruped::GeneralizedAcceleration a = quadruped::GeneralizedAcceleration::zero();

    a.base_acceleration = {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}};
    a.qdd[1][1] = 7.0f;

    float values[quadruped::NV];

    a.to_array(values);

    EXPECT_EQ(values[0], 1.0f);
    EXPECT_EQ(values[5], 6.0f);
    EXPECT_EQ(values[6 + 3 * 1 + 1], 7.0f);
}
