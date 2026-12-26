
#include <gtest/gtest.h>

#include "peach_featherstone/joint.cuh"


namespace {

namespace joint = peach::featherstone::joint;

} // namespace


TEST(Joint, TorqueFollowsThePdffLawInsideTheLimits)
{
    const joint::Limits limits = joint::Limits::from_velocity_limit(-1.0f, 1.0f, 10.0f, 100.0f);
    const joint::Torque t = joint::torque(limits, {0.5f, 0.2f, 10.0f, 2.0f, 0.3f}, 0.1f, 0.1f);

    EXPECT_NEAR(t.tau, 4.5f, 1e-5);
    EXPECT_FALSE(t.saturated);
}

TEST(Joint, TorqueIsSaturatedAtTheTorqueLimit)
{
    const joint::Limits limits = joint::Limits::from_velocity_limit(-1.0f, 1.0f, 10.0f, 5.0f);
    const joint::Torque up = joint::torque(limits, {1.0f, 0.0f, 1000.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
    const joint::Torque down = joint::torque(limits, {-1.0f, 0.0f, 1000.0f, 0.0f, 0.0f}, 0.0f, 0.0f);

    EXPECT_EQ(up.tau, 5.0f);
    EXPECT_TRUE(up.saturated);
    EXPECT_EQ(down.tau, -5.0f);
    EXPECT_TRUE(down.saturated);
}

TEST(Joint, TargetPositionIsClampedToThePositionRange)
{
    const joint::Limits limits = joint::Limits::from_velocity_limit(-1.0f, 1.0f, 10.0f, 100.0f);

    EXPECT_EQ(joint::torque(limits, {2.0f, 0.0f, 1.0f, 0.0f, 0.0f}, 0.0f, 0.0f).tau, 1.0f);
    EXPECT_EQ(joint::torque(limits, {-2.0f, 0.0f, 1.0f, 0.0f, 0.0f}, 0.0f, 0.0f).tau, -1.0f);
}

TEST(Joint, VelocityReducesTheTorqueRangeInTheDirectionOfMotion)
{
    const joint::Limits limits = joint::Limits::from_velocity_limit(-1.0f, 1.0f, 10.0f, 100.0f);
    const joint::Torque forward = joint::torque(limits, {0.0f, 0.0f, 0.0f, 0.0f, 80.0f}, 0.0f, 5.0f);
    const joint::Torque backward = joint::torque(limits, {0.0f, 0.0f, 0.0f, 0.0f, -80.0f}, 0.0f, 5.0f);

    EXPECT_NEAR(forward.tau, 50.0f, 1e-4);
    EXPECT_TRUE(forward.saturated);
    EXPECT_NEAR(backward.tau, -80.0f, 1e-4);
    EXPECT_FALSE(backward.saturated);
}
