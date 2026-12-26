
#include <gtest/gtest.h>

#include <cmath>

#include "peach_math/quaternion.hpp"
#include "peach_featherstone/contact/huntcrossley.cuh"
#include "peach_featherstone/joint.cuh"
#include "peach_featherstone/quadruped.cuh"
#include "peach_featherstone/quadruped/models/unitree_go2.cuh"
#include "peach_featherstone/terrain.cuh"
#include "support/compare.cuh"
#include "support/generator.cuh"
#include "support/quadruped.cuh"


namespace {

namespace contact = peach::featherstone::contact;
namespace joint = peach::featherstone::joint;
namespace terrain = peach::featherstone::terrain;
namespace quadruped = peach::featherstone::quadruped;
namespace go2 = quadruped::unitree_go2;

using quadruped::LEGS;

constexpr float H = 0.002f;
constexpr terrain::HeightPlane GROUND{};
constexpr contact::HuntCrossley CONTACT{};

} // namespace


TEST(Model, ARobotInFreeFallAcceleratesWithGravity)
{
    const quadruped::Model model = go2::dynamics();
    quadruped::RobotState s = support::standing(model);

    s.pose.position.z = 5.0f;

    const quadruped::Step r = model.step(s, support::hold_home(0.0f, 0.0f), GROUND, CONTACT, H);

    support::expect_near(r.next.state.base_velocity.linear, peach::math::Vector3f{0.0f, 0.0f, -9.81f * H}, 1e-4);
    support::expect_near(r.next.state.base_velocity.angular, peach::math::Vector3f::zero(), 1e-4);

    for (int l = 0; l < LEGS; ++l) {
        for (int j = 0; j < 3; ++j) {
            EXPECT_NEAR(r.next.state.qd[l][j], 0.0f, 1e-4) << "leg " << l << " joint " << j;
        }

        EXPECT_FALSE(r.contacts[l].active) << "leg " << l;
    }
}

TEST(Model, TheStepReportsTheActuatorTorques)
{
    support::Generator g(1);
    const quadruped::Model model = go2::dynamics();

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const quadruped::RobotState s = support::random_robot_state(g, 0.3f, 1.0f, 2.0f);
        const quadruped::Command c = support::random_command(g);
        const quadruped::Step r = model.step(s, c, GROUND, CONTACT, H);

        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                const float want = joint::torque(model.joint_limits[l][j], c.joint[3 * l + j], s.state.q[l][j], s.state.qd[l][j]).tau;

                EXPECT_EQ(r.torques[l][j], want) << "leg " << l << " joint " << j;
                EXPECT_LE(std::abs(r.torques[l][j]), model.joint_limits[l][j].torque_limit) << "leg " << l << " joint " << j;
            }
        }
    }
}

TEST(Model, AFallingRobotStopsAtTheGround)
{
    const quadruped::Model model = go2::dynamics();
    quadruped::RobotState s = support::standing(model);
    const quadruped::Command c = support::hold_home(60.0f, 5.0f);

    s.pose.position.z += 0.1f;

    float lowest = s.pose.position.z;

    for (int step = 0; step < 1000; ++step) {
        s = model.step(s, c, GROUND, CONTACT, H).next;
        lowest = std::fmin(lowest, s.pose.position.z);
    }

    EXPECT_GT(lowest, 0.1f);
    EXPECT_GT(s.pose.position.z, 0.2f);
}

TEST(Model, TheQuaternionStaysUnitOverALongSimulation)
{
    const quadruped::Model model = go2::dynamics();
    quadruped::RobotState s = support::standing(model);
    const quadruped::Command c = support::hold_home(60.0f, 5.0f);

    for (int step = 0; step < 1000; ++step) {
        s = model.step(s, c, GROUND, CONTACT, H).next;
    }

    const peach::math::Quaternionf q = s.pose.orientation;

    EXPECT_NEAR(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z, 1.0, 1e-5);
}

TEST(Model, MirroredLegsHaveTheSameInverseMass)
{
    const quadruped::Model model = go2::dynamics();
    float inverse_mass[LEGS];
    float home[LEGS][3];

    go2::home_joint_positions(home);
    model.foot_inverse_masses(home, H, 5.0f, inverse_mass);

    for (int l = 0; l < LEGS; ++l) {
        EXPECT_GT(inverse_mass[l], 0.0f) << "leg " << l;
        EXPECT_TRUE(std::isfinite(inverse_mass[l])) << "leg " << l;
    }

    EXPECT_TRUE(support::near(inverse_mass[0], inverse_mass[1], 1e-4));
    EXPECT_TRUE(support::near(inverse_mass[2], inverse_mass[3], 1e-4));
}

TEST(Model, ImplicitContactAlsoHoldsTheRobotUp)
{
    quadruped::Model model = go2::dynamics();
    float home[LEGS][3];

    go2::home_joint_positions(home);
    model.foot_inverse_masses(home, H, 5.0f, model.foot_inverse_mass);

    quadruped::RobotState s = support::standing(model);
    const quadruped::Command c = support::hold_home(60.0f, 5.0f);

    for (int step = 0; step < 500; ++step) {
        s = model.step(s, c, GROUND, CONTACT, H).next;
    }

    EXPECT_GT(s.pose.position.z, 0.2f);
    EXPECT_LT(s.pose.position.z, 0.4f);
}

TEST(Model, ImplicitContactHoldsTheRobotUpAtLargeSteps)
{
    const float h = 0.01f;
    const contact::HuntCrossley soft{26500.0f, 5.0f, 0.5f, 0.1f, 1e-4f};
    quadruped::Model model = go2::dynamics();
    float home[LEGS][3];

    go2::home_joint_positions(home);
    model.foot_inverse_masses(home, h, 5.0f, model.foot_inverse_mass);

    quadruped::RobotState s = support::standing(model);
    const quadruped::Command c = support::hold_home(60.0f, 5.0f);

    for (int step = 0; step < 200; ++step) {
        s = model.step(s, c, GROUND, soft, h).next;
    }

    const peach::math::Vector3f up = s.pose.orientation.to_world({0.0f, 0.0f, 1.0f});

    EXPECT_GT(s.pose.position.z, 0.2f);
    EXPECT_LT(s.pose.position.z, 0.35f);
    EXPECT_GT(up.z, 0.98f);
}

TEST(Model, TheFootContactsAreReportedAtTheStartOfTheStep)
{
    const quadruped::Model model = go2::dynamics();
    const quadruped::RobotState s = support::standing(model);
    const quadruped::Step r = model.step(s, support::hold_home(60.0f, 5.0f), GROUND, CONTACT, H);

    for (int l = 0; l < LEGS; ++l) {
        EXPECT_TRUE(r.contacts[l].active) << "leg " << l;
        EXPECT_GT(r.contacts[l].force.z, 0.0f) << "leg " << l;
    }
}

TEST(Model, TheTotalVerticalContactForceHoldsUpTheWeightAtRest)
{
    const quadruped::Model model = go2::dynamics();
    quadruped::RobotState s = support::standing(model);
    const quadruped::Command c = support::hold_home(60.0f, 5.0f);

    for (int step = 0; step < 2000; ++step) {
        s = model.step(s, c, GROUND, CONTACT, H).next;
    }

    float total = 0.0f;
    const quadruped::Step r = model.step(s, c, GROUND, CONTACT, H);

    for (int l = 0; l < LEGS; ++l) {
        total += r.contacts[l].force.z;
    }

    EXPECT_NEAR(total, go2::TOTAL_MASS * 9.81f, 0.1f * go2::TOTAL_MASS * 9.81f);
}

TEST(Model, AJointInsideItsRangeFeelsNoStop)
{
    support::Generator g(91);
    quadruped::Model model = go2::dynamics();
    quadruped::RobotState s = support::standing(model);
    const quadruped::Command c = support::random_command(g);

    s.pose.position.z = 5.0f;

    const quadruped::Step plain = model.step(s, c, GROUND, CONTACT, H);

    const auto with_stops_model = model.with_joint_stops(2000.0f, 5.0f);

    const quadruped::Step with_stops = with_stops_model.step(s, c, GROUND, CONTACT, H);

    for (int l = 0; l < LEGS; ++l) {
        for (int j = 0; j < 3; ++j) {
            EXPECT_EQ(with_stops.torques[l][j], plain.torques[l][j]) << "leg " << l << " joint " << j;
            EXPECT_EQ(with_stops.next.state.qd[l][j], plain.next.state.qd[l][j]) << "leg " << l << " joint " << j;
        }
    }
}

TEST(Model, AJointPastItsUpperStopIsPushedBack)
{
    quadruped::Model model = go2::dynamics();
    quadruped::RobotState s = support::standing(model);
    const quadruped::Command c = support::hold_home(0.0f, 0.0f);

    s.pose.position.z = 5.0f;
    s.state.q[0][0] = model.joint_limits[0][0].position_upper + 0.1f;

    const quadruped::Step plain = model.step(s, c, GROUND, CONTACT, H);

    const auto with_stops_model = model.with_joint_stops(2000.0f, 5.0f);

    const quadruped::Step with_stops = with_stops_model.step(s, c, GROUND, CONTACT, H);

    EXPECT_NEAR(with_stops.torques[0][0], plain.torques[0][0] - 200.0f, 1e-3);
    EXPECT_LT(with_stops.next.state.qd[0][0], plain.next.state.qd[0][0]);
}

TEST(Model, TheStopsHoldEveryJointAgainstItsFullMotorTorque)
{
    const auto model = go2::dynamics().with_joint_stops(2000.0f, 5.0f);
    quadruped::RobotState s = support::standing(model);
    quadruped::Command c = support::hold_home(0.0f, 0.0f);

    s.pose.position.z = 50.0f;

    for (int i = 0; i < 12; ++i) {
        c.joint[i].tau_ff = (i % 2 == 0 ? 1.0f : -1.0f) * model.joint_limits[i / 3][i % 3].torque_limit;
    }

    float worst = 0.0f;

    for (int step = 0; step < 500; ++step) {
        s = model.step(s, c, GROUND, CONTACT, H).next;

        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                const joint::Limits& limits = model.joint_limits[l][j];

                worst = std::fmax(worst, std::fmax(limits.position_lower - s.state.q[l][j], s.state.q[l][j] - limits.position_upper));
            }
        }
    }

    EXPECT_LT(worst, 0.05f);
}

TEST(Model, JointFrictionOpposesTheJointVelocity)
{
    quadruped::Model model = go2::dynamics();
    quadruped::RobotState s = support::standing(model);
    const quadruped::Command c = support::hold_home(0.0f, 0.0f);

    s.pose.position.z = 5.0f;
    s.state.qd[0][1] = 0.5f;

    const quadruped::Step plain = model.step(s, c, GROUND, CONTACT, H);

    const auto with_friction_model = model.with_joint_friction(1.0f);

    const quadruped::Step with_friction = with_friction_model.step(s, c, GROUND, CONTACT, H);

    EXPECT_NEAR(with_friction.torques[0][1], plain.torques[0][1] - std::tanh(0.5f / with_friction_model.joint_friction.velocity), 1e-6);
    EXPECT_LT(with_friction.next.state.qd[0][1], plain.next.state.qd[0][1]);
}
