
#include <gtest/gtest.h>

#include <cmath>

#include "peach_featherstone/quadruped/models/unitree_go2.cuh"


namespace {

namespace quadruped = peach::featherstone::quadruped;
namespace go2 = quadruped::unitree_go2;

using quadruped::LEGS;

} // namespace


// The Go1 calves are not mirrored in the model file, so this check is not in the typed suite of models.cu.
TEST(Go2, TheLeftAndRightLegInertiasAreMirrorImages)
{
    // model leg order FR, FL, RR, RL
    for (int pair = 0; pair < 2; ++pair) {
        const quadruped::Leg& right = go2::BODIES.legs[2 * pair];
        const quadruped::Leg& left = go2::BODIES.legs[2 * pair + 1];

        for (int b = 0; b < 3; ++b) {
            EXPECT_EQ(left.inertia[b].first_moment.x, right.inertia[b].first_moment.x);
            EXPECT_EQ(left.inertia[b].first_moment.y, -right.inertia[b].first_moment.y);
            EXPECT_EQ(left.inertia[b].rotational.xx, right.inertia[b].rotational.xx);
            EXPECT_EQ(left.inertia[b].rotational.xy, -right.inertia[b].rotational.xy);
        }
    }
}

TEST(Go2, TheFrontHipsAreAheadOfTheBaseAndTheRearHipsBehind)
{
    EXPECT_GT(go2::BODIES.legs[0].offset[0].x, 0.0f);
    EXPECT_GT(go2::BODIES.legs[1].offset[0].x, 0.0f);
    EXPECT_LT(go2::BODIES.legs[2].offset[0].x, 0.0f);
    EXPECT_LT(go2::BODIES.legs[3].offset[0].x, 0.0f);
    EXPECT_LT(go2::BODIES.legs[0].offset[0].y, 0.0f);
    EXPECT_GT(go2::BODIES.legs[1].offset[0].y, 0.0f);
}

TEST(Go2, EveryBodyHasAPositiveMassAndInertia)
{
    EXPECT_GT(go2::BODIES.base.mass, 0.0f);

    for (const quadruped::Leg& leg : go2::BODIES.legs) {
        for (int b = 0; b < 3; ++b) {
            EXPECT_GT(leg.inertia[b].mass, 0.0f);
            EXPECT_GT(leg.inertia[b].rotational.xx, 0.0f);
            EXPECT_GT(leg.inertia[b].rotational.yy, 0.0f);
            EXPECT_GT(leg.inertia[b].rotational.zz, 0.0f);
            EXPECT_GT(leg.armature[b], 0.0f);
            EXPECT_GE(leg.damping[b], 0.0f);
        }
    }
}

TEST(Go2, TheHomePoseIsAValidStartingPoint)
{
    const float norm = go2::HOME_POSITIONS[3] * go2::HOME_POSITIONS[3] + go2::HOME_POSITIONS[4] * go2::HOME_POSITIONS[4] + go2::HOME_POSITIONS[5] * go2::HOME_POSITIONS[5] + go2::HOME_POSITIONS[6] * go2::HOME_POSITIONS[6];

    EXPECT_NEAR(norm, 1.0f, 1e-6);
    EXPECT_GT(go2::HOME_POSITIONS[2], go2::FOOT_RADIUS);

    for (int l = 0; l < LEGS; ++l) {
        for (int j = 0; j < 3; ++j) {
            EXPECT_GE(go2::HOME_POSITIONS[7 + 3 * l + j], go2::JOINT_RANGE[l][j][0]) << "leg " << l << " joint " << j;
            EXPECT_LE(go2::HOME_POSITIONS[7 + 3 * l + j], go2::JOINT_RANGE[l][j][1]) << "leg " << l << " joint " << j;
        }
    }
}

TEST(Go2, TheJointLimitsAreOrderedAndFinite)
{
    for (int l = 0; l < LEGS; ++l) {
        for (int j = 0; j < 3; ++j) {
            EXPECT_GT(go2::TORQUE_LIMIT[l][j], 0.0f);
            EXPECT_TRUE(std::isfinite(go2::TORQUE_LIMIT[l][j]));
            EXPECT_LT(go2::JOINT_RANGE[l][j][0], go2::JOINT_RANGE[l][j][1]);
        }
    }
}

TEST(Go2, TheMuJoCoLegIndicesArePermutedAndTheNamesAreUnique)
{
    int seen = 0;

    for (int l = 0; l < LEGS; ++l) {
        ASSERT_GE(go2::MUJOCO_LEG[l], 0);
        ASSERT_LT(go2::MUJOCO_LEG[l], LEGS);

        seen |= 1 << go2::MUJOCO_LEG[l];

        for (int k = l + 1; k < LEGS; ++k) {
            EXPECT_STRNE(go2::LEG_NAMES[l], go2::LEG_NAMES[k]);
        }
    }

    EXPECT_EQ(seen, (1 << LEGS) - 1);
}

TEST(Go2, TheDynamicsModelTakesItsNumbersFromTheConstants)
{
    const quadruped::Model model = go2::dynamics();

    EXPECT_EQ(model.foot_radius, go2::FOOT_RADIUS);
    EXPECT_EQ(model.gravity, go2::GRAVITY);

    for (int l = 0; l < LEGS; ++l) {
        EXPECT_EQ(model.foot_inverse_mass[l], 0.0f);

        for (int j = 0; j < 3; ++j) {
            EXPECT_EQ(model.joint_limits[l][j].torque_limit, go2::TORQUE_LIMIT[l][j]);
            EXPECT_EQ(model.joint_limits[l][j].position_lower, go2::JOINT_RANGE[l][j][0]);
            EXPECT_EQ(model.joint_limits[l][j].position_upper, go2::JOINT_RANGE[l][j][1]);
        }
    }
}

TEST(Go2, TheHomeJointPositionsComeFromTheHomePositions)
{
    float q[LEGS][3];

    go2::home_joint_positions(q);

    for (int l = 0; l < LEGS; ++l) {
        for (int j = 0; j < 3; ++j) {
            EXPECT_EQ(q[l][j], go2::HOME_POSITIONS[7 + 3 * l + j]);
        }
    }
}
