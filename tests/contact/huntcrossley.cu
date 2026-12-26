
#include <gtest/gtest.h>

#include <cmath>

#include "peach_featherstone/contact/huntcrossley.cuh"
#include "peach_featherstone/terrain.cuh"
#include "support/compare.cuh"
#include "support/generator.cuh"


namespace {

namespace contact = peach::featherstone::contact;
namespace terrain = peach::featherstone::terrain;

constexpr int VELOCITY_TRIALS = 100;
constexpr float RADIUS = 0.022f;
constexpr float H = 0.002f;


contact::Sample touch(
    float height,
    peach::math::Vector3f velocity,
    float inverse_mass = 0.0f
)
{
    return contact::HuntCrossley{}.force(terrain::HeightPlane{}.height(0.0f, 0.0f), {0.0f, 0.0f, height}, velocity, RADIUS, inverse_mass, H);
}

} // namespace


TEST(HuntCrossley, ASphereAboveTheGroundHasNoForce)
{
    const contact::Sample c = touch(0.05f, {0.0f, 0.0f, 0.0f});

    EXPECT_FALSE(c.active);
    EXPECT_LT(c.penetration, 0.0f);
    EXPECT_EQ(c.force, peach::math::Vector3f::zero());
}

TEST(HuntCrossley, ThePointIsTheLowestPointOfTheSphere)
{
    const contact::Sample c = touch(0.05f, {0.0f, 0.0f, 0.0f});

    support::expect_near(c.point, peach::math::Vector3f{0.0f, 0.0f, 0.05f - RADIUS}, 1e-6);
}

TEST(HuntCrossley, PenetrationPushesTheSphereUp)
{
    const contact::Sample c = touch(0.02f, {0.0f, 0.0f, 0.0f});

    EXPECT_TRUE(c.active);
    EXPECT_NEAR(c.penetration, 0.002f, 1e-7);
    EXPECT_GT(c.force.z, 0.0f);
    EXPECT_EQ(c.force.x, 0.0f);
    EXPECT_EQ(c.force.y, 0.0f);
}

TEST(HuntCrossley, NormalForceGrowsWithPenetration)
{
    float previous = 0.0f;

    for (float height = 0.0215f; height > 0.015f; height -= 0.0005f) {
        const float force = touch(height, {0.0f, 0.0f, 0.0f}).force.z;

        EXPECT_GT(force, previous) << "height " << height;

        previous = force;
    }
}

TEST(HuntCrossley, TheStaticForceFollowsTheHertzLaw)
{
    const contact::HuntCrossley p;
    const float delta = 0.002f;
    const contact::Sample c = touch(RADIUS - delta, {0.0f, 0.0f, 0.0f});

    EXPECT_NEAR(c.force.z, p.stiffness * std::pow(delta, 1.5f), 1e-3 * c.force.z);
}

TEST(HuntCrossley, ImplicitStaticForceMatchesTheHertzLaw)
{
    const contact::HuntCrossley p{26500.0f, 5.0f, 0.5f, 0.1f, 1e-4f};
    const float delta = 0.015f;
    const contact::Sample c = p.force(terrain::HeightPlane{}.height(0.0f, 0.0f), {0.0f, 0.0f, RADIUS - delta}, {0.0f, 0.0f, 0.0f}, RADIUS, 5.0f, 0.01f);
    const float expected = p.stiffness * std::pow(delta, 1.5f);

    EXPECT_NEAR(c.force.z, expected, 1e-4f * expected);
}

TEST(HuntCrossley, MovingIntoTheGroundRaisesTheForceAndMovingAwayLowersIt)
{
    const float still = touch(0.02f, {0.0f, 0.0f, 0.0f}).force.z;

    EXPECT_GT(touch(0.02f, {0.0f, 0.0f, -0.5f}).force.z, still);
    EXPECT_LT(touch(0.02f, {0.0f, 0.0f, 0.5f}).force.z, still);
}

TEST(HuntCrossley, TheNormalForceIsNeverPulling)
{
    EXPECT_GE(touch(0.0215f, {0.0f, 0.0f, 100.0f}).force.z, 0.0f);
}

TEST(HuntCrossley, FrictionOpposesSlipAndStaysInsideTheCone)
{
    support::Generator g(1);
    const contact::HuntCrossley p;

    for (int t = 0; t < VELOCITY_TRIALS; ++t) {
        const peach::math::Vector3f velocity{g.scalar(2.0f), g.scalar(2.0f), g.scalar(0.5f)};
        const contact::Sample c = touch(0.02f, velocity, g.positive(0.0f, 5.0f));
        const float tangential = std::sqrt(c.force.x * c.force.x + c.force.y * c.force.y);

        EXPECT_LE(tangential, p.friction * c.force.z * (1.0f + 1e-4f) + 1e-6f);
        EXPECT_LE(c.force.x * velocity.x + c.force.y * velocity.y, 1e-6f);
    }
}

TEST(HuntCrossley, NoSlipGivesNoFriction)
{
    const contact::Sample c = touch(0.02f, {0.0f, 0.0f, -0.2f});

    EXPECT_EQ(c.force.x, 0.0f);
    EXPECT_EQ(c.force.y, 0.0f);
}

TEST(HuntCrossley, FastSlipApproachesTheCoulombLimit)
{
    const contact::HuntCrossley p;
    const contact::Sample c = touch(0.02f, {5.0f, 0.0f, 0.0f});

    EXPECT_NEAR(-c.force.x, p.friction * c.force.z, 1e-3 * c.force.z);
}

TEST(HuntCrossley, ImplicitContactNeverExceedsThePlainForceWhenMovingIntoTheGround)
{
    support::Generator g(2);

    for (int t = 0; t < VELOCITY_TRIALS; ++t) {
        const peach::math::Vector3f velocity{g.scalar(2.0f), g.scalar(2.0f), -g.positive(0.0f, 0.5f)};
        const contact::Sample plain = touch(0.02f, velocity, 0.0f);
        const contact::Sample implicit = touch(0.02f, velocity, g.positive(0.1f, 20.0f));

        EXPECT_LE(implicit.force.z, plain.force.z * (1.0f + 1e-5f));
    }
}

TEST(HuntCrossley, TheForceActsAlongTheNormalOnATiltedSurface)
{
    float heights[16];

    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            heights[row * 4 + column] = 0.1f * 0.2f * static_cast<float>(column);
        }
    }

    float points[terrain::HeightField::points_length(4, 4)];
    const terrain::HeightField slope = terrain::HeightField::from_heights(heights, 4, 4, 0.2f, -0.3f, -0.3f, points);
    const terrain::HeightSample surface = slope.height(0.0f, 0.0f);
    const contact::Sample c = contact::HuntCrossley{}.force(surface, {0.0f, 0.0f, surface.height + 0.02f}, {0.0f, 0.0f, 0.0f}, RADIUS, 0.0f, H);

    EXPECT_TRUE(c.active);
    support::expect_near(c.force * (1.0f / c.force.norm()), surface.normal, 1e-4);
}
