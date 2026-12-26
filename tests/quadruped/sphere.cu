
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "peach_featherstone/contact/huntcrossley.cuh"
#include "peach_featherstone/joint.cuh"
#include "peach_featherstone/quadruped.cuh"
#include "peach_featherstone/quadruped/models/unitree_go2.cuh"
#include "peach_featherstone/quadruped/sphere.cuh"
#include "peach_featherstone/terrain.cuh"
#include "support/compare.cuh"
#include "support/generator.cuh"
#include "support/quadruped.cuh"


namespace {

namespace contact = peach::featherstone::contact;
namespace terrain = peach::featherstone::terrain;
namespace quadruped = peach::featherstone::quadruped;
namespace go2 = quadruped::unitree_go2;

using peach::math::Vector3f;
using quadruped::LEGS;

constexpr float H = 0.002f;
constexpr terrain::HeightPlane GROUND{};
constexpr contact::HuntCrossley CONTACT{};


/// Returns the segment number of the calf of a leg.
int calf_segment(
    int l
)
{
    return 1 + quadruped::LEG_SEGMENTS * l + 2;
}

} // namespace


TEST(Sphere, SpheresThatAreOffGiveTheSameStep)
{
    support::Generator g(81);
    const quadruped::Model model = go2::dynamics();
    const quadruped::BodySphere spheres[2] = {{-1, {0.0f, 0.0f, 0.0f}, 0.5f}, {-3, {0.1f, 0.0f, 0.0f}, 0.5f}};

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const quadruped::RobotState s = support::random_robot_state(g, 0.3f, 1.0f, 2.0f);
        const quadruped::Command c = support::random_command(g);
        contact::Sample sphere_contacts[2];

        const quadruped::Step plain = model.step(s, c, GROUND, CONTACT, H);
        const quadruped::Step with_spheres = model.step(s, c, GROUND, CONTACT, spheres, 2, H, sphere_contacts);

        float a[quadruped::NX];
        float b[quadruped::NX];

        plain.next.to_array(a);
        with_spheres.next.to_array(b);

        for (int i = 0; i < quadruped::NX; ++i) {
            EXPECT_EQ(a[i], b[i]) << "trial " << t << ", index " << i;
        }

        EXPECT_FALSE(sphere_contacts[0].active);
        EXPECT_FALSE(sphere_contacts[1].active);
    }
}

TEST(Sphere, ABaseSphereBelowTheGroundPushesTheBaseUp)
{
    const quadruped::Model model = go2::dynamics();
    quadruped::RobotState s = support::standing(model);
    const quadruped::BodySphere sphere{quadruped::BASE_SEGMENT, {0.0f, 0.0f, 0.0f}, s.pose.position.z + 0.01f};
    contact::Sample sphere_contact;

    const quadruped::Step plain = model.step(s, support::hold_home(0.0f, 0.0f), GROUND, CONTACT, H);
    const quadruped::Step with_sphere = model.step(s, support::hold_home(0.0f, 0.0f), GROUND, CONTACT, &sphere, 1, H, &sphere_contact);

    EXPECT_TRUE(sphere_contact.active);
    EXPECT_GT(sphere_contact.force.z, 0.0f);
    EXPECT_GT(with_sphere.next.state.base_velocity.linear.z, plain.next.state.base_velocity.linear.z);
}

TEST(Sphere, ACalfSphereOnTheFootPointHasTheContactOfTheFoot)
{
    support::Generator g(82);
    const quadruped::Model model = go2::dynamics();

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const quadruped::RobotState s = support::random_robot_state(g, 0.3f, 1.0f, 2.0f);
        const quadruped::Command c = support::random_command(g);
        quadruped::BodySphere spheres[LEGS];
        contact::Sample sphere_contacts[LEGS];

        for (int l = 0; l < LEGS; ++l) {
            spheres[l] = {calf_segment(l), model.bodies.legs[l].foot_in_calf, model.foot_radius};
        }

        const quadruped::Step r = model.step(s, c, GROUND, CONTACT, spheres, LEGS, H, sphere_contacts);

        for (int l = 0; l < LEGS; ++l) {
            EXPECT_EQ(sphere_contacts[l].active, r.contacts[l].active) << "trial " << t << ", leg " << l;
            support::expect_near(sphere_contacts[l].point, r.contacts[l].point, 1e-5);
            support::expect_near(sphere_contacts[l].force, r.contacts[l].force, 1e-3 + 1e-4 * std::sqrt(r.contacts[l].force.norm_squared()));
        }
    }
}

TEST(Sphere, LegSphereVelocityMatchesPositionDerivativeForAllSegments)
{
    support::Generator g(83);
    const quadruped::Model model = go2::dynamics();
    const quadruped::BodySphere out_of_range{1 + LEGS * quadruped::LEG_SEGMENTS, {0.0f, 0.0f, 0.0f}, 0.05f};

    EXPECT_FALSE(out_of_range.on_base());
    EXPECT_FALSE(out_of_range.on_leg());

    constexpr float DT = 1e-4f;

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        quadruped::RobotState s = support::random_robot_state(g, 0.3f, 1.0f, 2.0f);
        quadruped::LegTransforms transforms[LEGS];
        quadruped::LegTransforms plus_transforms[LEGS];
        quadruped::LegTransforms minus_transforms[LEGS];
        float q_plus[LEGS][3];
        float q_minus[LEGS][3];

        s.state.base_velocity = peach::math::Motion6f::zero();

        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                q_plus[l][j] = s.state.q[l][j] + DT * s.state.qd[l][j];
                q_minus[l][j] = s.state.q[l][j] - DT * s.state.qd[l][j];
            }
        }

        model.bodies.transforms(s.state.q, transforms);
        model.bodies.transforms(q_plus, plus_transforms);
        model.bodies.transforms(q_minus, minus_transforms);

        for (int l = 0; l < LEGS; ++l) {
            for (int k = 0; k < quadruped::LEG_SEGMENTS; ++k) {
                const quadruped::BodySphere sphere{1 + quadruped::LEG_SEGMENTS * l + k, g.vector3(0.1f), 0.03f};
                const quadruped::SpherePoint actual = quadruped::sphere_point(sphere, transforms, s.pose, s.state.base_velocity, s.state.qd);
                const quadruped::SpherePoint plus = quadruped::sphere_point(sphere, plus_transforms, s.pose, s.state.base_velocity, s.state.qd);
                const quadruped::SpherePoint minus = quadruped::sphere_point(sphere, minus_transforms, s.pose, s.state.base_velocity, s.state.qd);
                const Vector3f numeric = (plus.position - minus.position) * (1.0f / (2.0f * DT));

                support::expect_near(actual.velocity, numeric, 2e-3);
            }
        }
    }
}

TEST(Sphere, DistanceFieldStepAppliesBaseAndThighSphereContacts)
{
    constexpr std::size_t GRID = 3;
    constexpr float SPACING = 1.0f;
    constexpr float VOXEL = 0.5f;
    constexpr std::size_t LAYERS = 4;
    constexpr float BOTTOM = -0.5f;
    constexpr float BAND = 0.5f;

    const float heights[GRID * GRID] = {};
    std::vector<float> points(terrain::HeightField::points_length(GRID, GRID));
    std::vector<float> distances(terrain::DistanceField::distances_length(GRID, GRID, SPACING, VOXEL, LAYERS));
    const terrain::DistanceField field = terrain::DistanceField::from_heights(heights, GRID, GRID, SPACING, -1.0f, -1.0f, 0.1f, BOTTOM, VOXEL, LAYERS, BAND, points.data(), distances.data());

    const quadruped::Model plain_model = go2::dynamics();
    quadruped::RobotState s = support::standing(plain_model);
    const quadruped::Model model = plain_model.with_implicit_distance_contact(s.state.q, H, 0.0f);
    const quadruped::BodySphere spheres[2] = {
        {quadruped::BASE_SEGMENT, {0.0f, 0.0f, 0.0f}, s.pose.position.z + 0.01f},
        {1 + 1, {0.0f, 0.0f, 0.0f}, s.pose.position.z + 0.01f}
    };
    contact::Sample sphere_contacts[2];

    model.step(s, support::hold_home(0.0f, 0.0f), field, CONTACT, spheres, 2, H, sphere_contacts);

    EXPECT_TRUE(sphere_contacts[0].active);
    EXPECT_GT(sphere_contacts[0].force.z, 0.0f);
    EXPECT_TRUE(sphere_contacts[1].active);
    EXPECT_GT(sphere_contacts[1].force.z, 0.0f);
}
