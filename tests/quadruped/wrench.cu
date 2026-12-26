
#include <gtest/gtest.h>

#include <cmath>

#include "peach_featherstone/contact/huntcrossley.cuh"
#include "peach_featherstone/quadruped.cuh"
#include "peach_featherstone/quadruped/models/unitree_go2.cuh"
#include "peach_featherstone/quadruped/wrench.cuh"
#include "peach_featherstone/terrain.cuh"
#include "support/compare.cuh"
#include "support/generator.cuh"
#include "support/quadruped.cuh"


namespace {

namespace contact = peach::featherstone::contact;
namespace terrain = peach::featherstone::terrain;
namespace quadruped = peach::featherstone::quadruped;
namespace go2 = quadruped::unitree_go2;

using peach::math::Force6f;
using peach::math::Vector3f;
using quadruped::LEGS;

constexpr float H = 0.002f;
constexpr terrain::HeightPlane GROUND{};
constexpr contact::HuntCrossley CONTACT{};



/// Returns a random vector with each component in [-scale, scale].
Vector3f random_vector(
    support::Generator& g,
    float scale
)
{
    return {g.scalar(scale), g.scalar(scale), g.scalar(scale)};
}


/// Expects two spatial forces to be equal within a tolerance.
void expect_near(
    const Force6f& a,
    const Force6f& b,
    float tolerance
)
{
    EXPECT_NEAR(a.angular.x, b.angular.x, tolerance);
    EXPECT_NEAR(a.angular.y, b.angular.y, tolerance);
    EXPECT_NEAR(a.angular.z, b.angular.z, tolerance);
    EXPECT_NEAR(a.linear.x, b.linear.x, tolerance);
    EXPECT_NEAR(a.linear.y, b.linear.y, tolerance);
    EXPECT_NEAR(a.linear.z, b.linear.z, tolerance);
}

} // namespace


TEST(Wrench, WrenchesThatAreOffOrZeroGiveTheSameStep)
{
    support::Generator g(301);
    const quadruped::Model model = go2::dynamics();
    const quadruped::BodyWrench wrenches[3] = {{-1, {0.0f, 0.0f, 0.0f}, {50.0f, 0.0f, 0.0f}, {0.0f, 5.0f, 0.0f}}, {0, {0.01f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}}, {6, {0.0f, 0.0f, -0.1f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}}};

    for (int t = 0; t < 20; ++t) {
        const quadruped::RobotState s = support::random_robot_state(g, 0.3f, 1.0f, 0.3f);
        const quadruped::Command c = support::random_command(g);
        float a[quadruped::NX];
        float b[quadruped::NX];

        model.step(s, c, GROUND, CONTACT, nullptr, 0, wrenches, 3, H).next.to_array(a);
        model.step(s, c, GROUND, CONTACT, H).next.to_array(b);

        for (std::size_t i = 0; i < quadruped::NX; ++i) {
            EXPECT_EQ(a[i], b[i]) << "trial " << t << ", index " << i;
        }
    }
}

TEST(Wrench, AForceOnTheCalfAtTheFootPointMatchesTheFootForce)
{
    support::Generator g(302);
    const quadruped::Bodies& bodies = go2::dynamics().bodies;

    for (int t = 0; t < 20; ++t) {
        const quadruped::RobotState s = support::random_robot_state(g, 0.4f, 1.0f, 0.3f);
        const Vector3f force = random_vector(g, 100.0f);
        quadruped::LegTransforms transforms[LEGS];

        bodies.transforms(s.state.q, transforms);

        for (int l = 0; l < LEGS; ++l) {
            const quadruped::BodyWrench wrench{1 + quadruped::LEG_SEGMENTS * l + 2, bodies.legs[l].foot_in_calf, force, Vector3f::zero()};
            quadruped::ExternalForces lambda = quadruped::ExternalForces::zero();

            quadruped::add_body_wrench(wrench, transforms, s.pose, lambda);
            expect_near(lambda.leg_forces[l][2], quadruped::calf_force(bodies.legs[l], transforms[l], s.pose, Vector3f::zero(), force), 1e-4f);
        }
    }
}

TEST(Wrench, AForceOnTheBaseMatchesTheForceOfABaseSphere)
{
    support::Generator g(303);
    const quadruped::Bodies& bodies = go2::dynamics().bodies;

    for (int t = 0; t < 20; ++t) {
        const quadruped::RobotState s = support::random_robot_state(g, 0.4f, 1.0f, 0.3f);
        const quadruped::BodySphere sphere{quadruped::BASE_SEGMENT, random_vector(g, 0.2f), 0.05f};
        contact::Sample sample{};
        quadruped::LegTransforms transforms[LEGS];

        sample.force = random_vector(g, 100.0f);
        const Vector3f normal{g.scalar(0.3f), g.scalar(0.3f), 1.0f};

        sample.normal = normal * (1.0f / normal.norm());
        sample.active = true;
        bodies.transforms(s.state.q, transforms);

        const quadruped::BodyWrench wrench{quadruped::BASE_SEGMENT, sphere.center + s.pose.orientation.to_body(-sample.normal * sphere.radius), sample.force, Vector3f::zero()};
        quadruped::ExternalForces a = quadruped::ExternalForces::zero();
        quadruped::ExternalForces b = quadruped::ExternalForces::zero();

        quadruped::add_body_wrench(wrench, transforms, s.pose, a);
        quadruped::add_sphere_force(sphere, transforms, s.pose, sample, b);
        expect_near(a.base_force, b.base_force, 1e-4f);
    }
}

TEST(Wrench, ATorqueMatchesAForceCoupleOnEverySegment)
{
    support::Generator g(304);
    const quadruped::Bodies& bodies = go2::dynamics().bodies;

    for (int t = 0; t < 20; ++t) {
        const quadruped::RobotState s = support::random_robot_state(g, 0.4f, 1.0f, 0.3f);
        const Vector3f force = random_vector(g, 50.0f);
        const Vector3f p = random_vector(g, 0.2f);
        const Vector3f d = random_vector(g, 0.1f);
        quadruped::LegTransforms transforms[LEGS];

        bodies.transforms(s.state.q, transforms);

        for (int segment = 0; segment <= LEGS * quadruped::LEG_SEGMENTS; ++segment) {
            const Vector3f d_world = [&] {
                Vector3f e[3] = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
                Vector3f w = Vector3f::zero();

                for (int i = 0; i < 3; ++i) {
                    w += e[i] * quadruped::to_segment(segment, transforms, s.pose, e[i]).dot(d);
                }

                return w;
            }();
            const quadruped::BodyWrench couple[2] = {{segment, p + d, force, Vector3f::zero()}, {segment, p, -force, Vector3f::zero()}};
            const quadruped::BodyWrench pure{segment, p, Vector3f::zero(), d_world.cross(force)};
            quadruped::ExternalForces a = quadruped::ExternalForces::zero();
            quadruped::ExternalForces b = quadruped::ExternalForces::zero();

            quadruped::add_body_wrench(couple[0], transforms, s.pose, a);
            quadruped::add_body_wrench(couple[1], transforms, s.pose, a);
            quadruped::add_body_wrench(pure, transforms, s.pose, b);

            const Force6f& fa = segment == 0 ? a.base_force : a.leg_forces[(segment - 1) / 3][(segment - 1) % 3];
            const Force6f& fb = segment == 0 ? b.base_force : b.leg_forces[(segment - 1) / 3][(segment - 1) % 3];

            expect_near(fa, fb, 1e-4f);
        }
    }
}
