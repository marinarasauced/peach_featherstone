
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "peach_math/quaternion.hpp"
#include "peach_featherstone/contact/huntcrossley.cuh"
#include "peach_featherstone/quadruped.cuh"
#include "peach_featherstone/quadruped/models.cuh"
#include "peach_featherstone/terrain.cuh"
#include "support/compare.cuh"
#include "support/generator.cuh"
#include "support/quadruped.cuh"


namespace {

namespace contact = peach::featherstone::contact;
namespace terrain = peach::featherstone::terrain;
namespace quadruped = peach::featherstone::quadruped;

using quadruped::LEGS;
using quadruped::NV;



struct Go1 {
    static const quadruped::Bodies& bodies() { return quadruped::unitree_go1::BODIES; }
    static quadruped::Model dynamics() { return quadruped::unitree_go1::dynamics(); }
    static float total_mass() { return quadruped::unitree_go1::TOTAL_MASS; }
    static void home_joint_positions(float (&q)[LEGS][3]) { quadruped::unitree_go1::home_joint_positions(q); }
};


struct Go2 {
    static const quadruped::Bodies& bodies() { return quadruped::unitree_go2::BODIES; }
    static quadruped::Model dynamics() { return quadruped::unitree_go2::dynamics(); }
    static float total_mass() { return quadruped::unitree_go2::TOTAL_MASS; }
    static void home_joint_positions(float (&q)[LEGS][3]) { quadruped::unitree_go2::home_joint_positions(q); }
};


template <typename M>
class Models : public ::testing::Test {};

using ModelTypes = ::testing::Types<Go1, Go2>;

} // namespace


TYPED_TEST_SUITE(Models, ModelTypes);


TYPED_TEST(Models, TheTotalMassIsTheSumOfTheBodyMasses)
{
    float total = TypeParam::bodies().base.mass;

    for (const quadruped::Leg& leg : TypeParam::bodies().legs) {
        for (const peach::featherstone::RigidBodyInertia6f& body : leg.inertia) {
            total += body.mass;
        }
    }

    EXPECT_NEAR(total, TypeParam::total_mass(), 1e-4);
}

TYPED_TEST(Models, TheLeftAndRightLegsAreMirrorImages)
{
    // model leg order FR, FL, RR, RL
    for (int pair = 0; pair < 2; ++pair) {
        const quadruped::Leg& right = TypeParam::bodies().legs[2 * pair];
        const quadruped::Leg& left = TypeParam::bodies().legs[2 * pair + 1];

        for (int b = 0; b < 3; ++b) {
            EXPECT_EQ(left.offset[b].x, right.offset[b].x);
            EXPECT_EQ(left.offset[b].y, -right.offset[b].y);
            EXPECT_EQ(left.offset[b].z, right.offset[b].z);
            EXPECT_EQ(left.inertia[b].mass, right.inertia[b].mass);
            EXPECT_EQ(left.armature[b], right.armature[b]);
            EXPECT_EQ(left.damping[b], right.damping[b]);
        }

        EXPECT_EQ(left.foot_in_calf.y, -right.foot_in_calf.y);
        EXPECT_EQ(left.foot_in_calf.z, right.foot_in_calf.z);
    }
}

TYPED_TEST(Models, TheCompositeMassIsTheMassOfTheRobotAtAnyPose)
{
    support::Generator g(1);
    float home[LEGS][3];

    TypeParam::home_joint_positions(home);

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const quadruped::State state = support::random_state_around(g, home, 0.8f, 0.0f);
        quadruped::LegTransforms transforms[LEGS];

        TypeParam::bodies().transforms(state.q, transforms);

        EXPECT_NEAR(TypeParam::bodies().mass_matrix(transforms).base.mass, TypeParam::total_mass(), 1e-4);
    }
}

TYPED_TEST(Models, MassMatrixColumnsAreTheInverseDynamicsOfAUnitAcceleration)
{
    support::Generator g(2);
    float home[LEGS][3];

    TypeParam::home_joint_positions(home);

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const quadruped::State state = support::random_state_around(g, home, 0.4f, 0.0f);
        quadruped::LegTransforms transforms[LEGS];
        float dense[NV][NV];

        TypeParam::bodies().transforms(state.q, transforms);
        support::to_dense(TypeParam::bodies().mass_matrix(transforms), dense);

        for (int j = 0; j < NV; ++j) {
            const quadruped::GeneralizedForce f = TypeParam::bodies().inverse_dynamics(transforms, state, peach::math::Vector3f::zero(), support::unit_acceleration(j), quadruped::ExternalForces::zero());
            float column[NV];

            f.to_array(column);

            for (int i = 0; i < NV; ++i) {
                EXPECT_TRUE(support::near(column[i], dense[i][j], 1e-4)) << "entry (" << i << ", " << j << "): " << column[i] << " against " << dense[i][j];
            }
        }
    }
}

TYPED_TEST(Models, MassMatrixIsPositiveDefiniteAndTheFactorSolvesTheSystem)
{
    support::Generator g(3);
    float home[LEGS][3];

    TypeParam::home_joint_positions(home);

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const quadruped::State state = support::random_state_around(g, home, 0.5f, 0.0f);
        quadruped::LegTransforms transforms[LEGS];
        float dense[NV][NV];

        TypeParam::bodies().transforms(state.q, transforms);

        const quadruped::MassMatrix mass = TypeParam::bodies().mass_matrix(transforms);

        support::to_dense(mass, dense);

        const quadruped::MassFactor factor = mass.factor();

        EXPECT_GT(factor.min_pivot(), 0.0f);

        const quadruped::GeneralizedForce f = support::random_generalized_force(g);
        float rhs[NV];
        float got[NV];

        f.to_array(rhs);
        factor.solve(f.base_force, f.tau).to_array(got);

        const std::vector<double> want = support::solve_dense(dense, std::vector<double>(rhs, rhs + NV));

        for (int i = 0; i < NV; ++i) {
            EXPECT_TRUE(support::near(got[i], want[i], 1e-3)) << "unknown " << i << ": " << got[i] << " against " << want[i];
        }
    }
}

TYPED_TEST(Models, ForwardDynamicsSolvesTheEquationOfMotion)
{
    support::Generator g(4);
    float home[LEGS][3];

    TypeParam::home_joint_positions(home);

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const quadruped::State state = support::random_state_around(g, home, 0.4f, 2.0f);
        const peach::math::Vector3f gravity = g.vector3(10.0f);
        quadruped::ExternalForces external = quadruped::ExternalForces::zero();
        float tau[LEGS][3];
        quadruped::LegTransforms transforms[LEGS];

        for (int l = 0; l < LEGS; ++l) {
            if (t % 2 == 1) {
                external.leg_forces[l][2] = peach::math::Force6f::from_point_force(TypeParam::bodies().legs[l].foot_in_calf, g.vector3(20.0f));
            }

            for (int j = 0; j < 3; ++j) {
                tau[l][j] = g.scalar(5.0f);
            }
        }

        const quadruped::GeneralizedAcceleration a = TypeParam::bodies().forward_dynamics(state, gravity, tau, external);

        TypeParam::bodies().transforms(state.q, transforms);

        const quadruped::GeneralizedForce f = TypeParam::bodies().inverse_dynamics(transforms, state, gravity, a, external);
        float base_force[6];

        f.base_force.to_array(base_force);

        for (int i = 0; i < 6; ++i) {
            EXPECT_NEAR(base_force[i], 0.0, 1e-2) << "base force " << i;
        }

        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                EXPECT_TRUE(support::near(f.tau[l][j], tau[l][j] - TypeParam::bodies().legs[l].damping[j] * state.qd[l][j], 1e-3)) << "leg " << l << " joint " << j;
            }
        }
    }
}

TYPED_TEST(Models, AStandingRobotHoldingItsHomePoseStaysUp)
{
    const quadruped::Model model = TypeParam::dynamics();
    const contact::HuntCrossley contact{};
    float home[LEGS][3];

    TypeParam::home_joint_positions(home);

    const float height = support::standing_height(model, home, TypeParam::total_mass(), contact);
    const quadruped::Command c = support::hold_home(home, 60.0f, 5.0f);
    quadruped::RobotState s = support::standing(model, home, TypeParam::total_mass(), contact);

    for (int step = 0; step < 500; ++step) {
        s = model.step(s, c, terrain::HeightPlane{}, contact, 0.002f).next;
    }

    EXPECT_GT(s.pose.position.z, 0.7f * height);
    EXPECT_LT(s.pose.position.z, 1.3f * height);
    EXPECT_NEAR(s.pose.position.x, 0.0f, 0.05f);
    EXPECT_NEAR(s.pose.position.y, 0.0f, 0.05f);
    EXPECT_GT(s.pose.orientation.to_world({0.0f, 0.0f, 1.0f}).z, 0.98f);
}
