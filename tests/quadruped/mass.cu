
#include <gtest/gtest.h>

#include <cmath>

#include "peach_featherstone/quadruped.cuh"
#include "peach_featherstone/quadruped/models/unitree_go2.cuh"
#include "support/compare.cuh"
#include "support/generator.cuh"
#include "support/quadruped.cuh"


namespace {

namespace quadruped = peach::featherstone::quadruped;
namespace go2 = quadruped::unitree_go2;

using quadruped::LEGS;
using quadruped::NV;

} // namespace


TEST(Mass, SolutionSatisfiesTheSystem)
{
    support::Generator g(2);

    for (int t = 0; t < support::QUADRUPED_TRIALS; ++t) {
        const quadruped::State state = support::random_state(g, 0.5f, 0.0f);
        quadruped::LegTransforms transforms[LEGS];
        float dense[NV][NV];

        go2::BODIES.transforms(state.q, transforms);

        const quadruped::MassMatrix mass = go2::BODIES.mass_matrix(transforms);

        support::to_dense(mass, dense);

        const quadruped::GeneralizedForce f = support::random_generalized_force(g);
        float rhs[NV];
        float a[NV];

        f.to_array(rhs);
        mass.factor().solve(f.base_force, f.tau).to_array(a);

        for (int i = 0; i < NV; ++i) {
            double row = 0.0;

            for (int j = 0; j < NV; ++j) {
                row += static_cast<double>(dense[i][j]) * a[j];
            }

            EXPECT_TRUE(support::near(row, rhs[i], 1e-3)) << "row " << i;
        }
    }
}

TEST(Mass, PivotsAreFoundInTheLegsAndTheBase)
{
    support::Generator g(3);
    const quadruped::State state = support::random_state(g, 0.3f, 0.0f);
    quadruped::LegTransforms transforms[LEGS];

    go2::BODIES.transforms(state.q, transforms);

    const quadruped::MassFactor factor = go2::BODIES.mass_matrix(transforms).factor();
    float smallest = factor.base.pivot(0);

    for (int i = 1; i < 6; ++i) {
        smallest = std::fmin(smallest, factor.base.pivot(i));
    }

    for (const quadruped::LegFactor& leg : factor.legs) {
        for (const float d : leg.ldl.pivots) {
            smallest = std::fmin(smallest, d);
        }
    }

    EXPECT_EQ(factor.min_pivot(), smallest);
    EXPECT_GT(smallest, 0.0f);
}

TEST(Mass, ArmatureRaisesTheJointBlockDiagonal)
{
    support::Generator g(4);
    const quadruped::State state = support::random_state(g, 0.3f, 0.0f);
    quadruped::LegTransforms transforms[LEGS];
    quadruped::Bodies heavy = go2::BODIES;

    for (int l = 0; l < LEGS; ++l) {
        for (int j = 0; j < 3; ++j) {
            heavy.legs[l].armature[j] += 1.0f;
        }
    }

    heavy.transforms(state.q, transforms);

    const quadruped::MassMatrix a = go2::BODIES.mass_matrix(transforms);
    const quadruped::MassMatrix b = heavy.mass_matrix(transforms);

    for (int l = 0; l < LEGS; ++l) {
        EXPECT_NEAR(b.legs[l].xx - a.legs[l].xx, 1.0f, 1e-5);
        EXPECT_NEAR(b.legs[l].yy - a.legs[l].yy, 1.0f, 1e-5);
        EXPECT_NEAR(b.legs[l].zz - a.legs[l].zz, 1.0f, 1e-5);
        EXPECT_NEAR(b.legs[l].xy, a.legs[l].xy, 1e-5);
    }
}
