
#include <gtest/gtest.h>

#include <cmath>

#include "peach_featherstone/contact/adjoint/huntcrossley.cuh"
#include "peach_featherstone/contact/huntcrossley.cuh"
#include "peach_featherstone/terrain.cuh"
#include "support/generator.cuh"


namespace {

namespace contact = peach::featherstone::contact;
namespace terrain = peach::featherstone::terrain;

using peach::math::Vector3f;

constexpr int TRIALS = 200;
constexpr int INPUTS = 10;
constexpr int OUTPUTS = 10;
constexpr float RADIUS = 0.022f;
constexpr float INVERSE_MASS = 0.5f;
constexpr float H = 0.0025f;

const contact::HuntCrossley MODEL{26500.0f, 5.0f, 0.8f, 0.1f, 1e-4f};


/// Inputs of the force as 10 floats : distance, normal 3, center 3, velocity 3.
struct Input {
    float values[INPUTS];
};


/// Returns the contact sample of the inputs.
contact::Sample sample(
    const Input& in
)
{
    const float* v = in.values;
    const terrain::DistanceSample surface{Vector3f::zero(), {v[1], v[2], v[3]}, v[0]};

    return MODEL.force(surface, {v[4], v[5], v[6]}, {v[7], v[8], v[9]}, RADIUS, INVERSE_MASS, H);
}


/// Returns u^T of the sample : force 3, point 3, normal 3, penetration 1.
double objective(
    const Input& in,
    const float (&u)[OUTPUTS]
)
{
    const contact::Sample s = sample(in);

    return static_cast<double>(s.force.dot({u[0], u[1], u[2]})) + s.point.dot({u[3], u[4], u[5]}) + s.normal.dot({u[6], u[7], u[8]}) + u[9] * s.penetration;
}


/// Returns the gradients of the adjoint as 10 floats in the order of the inputs.
void gradients(
    const Input& in,
    const float (&u)[OUTPUTS],
    float* out
)
{
    const float* v = in.values;
    const terrain::DistanceSample surface{Vector3f::zero(), {v[1], v[2], v[3]}, v[0]};
    const contact::Sample sample_gradient{{u[0], u[1], u[2]}, {u[3], u[4], u[5]}, {u[6], u[7], u[8]}, u[9], false};
    terrain::DistanceSample surface_gradient{Vector3f::zero(), Vector3f::zero(), 0.0f};
    Vector3f center_gradient = Vector3f::zero();
    Vector3f velocity_gradient = Vector3f::zero();

    contact::adjoint::force(MODEL, surface, {v[4], v[5], v[6]}, {v[7], v[8], v[9]}, RADIUS, INVERSE_MASS, H, sample_gradient, surface_gradient, center_gradient, velocity_gradient);

    const float values[INPUTS] = {
        surface_gradient.distance, surface_gradient.normal.x, surface_gradient.normal.y, surface_gradient.normal.z,
        center_gradient.x, center_gradient.y, center_gradient.z, velocity_gradient.x, velocity_gradient.y, velocity_gradient.z
    };

    for (int i = 0; i < INPUTS; ++i) {
        out[i] = values[i];
    }
}


/// Returns random inputs of an active contact with a unit normal.
Input random_input(
    support::Generator& g
)
{
    const Vector3f n{g.scalar(0.3f), g.scalar(0.3f), 1.0f};
    const float k = 1.0f / sqrtf(n.norm_squared());

    return {{RADIUS - g.positive(0.0005f, 0.01f), n.x * k, n.y * k, n.z * k, g.scalar(1.0f), g.scalar(1.0f), g.scalar(0.1f), g.scalar(1.0f), g.scalar(1.0f), g.scalar(0.3f)}};
}

} // namespace


TEST(HuntCrossleyAdjoint, ActiveForceMatchesCentralDifferences)
{
    support::Generator g(71);
    int checked = 0;

    for (int t = 0; t < TRIALS; ++t) {
        const Input in = random_input(g);
        float u[OUTPUTS];
        float analytic[INPUTS];

        for (int i = 0; i < OUTPUTS; ++i) {
            u[i] = g.scalar(1.0f);
        }

        if (!sample(in).active || sample(in).force.norm_squared() == 0.0f) {
            continue;
        }

        gradients(in, u, analytic);

        for (int i = 0; i < INPUTS; ++i) {
            const float step = i == 0 ? 2e-5f : 1e-4f;
            Input plus = in;
            Input minus = in;

            plus.values[i] += step;
            minus.values[i] -= step;

            if (sample(plus).force.norm_squared() == 0.0f || sample(minus).force.norm_squared() == 0.0f) {
                continue;
            }

            const double numeric = (objective(plus, u) - objective(minus, u)) / (2.0 * step);

            EXPECT_NEAR(analytic[i], numeric, 5e-2 + 2e-3 * std::fabs(numeric)) << "trial " << t << ", input " << i;
        }

        ++checked;
    }

    EXPECT_GT(checked, TRIALS / 2);
}

TEST(HuntCrossleyAdjoint, InactiveContactOnlyPassesThePointAndTheNormal)
{
    const Input in{{RADIUS + 0.01f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.05f, 0.3f, 0.0f, -0.5f}};
    const float u[OUTPUTS] = {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f};
    float analytic[INPUTS];

    gradients(in, u, analytic);

    EXPECT_FALSE(sample(in).active);
    EXPECT_FLOAT_EQ(analytic[0], 0.0f);
    EXPECT_FLOAT_EQ(analytic[1], 0.5f);

    for (int i = 4; i < INPUTS; ++i) {
        EXPECT_FLOAT_EQ(analytic[i], 0.0f) << "input " << i;
    }
}

TEST(HuntCrossleyAdjoint, ZeroSlipGivesAFiniteGradient)
{
    const Input in{{RADIUS - 0.002f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.02f, 0.0f, 0.0f, -0.1f}};
    const float u[OUTPUTS] = {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float analytic[INPUTS];

    gradients(in, u, analytic);

    for (int i = 0; i < INPUTS; ++i) {
        EXPECT_TRUE(std::isfinite(analytic[i])) << "input " << i;
    }
}
