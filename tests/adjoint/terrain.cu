
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "peach_featherstone/adjoint/terrain.cuh"
#include "peach_featherstone/terrain.cuh"
#include "support/generator.cuh"


namespace {

namespace terrain = peach::featherstone::terrain;

using peach::math::Vector3f;

constexpr std::size_t VOXELS = 6;
constexpr std::size_t LAYERS = 6;
constexpr float VOXEL = 0.01f;
constexpr float BOTTOM = -0.02f;
constexpr float STEP = 1e-5f;
constexpr int TRIALS = 200;


/// Distance field with a slope along z and noise, so that its Hessian is not zero.
struct Field {

    std::vector<float> distances;
    terrain::DistanceField field;
};


/// Returns a random field of 6 x 6 x 6 voxels.
Field random_field(
    support::Generator& g
)
{
    Field f{std::vector<float>(VOXELS * VOXELS * LAYERS), {}};

    for (std::size_t z = 0; z < LAYERS; ++z) {
        for (std::size_t i = 0; i < VOXELS * VOXELS; ++i) {
            f.distances[z * VOXELS * VOXELS + i] = BOTTOM + static_cast<float>(z) * VOXEL + g.scalar(0.004f);
        }
    }

    f.field = terrain::DistanceField{terrain::HeightField{{0.0f, 0.0f}, 0.05f, 2, 2, nullptr}, BOTTOM, VOXEL, VOXELS, VOXELS, LAYERS, f.distances.data()};

    return f;
}


/// Returns u^T of the sample : point 3, normal 3, distance 1.
double objective(
    const terrain::DistanceField& field,
    Vector3f center,
    const float (&u)[7]
)
{
    const terrain::DistanceSample s = field.distance(center);

    return static_cast<double>(s.point.dot({u[0], u[1], u[2]})) + s.normal.dot({u[3], u[4], u[5]}) + u[6] * s.distance;
}


/// Returns true if a voxel coordinate is at least `margin` away from a cell boundary.
bool away_from_boundary(
    float coordinate,
    float margin
)
{
    const float fraction = coordinate - floorf(coordinate);

    return fraction > margin && fraction < 1.0f - margin;
}

} // namespace


TEST(TerrainAdjoint, DistanceSampleMatchesCentralDifferences)
{
    support::Generator g(61);
    const Field f = random_field(g);
    int checked = 0;

    for (int t = 0; t < TRIALS; ++t) {
        const Vector3f center{g.positive(-0.01f, 0.06f), g.positive(-0.01f, 0.06f), g.positive(-0.03f, 0.04f)};
        const float u_coordinate = center.x / VOXEL;
        const float v_coordinate = center.y / VOXEL;
        const float w_coordinate = (center.z - BOTTOM) / VOXEL;

        if (!away_from_boundary(u_coordinate, 0.01f) || !away_from_boundary(v_coordinate, 0.01f) || !away_from_boundary(w_coordinate, 0.01f)) {
            continue;
        }

        float u[7];

        for (int i = 0; i < 7; ++i) {
            u[i] = g.scalar(1.0f);
        }

        Vector3f center_gradient = Vector3f::zero();

        terrain::adjoint::distance(f.field, center, {{u[0], u[1], u[2]}, {u[3], u[4], u[5]}, u[6]}, center_gradient);

        for (int i = 0; i < 3; ++i) {
            Vector3f plus = center;
            Vector3f minus = center;

            (&plus.x)[i] += STEP;
            (&minus.x)[i] -= STEP;

            const double numeric = (objective(f.field, plus, u) - objective(f.field, minus, u)) / (2.0 * STEP);

            EXPECT_NEAR(center_gradient[i], numeric, 2e-2 + 2e-3 * std::fabs(numeric)) << "trial " << t << ", axis " << i;
        }

        ++checked;
    }

    EXPECT_GT(checked, TRIALS / 2);
}

TEST(TerrainAdjoint, DistanceAboveTheFieldGrowsWithASlopeOfOne)
{
    support::Generator g(62);
    const Field f = random_field(g);
    const Vector3f center{0.025f, 0.025f, 0.2f};
    Vector3f center_gradient = Vector3f::zero();

    terrain::adjoint::distance(f.field, center, {Vector3f::zero(), Vector3f::zero(), 1.0f}, center_gradient);

    EXPECT_FLOAT_EQ(center_gradient.z, 1.0f);
}

TEST(TerrainAdjoint, ClampedHorizontalCoordinatesHaveNoGradient)
{
    support::Generator g(63);
    const Field f = random_field(g);
    const Vector3f center{-0.05f, 0.08f, 0.01f};
    Vector3f center_gradient = Vector3f::zero();

    terrain::adjoint::distance(f.field, center, {Vector3f::zero(), {1.0f, 1.0f, 1.0f}, 1.0f}, center_gradient);

    EXPECT_FLOAT_EQ(center_gradient.x, 0.0f);
    EXPECT_FLOAT_EQ(center_gradient.y, 0.0f);
}
