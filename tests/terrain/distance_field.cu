
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include <cuda_runtime.h>

#include "peach_featherstone/contact/huntcrossley.cuh"
#include "peach_featherstone/quadruped.cuh"
#include "peach_featherstone/quadruped/models/unitree_go2.cuh"
#include "peach_featherstone/terrain.cuh"
#include "support/compare.cuh"
#include "support/device.cuh"
#include "support/generator.cuh"
#include "support/quadruped.cuh"


namespace fakes {

/// Terrain that every foot touches with 2 mm of penetration along one normal.
struct Touching {

    peach::math::Vector3f normal;

    __host__ __device__ peach::featherstone::terrain::HeightSample height(float, float) const { return {0.0f, normal}; }
    __host__ __device__ peach::featherstone::terrain::DistanceSample distance(peach::math::Vector3f center) const { return {center - normal * (0.02f), normal, 0.02f}; }
};


/// Contact model of height samples only.
struct HeightOnly {

    __host__ __device__ peach::featherstone::contact::Sample force(const peach::featherstone::terrain::HeightSample&, peach::math::Vector3f, peach::math::Vector3f, float, float, float) const { return {}; }
};

} // namespace fakes


namespace {

namespace contact = peach::featherstone::contact;
namespace terrain = peach::featherstone::terrain;
namespace quadruped = peach::featherstone::quadruped;

using peach::math::Vector3f;

constexpr std::size_t COLUMNS = 12;
constexpr std::size_t ROWS = 6;
constexpr float SPACING = 0.05f;
constexpr float RISE = 0.054f;
constexpr float RISER = 0.02f;
constexpr float RADIUS = 0.022f;
constexpr float FACE = 0.225f;
constexpr float Y = 0.12f;
constexpr float BOTTOM = -0.05f;
constexpr float VOXEL = 0.01f;
constexpr std::size_t LAYERS = 21;
constexpr float REACH = 0.03f;
constexpr float BAND = 0.05f;


/// Stair along x (or along y if transposed): low tread up to grid column 4, high tread from column 5, face at x = 0.225 m.
template <std::size_t VOXELS_X, std::size_t VOXELS_Y, std::size_t Z>
struct Stair {

    float heights[COLUMNS * ROWS];
    float points[terrain::HeightField::points_length(COLUMNS, ROWS)];
    float distances[VOXELS_X * VOXELS_Y * Z];
    terrain::DistanceField field;

    __host__ __device__ Stair(
        float voxel,
        bool transposed
    )
    {
        const std::size_t columns = transposed ? ROWS : COLUMNS;
        const std::size_t rows = transposed ? COLUMNS : ROWS;

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t column = 0; column < columns; ++column) {
                const std::size_t along = transposed ? row : column;
                heights[row * columns + column] = along >= 5 ? RISE : 0.0f;
            }
        }

        field = terrain::DistanceField::from_heights(heights, columns, rows, SPACING, 0.0f, 0.0f, RISER, BOTTOM, voxel, Z, REACH, points, distances);
    }
};

/// Stair with voxels of VOXEL (the larger of the two grid orientations).
using FineStair = Stair<56, 56, LAYERS>;

/// Stair with voxels of 2.5 cm, small enough to build in one device thread.
using CoarseStair = Stair<23, 23, 9>;


void expect_distance(
    const terrain::DistanceSample& c,
    Vector3f normal,
    float distance,
    double normal_tolerance,
    double distance_tolerance
)
{
    support::expect_near(c.normal, normal, normal_tolerance);
    EXPECT_NEAR(c.distance, distance, distance_tolerance);
}


/// Exact signed distance to the stair along x at (x, z), with the normal; false near the bisector of the corner, where the normal is not unique.
bool exact_stair(
    float x,
    float z,
    float& distance,
    Vector3f& normal
)
{
    if (x < FACE) {
        const float dx = FACE - x;

        if (z < 0.0f) { distance = z; normal = {0.0f, 0.0f, 1.0f}; return true; }
        if (z > RISE) {
            const float edge = std::sqrt(dx * dx + (z - RISE) * (z - RISE));
            if (z < edge) { distance = z; normal = {0.0f, 0.0f, 1.0f}; return std::fabs(z - edge) > 0.002f; }
            distance = edge;
            normal = {-dx / edge, 0.0f, (z - RISE) / edge};

            return std::fabs(z - edge) > 0.002f;
        }
        if (z < dx) { distance = z; normal = {0.0f, 0.0f, 1.0f}; }
        else { distance = dx; normal = {-1.0f, 0.0f, 0.0f}; }

        return std::fabs(z - dx) > 0.002f;
    }

    if (z < 0.0f) { return false; }

    distance = z - RISE;
    normal = {0.0f, 0.0f, 1.0f};

    if (z < RISE && x - FACE < RISE - z) { distance = -(x - FACE); normal = {-1.0f, 0.0f, 0.0f}; }

    return std::fabs((RISE - z) - (x - FACE)) > 0.002f;
}


/// Height of the tread at a point relative to the grid point (0, 0), for the brute force distance.
float brute_force_tread(
    const float* heights,
    std::size_t columns,
    std::size_t rows,
    float spacing,
    float riser,
    float x,
    float y
)
{
    const float u = peach::math::clamp(x / spacing, 0.0f, static_cast<float>(columns - 1));
    const float v = peach::math::clamp(y / spacing, 0.0f, static_cast<float>(rows - 1));
    std::size_t column = terrain::impl::grid_index(u);
    std::size_t row = terrain::impl::grid_index(v);

    column = column < columns - 2 ? column : columns - 2;
    row = row < rows - 2 ? row : rows - 2;

    const float h0 = heights[row * columns + column];
    const float h1 = heights[row * columns + column + 1];
    const float h2 = heights[(row + 1) * columns + column];
    const float h3 = heights[(row + 1) * columns + column + 1];
    const float fx = u - static_cast<float>(column);
    const float fy = v - static_cast<float>(row);
    const bool step_x = fabsf(h1 - h0) > riser || fabsf(h3 - h2) > riser;
    const bool step_y = fabsf(h2 - h0) > riser || fabsf(h3 - h1) > riser;
    const float gx = step_x ? (fx < 0.5f ? 0.0f : 1.0f) : fx;
    const float gy = step_y ? (fy < 0.5f ? 0.0f : 1.0f) : fy;

    return (1.0f - gx) * (1.0f - gy) * h0 + gx * (1.0f - gy) * h1 + (1.0f - gx) * gy * h2 + gx * gy * h3;
}


/// Distance to the terrain as square columns of width spacing / divisions, by a search over all columns within the band.
float brute_force_distance(
    const float* heights,
    std::size_t columns,
    std::size_t rows,
    float spacing,
    float riser,
    float b,
    peach::math::Vector3f p,
    int divisions
)
{
    const float s = spacing / static_cast<float>(divisions);
    const int count_x = static_cast<int>(columns - 1) * divisions;
    const int count_y = static_cast<int>(rows - 1) * divisions;
    const int first_x = std::max(0, static_cast<int>(floorf((p.x - b) / s)));
    const int last_x = std::min(count_x - 1, static_cast<int>(floorf((p.x + b) / s)));
    const int first_y = std::max(0, static_cast<int>(floorf((p.y - b) / s)));
    const int last_y = std::min(count_y - 1, static_cast<int>(floorf((p.y + b) / s)));
    float outside = b * b;
    float inside = b * b;

    for (int my = first_y; my <= last_y; ++my) {

        const float cy = (static_cast<float>(my) + 0.5f) * s;
        const float dy = fmaxf(fabsf(p.y - cy) - 0.5f * s, 0.0f);

        for (int mx = first_x; mx <= last_x; ++mx) {

            const float cx = (static_cast<float>(mx) + 0.5f) * s;
            const float dx = fmaxf(fabsf(p.x - cx) - 0.5f * s, 0.0f);
            const float horizontal = dx * dx + dy * dy;

            if (!(horizontal < b * b)) { continue; }

            const float top = brute_force_tread(heights, columns, rows, spacing, riser, cx, cy);
            const float above = fmaxf(p.z - top, 0.0f);
            const float below = fmaxf(top - p.z, 0.0f);

            outside = fminf(outside, horizontal + above * above);
            inside = fminf(inside, horizontal + below * below);
        }
    }

    return sqrtf(outside) - sqrtf(inside);
}


struct Point {

    float x;
    float z;
    bool transposed;
};


struct EvaluateClosest {

    __host__ __device__ void operator()(
        const Point& p,
        float* out
    ) const
    {
        const CoarseStair s(0.025f, p.transposed);
        const Vector3f center = p.transposed ? Vector3f{Y, p.x, p.z} : Vector3f{p.x, Y, p.z};
        const terrain::DistanceSample c = s.field.distance(center);

        out[0] = c.point.x;
        out[1] = c.point.y;
        out[2] = c.point.z;
        out[3] = c.normal.x;
        out[4] = c.normal.y;
        out[5] = c.normal.z;
        out[6] = c.distance;
    }
};

template <typename T, typename C>
concept Steps =
    requires(
        const quadruped::Model& model,
        const quadruped::RobotState& s,
        const quadruped::Command& command,
        const T& terrain,
        const C& contact
    )
    {
        model.step(s, command, terrain, contact, 0.01f);
    };

} // namespace


static_assert(Steps<terrain::DistanceField, contact::HuntCrossley> && Steps<terrain::HeightField, contact::HuntCrossley> && Steps<terrain::HeightPlane, fakes::HeightOnly>);
static_assert(!Steps<terrain::DistanceField, fakes::HeightOnly>);
static_assert(peach::featherstone::DistanceTerrainModel<terrain::DistanceField>);
static_assert(!peach::featherstone::DistanceTerrainModel<terrain::HeightField> && !peach::featherstone::DistanceTerrainModel<terrain::HeightPlane>);


TEST(DistanceField, AFlatTerrainGivesTheExactDistanceAndAnUpNormal)
{
    support::Generator g(3);
    std::vector<float> heights(COLUMNS * ROWS, 0.03f);
    std::vector<float> points(terrain::HeightField::points_length(COLUMNS, ROWS));
    std::vector<float> distances(terrain::DistanceField::distances_length(COLUMNS, ROWS, SPACING, VOXEL, LAYERS));
    const terrain::DistanceField f = terrain::DistanceField::from_heights(heights.data(), COLUMNS, ROWS, SPACING, 0.0f, 0.0f, RISER, BOTTOM, VOXEL, LAYERS, REACH, points.data(), distances.data());

    for (int i = 0; i < 200; ++i) {
        const Vector3f center{g.positive(0.0f, 0.55f), g.positive(0.0f, 0.25f), g.positive(0.0f, 0.06f)};
        const terrain::DistanceSample c = f.distance(center);

        EXPECT_NEAR(c.distance, center.z - 0.03f, 1e-5);
        support::expect_near(c.normal, {0.0f, 0.0f, 1.0f}, 1e-5);
    }
}

TEST(DistanceField, SampleIsTheSampleOfTheHeightField)
{
    const FineStair s(VOXEL, false);

    for (const float x : {0.1f, 0.2f, FACE, 0.3f}) {
        const terrain::HeightSample a = s.field.height(x, Y);
        const terrain::HeightSample b = s.field.field.height(x, Y);

        EXPECT_EQ(a.height, b.height);
        support::expect_near(a.normal, b.normal, 0.0);
    }
}

TEST(DistanceField, TreadsAwayFromTheStepAreFlat)
{
    const FineStair s(VOXEL, false);

    expect_distance(s.field.distance({0.10f, Y, 0.03f}), {0.0f, 0.0f, 1.0f}, 0.03f, 1e-5, 1e-5);
    expect_distance(s.field.distance({0.40f, Y, RISE + 0.03f}), {0.0f, 0.0f, 1.0f}, 0.03f, 1e-5, 1e-5);
}

TEST(DistanceField, ASphereOnTheLowSideTouchesTheVerticalFace)
{
    const FineStair s(VOXEL, false);

    expect_distance(s.field.distance({FACE - 0.01f, Y, 0.04f}), {-1.0f, 0.0f, 0.0f}, 0.01f, 0.05, 0.3 * VOXEL);
}

TEST(DistanceField, ASphereAboveTheStepTouchesTheEdge)
{
    const FineStair s(VOXEL, false);
    const float k = 1.0f / std::sqrt(2.0f);

    expect_distance(s.field.distance({FACE - 0.01f, Y, RISE + 0.01f}), {-k, 0.0f, k}, 0.01f * std::sqrt(2.0f), 0.1, 0.3 * VOXEL);
}

TEST(DistanceField, TheDistanceNearTheStepIsWithinAThirdOfAVoxel)
{
    const FineStair s(VOXEL, false);

    for (float x = 0.12f; x < 0.33f; x += 0.0013f) {
        for (float z = -0.01f; z < 0.09f; z += 0.0011f) {
            float distance;
            Vector3f normal;

            if (!exact_stair(x, z, distance, normal) || std::fabs(distance) > RADIUS) { continue; }

            EXPECT_NEAR(s.field.distance({x, Y, z}).distance, distance, VOXEL / 3.0f) << "at x " << x << ", z " << z;
        }
    }
}

TEST(DistanceField, AStepAlongYGivesTheSameContacts)
{
    const FineStair sx(VOXEL, false);
    const FineStair sy(VOXEL, true);

    for (const float x : {0.10f, 0.20f, FACE - 0.01f, FACE + 0.005f, 0.40f}) {
        for (const float z : {0.01f, 0.04f, RISE + 0.01f, RISE + 0.02f}) {
            const terrain::DistanceSample a = sx.field.distance({x, Y, z});
            const terrain::DistanceSample b = sy.field.distance({Y, x, z});

            EXPECT_NEAR(a.distance, b.distance, 1e-5) << "at x " << x << ", z " << z;
            EXPECT_NEAR(a.normal.x, b.normal.y, 1e-5);
            EXPECT_NEAR(a.normal.y, b.normal.x, 1e-5);
            EXPECT_NEAR(a.normal.z, b.normal.z, 1e-5);
        }
    }
}

TEST(DistanceField, DeviceResultsMatchTheHost)
{
    support::Generator g(5);
    std::vector<Point> inputs;

    for (int i = 0; i < support::SAMPLES; ++i) {
        inputs.push_back({g.positive(0.0f, 0.5f), g.positive(-0.01f, 0.1f), i % 2 == 1});
    }

    support::expect_device_matches_host<EvaluateClosest>(inputs, 7, 1e-5);
}

TEST(DistanceField, HuntCrossleyPushesAToeBackFromTheFace)
{
    const FineStair s(VOXEL, false);
    const Vector3f center{FACE - RADIUS + 0.002f, Y, 0.035f};
    const contact::Sample c = contact::HuntCrossley{}.force(s.field.distance(center), center, Vector3f::zero(), RADIUS, 5.0f, 0.002f);

    EXPECT_TRUE(c.active);
    EXPECT_NEAR(c.penetration, 0.002f, 0.3 * VOXEL);
    EXPECT_LT(c.force.x, 0.0f);
    EXPECT_NEAR(c.force.z, 0.0f, 0.05f * std::fabs(c.force.x));
}

TEST(DistanceField, HuntCrossleyGivesTheSameContactForASampleAndItsClosestPoint)
{
    const terrain::HeightPlane plane{0.0f, 0.1f, 0.05f};
    const Vector3f center{0.3f, -0.2f, 0.04f};
    const Vector3f velocity{0.2f, 0.1f, -0.3f};
    const terrain::HeightSample s = plane.height(center.x, center.y);
    const terrain::DistanceSample closest{{center.x, center.y, s.height}, s.normal, (center.z - s.height) * s.normal.z};
    const contact::Sample a = contact::HuntCrossley{}.force(s, center, velocity, 0.05f, 5.0f, 0.002f);
    const contact::Sample b = contact::HuntCrossley{}.force(closest, center, velocity, 0.05f, 5.0f, 0.002f);

    EXPECT_EQ(a.penetration, b.penetration);
    support::expect_near(a.force, b.force, 0.0);
    support::expect_near(a.point, b.point, 0.0);
}

TEST(DistanceField, ARobotFarFromTheStepStepsAsOnFlatGround)
{
    const std::size_t columns = 80;
    const std::size_t rows = 40;
    const float voxel = 0.025f;
    const std::size_t layers = 13;
    std::vector<float> heights(columns * rows);
    std::vector<float> points(terrain::HeightField::points_length(columns, rows));
    std::vector<float> distances(terrain::DistanceField::distances_length(columns, rows, SPACING, voxel, layers));

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            heights[row * columns + column] = column >= 60 ? RISE : 0.0f;
        }
    }

    const terrain::DistanceField field = terrain::DistanceField::from_heights(heights.data(), columns, rows, SPACING, -1.5f, -1.0f, RISER, -0.1f, voxel, layers, RADIUS, points.data(), distances.data());
    const quadruped::Model model = quadruped::unitree_go2::dynamics();
    const quadruped::RobotState s = support::standing(model);
    const quadruped::Command command = support::hold_home(60.0f, 5.0f);
    const quadruped::Model a_model = model.with_implicit_contact(s.state.q, 0.01f, 5.0f);
    const quadruped::Model b_model = model.with_implicit_distance_contact(s.state.q, 0.01f, 5.0f);
    const quadruped::Step a = a_model.step(s, command, terrain::HeightPlane{}, contact::HuntCrossley{}, 0.01f);
    const quadruped::Step b = b_model.step(s, command, field, contact::HuntCrossley{}, 0.01f);

    support::expect_near(a.next.state.base_velocity.linear, b.next.state.base_velocity.linear, 1e-4);
    support::expect_near(a.next.state.base_velocity.angular, b.next.state.base_velocity.angular, 1e-4);

    for (int l = 0; l < quadruped::LEGS; ++l) {
        EXPECT_EQ(a.contacts[l].active, b.contacts[l].active) << "leg " << l;
        support::expect_near(a.contacts[l].force, b.contacts[l].force, 1e-3 * a.contacts[l].force.norm());
    }
}

TEST(DistanceField, TheVerticalFootInverseMassIsThatOfTheHeightContact)
{
    const quadruped::Model model = quadruped::unitree_go2::dynamics();
    const quadruped::RobotState s = support::standing(model);
    const quadruped::Model a = model.with_implicit_contact(s.state.q, 0.01f, 5.0f);
    const quadruped::Model b = model.with_implicit_distance_contact(s.state.q, 0.01f, 5.0f);

    for (int l = 0; l < quadruped::LEGS; ++l) {
        EXPECT_EQ(a.foot_inverse_mass[l], b.foot_inverse_mass[l]) << "leg " << l;
        EXPECT_EQ(a.foot_inverse_mass_matrix[l].xx, 0.0f);
    }
}

TEST(DistanceField, TheFootInverseMassAlongAnyNormalMatchesADenseSolve)
{
    const float h = 0.01f;
    const float kd = 5.0f;
    const quadruped::Model model = quadruped::unitree_go2::dynamics();
    const quadruped::RobotState s = support::standing(model);
    quadruped::LegTransforms transforms[quadruped::LEGS];
    peach::math::Symmetric3f inverse_mass[quadruped::LEGS];
    float dense[quadruped::NV][quadruped::NV];

    model.foot_inverse_mass_matrices(s.state.q, h, kd, inverse_mass);
    model.bodies.transforms(s.state.q, transforms);
    support::to_dense(model.bodies.mass_matrix(transforms), dense);

    for (int l = 0; l < quadruped::LEGS; ++l) {
        for (int j = 0; j < 3; ++j) { dense[6 + 3 * l + j][6 + 3 * l + j] += h * (model.bodies.legs[l].damping[j] + kd); }
    }

    support::Generator g(13);

    for (int i = 0; i < 40; ++i) {
        const int l = i % quadruped::LEGS;
        const Vector3f v = g.vector3(1.0f);
        const Vector3f n = v * (1.0f / std::sqrt(v.norm_squared()));
        Vector3f columns[3];
        const Vector3f p = quadruped::foot_jacobian(model.bodies.legs[l], transforms[l], columns);
        const Vector3f moment = p.cross(n);
        std::vector<double> f(quadruped::NV, 0.0);

        f[0] = moment.x; f[1] = moment.y; f[2] = moment.z;
        f[3] = n.x; f[4] = n.y; f[5] = n.z;
        for (int j = 0; j < 3; ++j) { f[6 + 3 * l + j] = columns[j].dot(n); }

        const std::vector<double> a = support::solve_dense(dense, f);
        double expected = 0.0;
        for (int j = 0; j < quadruped::NV; ++j) { expected += a[j] * f[j]; }

        EXPECT_NEAR(n.dot(inverse_mass[l].multiply_vector3(n)), expected, 1e-3 * expected) << "leg " << l;
    }
}

TEST(DistanceField, TheContactForceTurnsWithTheRobotAndTheTerrain)
{
    const quadruped::Model base = quadruped::unitree_go2::dynamics();
    quadruped::RobotState s = support::standing(base);
    const quadruped::Model model = base.with_implicit_distance_contact(s.state.q, 0.01f, 5.0f);
    const quadruped::Command command = support::hold_home(60.0f, 5.0f);
    const float k = std::sqrt(0.5f);
    const peach::math::Quaternionf yaw{k, 0.0f, 0.0f, k};
    const Vector3f n{-k, 0.0f, k};

    s.state.base_velocity.linear = {0.5f, 0.0f, -0.5f};
    const quadruped::Step a = model.step(s, command, fakes::Touching{n}, contact::HuntCrossley{}, 0.01f);
    s.pose.orientation = yaw;
    const quadruped::Step b = model.step(s, command, fakes::Touching{yaw.to_world(n)}, contact::HuntCrossley{}, 0.01f);

    for (int l = 0; l < quadruped::LEGS; ++l) {
        ASSERT_TRUE(a.contacts[l].active);
        support::expect_near(b.contacts[l].force, yaw.to_world(a.contacts[l].force), 1e-4 * a.contacts[l].force.norm());
    }
}

TEST(DistanceField, PlanesAreExact)
{
    const std::size_t size = 24;
    const float bottom = -0.1f;
    const std::size_t layers = 65;
    support::Generator g(15);

    for (const float voxel : {0.01f, 0.02f, 0.025f}) {
        for (const Vector3f slope : {Vector3f{0.1f, 0.0f, 0.0f}, Vector3f{0.39f, 0.0f, 0.0f}, Vector3f{0.0f, -0.3f, 0.0f}, Vector3f{0.25f, 0.2f, 0.0f}}) {
            std::vector<float> heights(size * size);
            std::vector<float> points(terrain::HeightField::points_length(size, size));
            std::vector<float> distances(terrain::DistanceField::distances_length(size, size, SPACING, voxel, layers));
            const auto plane = [&](float x, float y) { return 0.36f * (slope.y < 0.0f) + slope.x * x + slope.y * y; };

            for (std::size_t row = 0; row < size; ++row) {
                for (std::size_t column = 0; column < size; ++column) {
                    heights[row * size + column] = plane(static_cast<float>(column) * SPACING, static_cast<float>(row) * SPACING);
                }
            }

            const terrain::DistanceField f = terrain::DistanceField::from_heights(heights.data(), size, size, SPACING, 0.0f, 0.0f, RISER, bottom, voxel, layers, RADIUS, points.data(), distances.data());
            const float scale = 1.0f / std::sqrt(1.0f + slope.norm_squared());

            for (int i = 0; i < 500; ++i) {
                const float x = g.positive(0.1f, 1.0f);
                const float y = g.positive(0.1f, 1.0f);
                const float distance = g.positive(-0.01f, RADIUS);
                const Vector3f center{x, y, plane(x, y) + distance / scale};

                if (center.z > bottom + static_cast<float>(layers - 1) * voxel) { continue; }

                expect_distance(f.distance(center), {-slope.x * scale, -slope.y * scale, scale}, distance, 1e-3, 1e-5);
            }
        }
    }
}

TEST(DistanceField, ATerrainOutsideTheLayersKeepsItsHeight)
{
    for (const float height : {-0.4f, -0.12f, -0.06f, 0.151f, 0.17f, 0.21f, 0.6f}) {
        std::vector<float> heights(COLUMNS * ROWS, height);
        std::vector<float> points(terrain::HeightField::points_length(COLUMNS, ROWS));
        std::vector<float> distances(terrain::DistanceField::distances_length(COLUMNS, ROWS, SPACING, VOXEL, LAYERS));
        const terrain::DistanceField f = terrain::DistanceField::from_heights(heights.data(), COLUMNS, ROWS, SPACING, 0.0f, 0.0f, RISER, BOTTOM, VOXEL, LAYERS, RADIUS, points.data(), distances.data());

        for (const float distance : {-0.002f, 0.01f, RADIUS}) {
            expect_distance(f.distance({0.2f, Y, height + distance}), {0.0f, 0.0f, 1.0f}, distance, 1e-5, 1e-5);
        }

        for (float z = height + RADIUS + 0.001f; z < height + 1.0f; z += 0.007f) {
            EXPECT_GT(f.distance({0.2f, Y, z}).distance, RADIUS) << "height " << height << ", z " << z;
        }
    }
}

TEST(DistanceField, TheDistancesMatchABruteForceSearch)
{
    const std::size_t columns = 24;
    const std::size_t rows = 24;
    support::Generator g(9);
    std::vector<float> straight(columns * rows), diagonal(columns * rows), rough(columns * rows);

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            const float x = static_cast<float>(column) * SPACING;
            const float y = static_cast<float>(row) * SPACING;
            straight[row * columns + column] = std::floor(x / 0.35f) * RISE;
            diagonal[row * columns + column] = std::floor((x + y) / 0.35f) * RISE;
            rough[row * columns + column] = g.positive(-0.01f, 0.01f);
        }
    }

    for (const auto* heights : {&straight, &diagonal, &rough}) {
        double largest = 0.0;

        for (int i = 0; i < 2000; ++i) {
            const Vector3f p{g.positive(0.1f, 1.05f), g.positive(0.1f, 1.05f), g.positive(-0.05f, 0.3f)};
            const float exact = brute_force_distance(heights->data(), columns, rows, SPACING, RISER, BAND, p, heights == &rough ? 100 : 10);
            const float fast = terrain::DistanceField::signed_distance(heights->data(), columns, rows, SPACING, RISER, BAND, p);

            largest = std::max(largest, static_cast<double>(std::fabs(fast - exact)));
        }

        EXPECT_LT(largest, heights == &rough ? 2e-3 : 1e-5);
    }
}

TEST(DistanceField, TheDeviceBuildMatchesTheHostBuild)
{
    const std::size_t columns = 24;
    const std::size_t rows = 20;
    const float voxel = 0.02f;
    const std::size_t layers = 16;
    support::Generator g(11);
    std::vector<float> heights(columns * rows);

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            heights[row * columns + column] = std::floor(static_cast<float>(column) * SPACING / 0.35f) * RISE + g.positive(-0.005f, 0.005f);
        }
    }

    const std::size_t points_length = terrain::HeightField::points_length(columns, rows);
    const std::size_t distances_length = terrain::DistanceField::distances_length(columns, rows, SPACING, voxel, layers);
    std::vector<float> host_points(points_length), host_distances(distances_length);
    const terrain::DistanceField host = terrain::DistanceField::from_heights(heights.data(), columns, rows, SPACING, 0.1f, -0.2f, RISER, BOTTOM, voxel, layers, REACH, host_points.data(), host_distances.data());

    float* device_heights = nullptr;
    float* device_points = nullptr;
    float* device_distances = nullptr;
    ASSERT_EQ(cudaMalloc(&device_heights, heights.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_points, points_length * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_distances, distances_length * sizeof(float)), cudaSuccess);
    cudaMemcpy(device_heights, heights.data(), heights.size() * sizeof(float), cudaMemcpyHostToDevice);

    const terrain::DistanceField device = terrain::build_on_device(device_heights, columns, rows, SPACING, 0.1f, -0.2f, RISER, BOTTOM, voxel, layers, REACH, device_points, device_distances);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> points(points_length), distances(distances_length);
    cudaMemcpy(points.data(), device_points, points_length * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(distances.data(), device_distances, distances_length * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(device_heights);
    cudaFree(device_points);
    cudaFree(device_distances);

    EXPECT_EQ(device.voxels_x, host.voxels_x);
    EXPECT_EQ(device.voxels_y, host.voxels_y);
    EXPECT_EQ(device.field.origin[0], host.field.origin[0]);
    EXPECT_EQ(device.field.origin[1], host.field.origin[1]);

    for (std::size_t i = 0; i < points_length; ++i) { ASSERT_NEAR(points[i], host_points[i], 1e-6) << "point value " << i; }
    for (std::size_t i = 0; i < distances_length; ++i) { ASSERT_NEAR(distances[i], host_distances[i], 1e-5) << "voxel " << i; }
}
