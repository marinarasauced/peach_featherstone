
#include <gtest/gtest.h>

#include <limits>
#include <vector>

#include "peach_featherstone/terrain.cuh"
#include "support/compare.cuh"


namespace {

namespace terrain = peach::featherstone::terrain;

constexpr std::size_t COLUMNS = 4;
constexpr std::size_t ROWS = 3;
constexpr float SPACING = 0.5f;


struct Field {

    std::vector<float> heights;
    std::vector<float> points;
    terrain::HeightField field;
};


Field sloped_field(
    const terrain::HeightPlane& plane
)
{
    Field f{std::vector<float>(COLUMNS * ROWS), std::vector<float>(terrain::HeightField::points_length(COLUMNS, ROWS)), {}};

    for (std::size_t row = 0; row < ROWS; ++row) {
        for (std::size_t column = 0; column < COLUMNS; ++column) {
            f.heights[row * COLUMNS + column] = plane.height(SPACING * static_cast<float>(column), SPACING * static_cast<float>(row)).height;
        }
    }

    f.field = terrain::HeightField::from_heights(f.heights.data(), COLUMNS, ROWS, SPACING, 0.0f, 0.0f, f.points.data());

    return f;
}

} // namespace


TEST(HeightPlane, NormalIsAUnitVectorAgainstTheSlopes)
{
    const terrain::HeightSample s = terrain::HeightPlane{0.1f, 0.2f, -0.3f}.height(1.0f, 2.0f);

    EXPECT_NEAR(s.height, 0.1f + 0.2f - 0.6f, 1e-6);
    EXPECT_NEAR(s.normal.norm(), 1.0, 1e-6);
    EXPECT_NEAR(s.normal.x / s.normal.z, -0.2, 1e-6);
    EXPECT_NEAR(s.normal.y / s.normal.z, 0.3, 1e-6);
}

TEST(HeightField, SamplesOfAPlaneMatchThePlane)
{
    const terrain::HeightPlane plane{0.1f, 0.2f, 0.3f};
    const Field f = sloped_field(plane);

    for (const float x : {0.0f, 0.3f, 0.75f, 1.2f, 1.5f}) {
        for (const float y : {0.0f, 0.4f, 0.9f, 1.0f}) {
            const terrain::HeightSample expected = plane.height(x, y);
            const terrain::HeightSample s = f.field.height(x, y);

            EXPECT_NEAR(s.height, expected.height, 1e-5) << "at (" << x << ", " << y << ")";
            support::expect_near(s.normal, expected.normal, 1e-5);
        }
    }
}

TEST(HeightField, CoordinateThatIsNotANumberSamplesTheFirstGridPoint)
{
    const Field f = sloped_field({0.1f, 0.2f, 0.3f});
    const float nan = std::numeric_limits<float>::quiet_NaN();

    EXPECT_EQ(f.field.height(nan, nan).height, f.heights[0]);
}

TEST(HeightField, PointsOutsideTheGridSampleTheEdge)
{
    const Field f = sloped_field({0.1f, 0.2f, 0.3f});

    EXPECT_NEAR(f.field.height(-5.0f, -5.0f).height, f.heights[0], 1e-6);
    EXPECT_NEAR(f.field.height(50.0f, 50.0f).height, f.heights[COLUMNS * ROWS - 1], 1e-6);
}
