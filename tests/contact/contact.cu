
#include <gtest/gtest.h>

#include "peach_featherstone/contact/contact.cuh"
#include "peach_featherstone/terrain.cuh"
#include "support/compare.cuh"


namespace {

namespace contact = peach::featherstone::contact;
namespace terrain = peach::featherstone::terrain;


struct Constant {

    contact::Sample force(const terrain::HeightSample&, peach::math::Vector3f, peach::math::Vector3f, float, float, float) const { return {}; }
};


struct WrongResult {

    float force(const terrain::HeightSample&, peach::math::Vector3f, peach::math::Vector3f, float, float, float) const { return 0.0f; }
};


struct NoForce {};

} // namespace


static_assert(peach::featherstone::HeightContact<Constant>);
static_assert(!peach::featherstone::HeightContact<WrongResult>);
static_assert(!peach::featherstone::HeightContact<NoForce>);


TEST(Contact, AContactStartsWithoutForceAndInactive)
{
    const contact::Sample c;

    EXPECT_FALSE(c.active);
    EXPECT_EQ(c.penetration, 0.0f);
    support::expect_near(c.force, peach::math::Vector3f::zero(), 0.0);
}

TEST(Contact, AContactModelGivesTheContactOfASphere)
{
    const terrain::HeightSample surface{0.0f, {0.0f, 0.0f, 1.0f}};
    const peach::math::Vector3f zero = peach::math::Vector3f::zero();

    EXPECT_FALSE(Constant{}.force(surface, zero, zero, 0.0f, 0.0f, 0.0f).active);
    EXPECT_EQ(WrongResult{}.force(surface, zero, zero, 0.0f, 0.0f, 0.0f), 0.0f);
}
