
#include <gtest/gtest.h>

#include <vector>

#include "peach_featherstone/rigid_body_inertia.cuh"
#include "support/compare.cuh"
#include "support/device.cuh"
#include "support/generator.cuh"


static_assert(peach::math::Algebraic<peach::featherstone::RigidBodyInertia6f>);
static_assert(peach::math::Algebraic<peach::featherstone::RigidBodyInertia6d>);


namespace {

constexpr int INERTIA_OUTPUTS = 11;


struct InertiaInput {
    peach::math::Transform<peach::math::Matrix3f> transform;
    peach::featherstone::RigidBodyInertia6f inertia;
    peach::math::Motion6f motion;
};


struct EvaluateInertia {

    __host__ __device__ void operator()(
        const InertiaInput& in,
        float* out
    ) const
    {
        const peach::featherstone::RigidBodyInertia6f in_parent = in.inertia.to_parent(in.transform);

        in.inertia.multiply_motion(in.motion).angular.to_array(out);
        in.inertia.multiply_motion(in.motion).linear.to_array(out + 3);
        in_parent.first_moment.to_array(out + 6);
        out[9] = in_parent.mass;

        float dense[6][6];
        support::to_dense(in_parent, dense);
        out[10] = dense[3][0];
    }
};

} // namespace


TEST(RigidBodyInertia6f, CenterOfMassIsTheOneGiven)
{
    support::Generator g(16);

    for (int t = 0; t < support::TRIALS; ++t) {
        const peach::math::Vector3f com = g.vector3(0.2f);
        const peach::featherstone::RigidBodyInertia6f inertia = peach::featherstone::RigidBodyInertia6f::from_com(1.5f, com, g.symmetric3(0.01f));

        support::expect_near(inertia.com(), com, 1e-6);
    }
}

TEST(RigidBodyInertia6f, ParallelAxisTheoremAddsTheOffsetOfTheCenterOfMass)
{
    support::Generator g(17);

    for (int t = 0; t < support::TRIALS; ++t) {
        const peach::math::Vector3f c = g.vector3(0.2f);
        const peach::math::Symmetric3f about_com = g.symmetric3(0.01f);
        const float mass = g.positive(0.2f, 2.0f);
        const peach::featherstone::RigidBodyInertia6f inertia = peach::featherstone::RigidBodyInertia6f::from_com(mass, c, about_com);
        const peach::math::Matrix3f offset = (peach::math::Matrix3f::identity() * c.norm_squared() - peach::math::Matrix3f{{{c.x * c.x, c.x * c.y, c.x * c.z}, {c.y * c.x, c.y * c.y, c.y * c.z}, {c.z * c.x, c.z * c.y, c.z * c.z}}}) * mass;

        support::expect_near(inertia.rotational.to_matrix3(), about_com.to_matrix3() + offset, 1e-5);
    }
}

TEST(RigidBodyInertia6f, DenseMatrixIsSymmetric)
{
    support::Generator g(18);

    for (int t = 0; t < support::TRIALS; ++t) {
        float dense[6][6];

        support::to_dense(g.inertia(), dense);
        support::expect_symmetric(dense);
    }
}

TEST(RigidBodyInertia6f, DenseMatrixActsAsTheProductWithAMotion)
{
    support::Generator g(19);

    for (int t = 0; t < support::TRIALS; ++t) {
        const peach::featherstone::RigidBodyInertia6f inertia = g.inertia();
        const peach::math::Motion6f m = g.motion(2.0f);
        float dense[6][6];
        float in[6];
        float out[6];

        support::to_dense(inertia, dense);
        m.to_array(in);
        support::multiply_dense(dense, in, out);

        support::expect_near(peach::math::Force6f::from_array(out), inertia.multiply_motion(m), 1e-5);
    }
}

TEST(RigidBodyInertia6f, KineticEnergyIsPositive)
{
    support::Generator g(20);

    for (int t = 0; t < support::TRIALS; ++t) {
        const peach::featherstone::RigidBodyInertia6f inertia = g.inertia();
        const peach::math::Motion6f m = g.motion(2.0f);

        EXPECT_GT(peach::math::power(m, inertia.multiply_motion(m)), 0.0f);
    }
}

TEST(RigidBodyInertia6f, ProductWithAnAxisIsAColumnOfTheDenseMatrix)
{
    support::Generator g(21);

    for (int t = 0; t < support::TRIALS; ++t) {
        const peach::featherstone::RigidBodyInertia6f inertia = g.inertia();
        float dense[6][6];
        float x[6];
        float y[6];
        float z[6];

        support::to_dense(inertia, dense);
        inertia.multiply_axis<peach::math::AxisX>().to_array(x);
        inertia.multiply_axis<peach::math::AxisY>().to_array(y);
        inertia.multiply_axis<peach::math::AxisZ>().to_array(z);

        for (int i = 0; i < 6; ++i) {
            EXPECT_NEAR(x[i], dense[i][0], 1e-6);
            EXPECT_NEAR(y[i], dense[i][1], 1e-6);
            EXPECT_NEAR(z[i], dense[i][2], 1e-6);
        }
    }
}

TEST(RigidBodyInertia6f, TransformToTheParentKeepsTheKineticEnergy)
{
    support::Generator g(22);

    for (int t = 0; t < support::TRIALS; ++t) {
        const peach::math::Transform<peach::math::Matrix3f> x = g.transform();
        const peach::featherstone::RigidBodyInertia6f inertia = g.inertia();
        const peach::featherstone::RigidBodyInertia6f in_parent = inertia.to_parent(x);
        const peach::math::Motion6f m = g.motion(2.0f);
        const peach::math::Motion6f m_parent = x.motion_to_parent(m);

        EXPECT_TRUE(support::near(peach::math::power(m_parent, in_parent.multiply_motion(m_parent)), peach::math::power(m, inertia.multiply_motion(m)), 1e-4));
    }
}

TEST(RigidBodyInertia6f, TransformToTheParentActsAsTheTransformedProduct)
{
    support::Generator g(23);

    for (int t = 0; t < support::TRIALS; ++t) {
        const peach::math::Transform<peach::math::Matrix3f> x = g.transform();
        const peach::featherstone::RigidBodyInertia6f inertia = g.inertia();
        const peach::math::Motion6f m = g.motion(2.0f);

        support::expect_near(inertia.to_parent(x).multiply_motion(x.motion_to_parent(m)), x.force_to_parent(inertia.multiply_motion(m)), 1e-4);
    }
}

TEST(RigidBodyInertia6f, TransformToTheParentKeepsTheMass)
{
    support::Generator g(24);

    for (int t = 0; t < support::TRIALS; ++t) {
        const peach::featherstone::RigidBodyInertia6f inertia = g.inertia();

        EXPECT_EQ(inertia.to_parent(g.transform()).mass, inertia.mass);
    }
}

TEST(RigidBodyInertia6f, AlgebraicOperatorsAreConsistent)
{
    support::Generator g(25);

    for (int t = 0; t < support::TRIALS; ++t) {
        const peach::featherstone::RigidBodyInertia6f a = g.inertia();
        const peach::featherstone::RigidBodyInertia6f b = g.inertia();
        peach::featherstone::RigidBodyInertia6f c = a;

        support::expect_near((a + b) - b, a, 1e-6);
        support::expect_near(a * 2.0f, a + a, 1e-6);
        support::expect_near(2.0f * a, a * 2.0f, 0.0);
        support::expect_near(-a + a, peach::featherstone::RigidBodyInertia6f::zero(), 0.0);

        c += b;
        support::expect_near(c, a + b, 0.0);

        c -= b;
        support::expect_near(c, a, 1e-6);
    }
}

TEST(RigidBodyInertia6d, TransformToTheParentKeepsTheKineticEnergyAndOperatorsWork)
{
    const peach::math::Symmetric3d about_com{0.5, 0.7, 0.6, 0.05, -0.03, 0.04};
    const peach::featherstone::RigidBodyInertia6d inertia = peach::featherstone::RigidBodyInertia6d::from_com(
        3.2, {0.1, -0.2, 0.05}, about_com);
    const peach::math::JointTransformd<peach::math::AxisZ> x{
        peach::math::AxisRotationd<peach::math::AxisZ>::from_angle(1.1), {0.3, 0.1, 0.6}};
    const peach::math::Motion6d m{{0.3, -0.2, 0.5}, {1.1, -0.4, 0.7}};
    const peach::featherstone::RigidBodyInertia6d in_parent = inertia.to_parent(x);
    const peach::math::Motion6d m_parent = x.motion_to_parent(m);

    EXPECT_TRUE(support::near(
        peach::math::power(m_parent, in_parent.multiply_motion(m_parent)),
        peach::math::power(m, inertia.multiply_motion(m)),
        1e-12));

    peach::featherstone::RigidBodyInertia6d c = inertia;
    c += in_parent;
    c -= in_parent;
    EXPECT_NEAR(c.mass, inertia.mass, 1e-12);
    EXPECT_NEAR((2.0 * (-inertia)).mass, -2.0 * inertia.mass, 1e-12);
}

TEST(RigidBodyInertia6f, DeviceResultsMatchTheHost)
{
    support::Generator g(26);
    std::vector<InertiaInput> inputs;

    for (int i = 0; i < support::SAMPLES; ++i) {
        inputs.push_back({g.transform(), g.inertia(), g.motion(2.0f)});
    }

    support::expect_device_matches_host<EvaluateInertia>(inputs, INERTIA_OUTPUTS, 1e-5);
}
