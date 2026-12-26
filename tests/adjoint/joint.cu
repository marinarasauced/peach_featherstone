
#include <gtest/gtest.h>

#include <cmath>

#include "peach_featherstone/adjoint/joint.cuh"
#include "peach_featherstone/joint.cuh"
#include "support/generator.cuh"


namespace {

namespace joint = peach::featherstone::joint;

constexpr int TRIALS = 200;
constexpr int INPUTS = 7;
constexpr float STEP = 1e-3f;

const joint::Limits LIMITS = joint::Limits::from_velocity_limit(-1.0f, 1.5f, 30.0f, 23.7f);


/// Inputs of the torque as 7 floats : q_des, qd_des, kp, kd, tau_ff, q, qd.
struct Input {
    float values[INPUTS];
};


/// Returns the torque of the inputs.
joint::Torque torque(
    const Input& in
)
{
    const float* v = in.values;

    return joint::torque(LIMITS, {v[0], v[1], v[2], v[3], v[4]}, v[5], v[6]);
}


/// Returns true if the target clamp and the saturation agree between two inputs.
bool same_branch(
    const Input& a,
    const Input& b
)
{
    const auto inside = [](float x) { return x > LIMITS.position_lower && x < LIMITS.position_upper; };

    return torque(a).saturated == torque(b).saturated && inside(a.values[0]) == inside(b.values[0]);
}


/// Returns the gradients of the adjoint as 7 floats in the order of the inputs.
void gradients(
    const Input& in,
    float* out
)
{
    const float* v = in.values;
    joint::Command command_gradient{};
    float q_gradient = 0.0f;
    float qd_gradient = 0.0f;

    joint::adjoint::torque(LIMITS, {v[0], v[1], v[2], v[3], v[4]}, v[5], v[6], 1.0f, command_gradient, q_gradient, qd_gradient);

    const float values[INPUTS] = {command_gradient.q_des, command_gradient.qd_des, command_gradient.kp, command_gradient.kd, command_gradient.tau_ff, q_gradient, qd_gradient};

    for (int i = 0; i < INPUTS; ++i) {
        out[i] = values[i];
    }
}

} // namespace


TEST(JointAdjoint, TorqueMatchesCentralDifferencesAwayFromTheKinks)
{
    support::Generator g(41);
    int checked = 0;

    for (int t = 0; t < TRIALS; ++t) {
        const Input in{{g.scalar(2.0f), g.scalar(5.0f), g.positive(0.0f, 40.0f), g.positive(0.0f, 2.0f), g.scalar(30.0f), g.scalar(1.5f), g.scalar(30.0f)}};
        float analytic[INPUTS];

        gradients(in, analytic);

        for (int i = 0; i < INPUTS; ++i) {
            Input plus = in;
            Input minus = in;

            plus.values[i] += STEP;
            minus.values[i] -= STEP;

            if (!same_branch(plus, in) || !same_branch(minus, in)) {
                continue;
            }

            const double numeric = (static_cast<double>(torque(plus).tau) - torque(minus).tau) / (2.0 * STEP);

            EXPECT_NEAR(analytic[i], numeric, 1e-2 + 1e-3 * std::fabs(numeric)) << "input " << i << ", trial " << t;
            ++checked;
        }
    }

    EXPECT_GT(checked, TRIALS * INPUTS / 2);
}

TEST(JointAdjoint, TargetOutsideTheRangeHasNoGradient)
{
    const Input in{{2.0f, 0.0f, 5.0f, 0.5f, 0.0f, 0.2f, 0.1f}};
    float analytic[INPUTS];

    gradients(in, analytic);

    EXPECT_FALSE(torque(in).saturated);
    EXPECT_FLOAT_EQ(analytic[0], 0.0f);
    EXPECT_FLOAT_EQ(analytic[2], LIMITS.position_upper - 0.2f);
}

TEST(JointAdjoint, SaturatedTorqueOnlyDependsOnTheJointVelocity)
{
    const Input in{{0.0f, 0.0f, 20.0f, 0.5f, 100.0f, 0.2f, 3.0f}};
    float analytic[INPUTS];

    gradients(in, analytic);

    EXPECT_TRUE(torque(in).saturated);

    for (int i = 0; i < 6; ++i) {
        EXPECT_FLOAT_EQ(analytic[i], 0.0f) << "input " << i;
    }

    EXPECT_FLOAT_EQ(analytic[6], -LIMITS.torque_limit * LIMITS.inverse_velocity_limit);
}

TEST(JointAdjoint, ClampedBoundHasNoGradient)
{
    const Input in{{0.0f, 0.0f, 20.0f, 0.5f, 100.0f, 0.2f, -15.0f}};
    float analytic[INPUTS];

    gradients(in, analytic);

    EXPECT_TRUE(torque(in).saturated);
    EXPECT_FLOAT_EQ(torque(in).tau, LIMITS.torque_limit);
    EXPECT_FLOAT_EQ(analytic[6], 0.0f);
}
