
#include <gtest/gtest.h>

#include <cmath>

#include "peach_math/quaternion.hpp"
#include "peach_featherstone/adjoint/base.cuh"
#include "peach_featherstone/base.cuh"
#include "support/generator.cuh"


namespace {

namespace base = peach::featherstone::base;

constexpr int TRIALS = 20;
constexpr int INPUTS = 19;
constexpr int OUTPUTS = 13;


/// Inputs of the step of the base as 19 floats : position, orientation (w, x, y, z), velocity, acceleration.
struct Input {
    float values[INPUTS];
};


/// Returns the pose of the inputs.
base::Pose pose(
    const Input& in
)
{
    const float* v = in.values;

    return {{v[0], v[1], v[2]}, {v[3], v[4], v[5], v[6]}};
}


/// Returns the motion of six floats.
peach::math::Motion6f motion(
    const float* v
)
{
    return {{v[0], v[1], v[2]}, {v[3], v[4], v[5]}};
}


/// Writes the pose and the velocity after the step as 13 floats.
void outputs(
    const base::Pose& p,
    peach::math::Motion6f velocity,
    float* out
)
{
    const float values[OUTPUTS] = {
        p.position.x, p.position.y, p.position.z,
        p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z,
        velocity.angular.x, velocity.angular.y, velocity.angular.z,
        velocity.linear.x, velocity.linear.y, velocity.linear.z
    };

    for (int i = 0; i < OUTPUTS; ++i) {
        out[i] = values[i];
    }
}


/// Returns u^T of the outputs of the step.
double step_objective(
    const Input& in,
    float h,
    const float (&u)[OUTPUTS]
)
{
    base::Pose next{};
    peach::math::Motion6f velocity{};
    float out[OUTPUTS];

    base::semi_implicit_euler_step(pose(in), motion(in.values + 7), motion(in.values + 13), h, next, velocity);
    outputs(next, velocity, out);

    double sum = 0.0;

    for (int i = 0; i < OUTPUTS; ++i) {
        sum += static_cast<double>(u[i]) * out[i];
    }

    return sum;
}


/// Returns random inputs with a unit orientation.
Input random_input(
    support::Generator& g
)
{
    Input in{};
    const peach::math::Quaternionf q = g.quaternion();
    const float orientation[4] = {q.w, q.x, q.y, q.z};

    for (int i = 0; i < 3; ++i) {
        in.values[i] = g.scalar(1.0f);
    }

    for (int i = 0; i < 4; ++i) {
        in.values[3 + i] = orientation[i];
    }

    for (int i = 7; i < 13; ++i) {
        in.values[i] = g.scalar(5.0f);
    }

    for (int i = 13; i < INPUTS; ++i) {
        in.values[i] = g.scalar(50.0f);
    }

    return in;
}


/// Expects each gradient of the step adjoint near its central difference.
void expect_step_matches_differences(
    std::uint64_t seed,
    float h
)
{
    support::Generator g(seed);

    for (int t = 0; t < TRIALS; ++t) {
        const Input in = random_input(g);
        float u[OUTPUTS];

        for (int i = 0; i < OUTPUTS; ++i) {
            u[i] = g.scalar(1.0f);
        }

        const base::Pose next_gradient{{u[0], u[1], u[2]}, {u[3], u[4], u[5], u[6]}};
        const peach::math::Motion6f velocity_next_gradient = motion(u + 7);
        base::Pose pose_gradient{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        peach::math::Motion6f velocity_gradient{};
        peach::math::Motion6f acceleration_gradient{};

        base::adjoint::semi_implicit_euler_step(pose(in), motion(in.values + 7), motion(in.values + 13), h, next_gradient, velocity_next_gradient, pose_gradient, velocity_gradient, acceleration_gradient);

        const float analytic[INPUTS] = {
            pose_gradient.position.x, pose_gradient.position.y, pose_gradient.position.z,
            pose_gradient.orientation.w, pose_gradient.orientation.x, pose_gradient.orientation.y, pose_gradient.orientation.z,
            velocity_gradient.angular.x, velocity_gradient.angular.y, velocity_gradient.angular.z,
            velocity_gradient.linear.x, velocity_gradient.linear.y, velocity_gradient.linear.z,
            acceleration_gradient.angular.x, acceleration_gradient.angular.y, acceleration_gradient.angular.z,
            acceleration_gradient.linear.x, acceleration_gradient.linear.y, acceleration_gradient.linear.z
        };

        for (int i = 0; i < INPUTS; ++i) {
            const float step = i < 7 ? 1e-3f : (i < 13 ? 1e-2f : 1e-1f);
            Input plus = in;
            Input minus = in;

            plus.values[i] += step;
            minus.values[i] -= step;

            const double numeric = (step_objective(plus, h, u) - step_objective(minus, h, u)) / (2.0 * step);

            EXPECT_NEAR(analytic[i], numeric, 2e-3 + 2e-3 * std::fabs(numeric)) << "input " << i << ", h " << h;
        }
    }
}

} // namespace


TEST(BaseAdjoint, StepMatchesCentralDifferencesAtTheSimulationStep)
{
    expect_step_matches_differences(31, 0.0025f);
}

TEST(BaseAdjoint, StepMatchesCentralDifferencesAtLargeRotations)
{
    expect_step_matches_differences(32, 0.05f);
}

TEST(BaseAdjoint, GravityMatchesCentralDifferences)
{
    support::Generator g(33);

    for (int t = 0; t < TRIALS; ++t) {
        const base::Pose p{g.vector3(1.0f), g.quaternion()};
        const peach::math::Vector3f gw = g.vector3(10.0f);
        const peach::math::Vector3f gravity_gradient = g.vector3(1.0f);
        base::Pose pose_gradient{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        peach::math::Vector3f g_gradient = peach::math::Vector3f::zero();

        base::adjoint::gravity(p, gw, gravity_gradient, pose_gradient, g_gradient);

        const float result[4] = {pose_gradient.orientation.w, pose_gradient.orientation.x, pose_gradient.orientation.y, pose_gradient.orientation.z};
        const auto objective = [&](const base::Pose& q, peach::math::Vector3f w) { return static_cast<double>(gravity_gradient.dot(q.gravity(w))); };

        for (int i = 0; i < 4; ++i) {
            base::Pose plus = p;
            base::Pose minus = p;

            (&plus.orientation.w)[i] += 1e-3f;
            (&minus.orientation.w)[i] -= 1e-3f;
            EXPECT_NEAR(result[i], (objective(plus, gw) - objective(minus, gw)) / 2e-3, 2e-3 + 2e-4 * std::fabs(result[i])) << "component " << i;
        }

        for (int i = 0; i < 3; ++i) {
            peach::math::Vector3f plus = gw;
            peach::math::Vector3f minus = gw;

            (&plus.x)[i] += 1e-2f;
            (&minus.x)[i] -= 1e-2f;
            EXPECT_NEAR(g_gradient[i], (objective(p, plus) - objective(p, minus)) / 2e-2, 1e-3) << "gravity " << i;
        }
    }
}
