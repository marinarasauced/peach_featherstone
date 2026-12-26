
#include <gtest/gtest.h>

#include <cmath>

#include "peach_featherstone/quadruped.cuh"
#include "peach_featherstone/quadruped/models/unitree_go2.cuh"
#include "support/generator.cuh"
#include "support/quadruped.cuh"


namespace {

namespace quadruped = peach::featherstone::quadruped;
namespace go2 = quadruped::unitree_go2;

using quadruped::LEGS;
using quadruped::NV;

constexpr int TRIALS = 10;


/// Inputs of the forward dynamics.
struct Input {
    quadruped::State state;
    peach::math::Vector3f gravity;
    float tau[LEGS][3];
    quadruped::ExternalForces lambda;
    float hd[LEGS][3];
};


/// Returns random inputs of the forward dynamics near the home pose of the Go2.
Input random_input(
    support::Generator& g,
    float hd
)
{
    Input in{};

    in.state = support::random_state(g, 0.5f, 5.0f);
    in.state.base_velocity = {g.vector3(2.0f), g.vector3(2.0f)};
    in.gravity = g.vector3(2.0f) + peach::math::Vector3f{0.0f, 0.0f, -9.81f};
    in.lambda.base_force = {g.vector3(10.0f), g.vector3(10.0f)};

    for (int l = 0; l < LEGS; ++l) {
        for (int j = 0; j < 3; ++j) {
            in.tau[l][j] = g.scalar(20.0f);
            in.hd[l][j] = hd;
            in.lambda.leg_forces[l][j] = {g.vector3(5.0f), g.vector3(10.0f)};
        }
    }

    return in;
}


/// Returns u^T qdd.
float objective(
    const Input& in,
    const float (&u)[NV]
)
{
    quadruped::LegTransforms x[LEGS];

    go2::BODIES.transforms(in.state.q, x);

    const quadruped::GeneralizedAcceleration a = go2::BODIES.forward_dynamics(x, in.state, in.gravity, in.tau, in.lambda, in.hd);
    float v[NV];

    a.base_acceleration.to_array(v);

    for (int l = 0; l < LEGS; ++l) {
        for (int j = 0; j < 3; ++j) {
            v[6 + 3 * l + j] = a.qdd[l][j];
        }
    }

    double sum = 0.0;

    for (int i = 0; i < NV; ++i) {
        sum += double(u[i]) * v[i];
    }

    return float(sum);
}


/// Central difference of the objective along one scalar input.
template <typename Get>
float central_difference(
    const Input& in,
    const float (&u)[NV],
    float step,
    Get get
)
{
    Input plus = in;
    Input minus = in;

    get(plus) += step;
    get(minus) -= step;

    return (objective(plus, u) - objective(minus, u)) / (2.0f * step);
}


/// Expects an analytic gradient near its central difference.
void expect_gradient(
    float analytic,
    float numeric,
    float scale,
    const char* name,
    int index
)
{
    EXPECT_NEAR(analytic, numeric, 1e-2f + 2e-3f * scale) << name << " " << index;
}


/// Expects each gradient of the adjoint near its central difference, over random inputs.
void expect_adjoint_matches_differences(
    std::uint64_t seed,
    float hd
)
{
    support::Generator g(seed);

    for (int t = 0; t < TRIALS; ++t) {
        const Input in = random_input(g, hd);
        float u[NV];

        for (int i = 0; i < NV; ++i) {
            u[i] = g.scalar(1.0f);
        }

        quadruped::GeneralizedAcceleration u_gradient{};

        u_gradient.base_acceleration = {{u[0], u[1], u[2]}, {u[3], u[4], u[5]}};

        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                u_gradient.qdd[l][j] = u[6 + 3 * l + j];
            }
        }

        quadruped::LegTransforms x[LEGS];
        quadruped::adjoint::ForwardDynamicsGradient gradient = quadruped::adjoint::ForwardDynamicsGradient::zero();

        go2::BODIES.transforms(in.state.q, x);
        const quadruped::GeneralizedAcceleration actual = quadruped::adjoint::forward_dynamics(go2::BODIES, x, in.state, in.gravity, in.tau, in.lambda, in.hd, u_gradient, gradient);
        const quadruped::GeneralizedAcceleration expected = go2::BODIES.forward_dynamics(x, in.state, in.gravity, in.tau, in.lambda, in.hd);

        for (int k = 0; k < 3; ++k) {
            EXPECT_NEAR((&actual.base_acceleration.angular.x)[k], (&expected.base_acceleration.angular.x)[k], 1e-5f);
            EXPECT_NEAR((&actual.base_acceleration.linear.x)[k], (&expected.base_acceleration.linear.x)[k], 1e-5f);
        }

        float scale = 0.0f;

        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                EXPECT_NEAR(actual.qdd[l][j], expected.qdd[l][j], 1e-5f);
                scale = std::fmax(scale, std::fabs(gradient.state.q[l][j]));
                scale = std::fmax(scale, std::fabs(gradient.state.qd[l][j]));
                scale = std::fmax(scale, std::fabs(gradient.tau[l][j]));
            }
        }

        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                const int i = 3 * l + j;

                expect_gradient(gradient.state.q[l][j], central_difference(in, u, 1e-3f, [&](Input& s) -> float& { return s.state.q[l][j]; }), scale, "q", i);
                expect_gradient(gradient.state.qd[l][j], central_difference(in, u, 1e-2f, [&](Input& s) -> float& { return s.state.qd[l][j]; }), scale, "qd", i);
                expect_gradient(gradient.tau[l][j], central_difference(in, u, 1e-2f, [&](Input& s) -> float& { return s.tau[l][j]; }), scale, "tau", i);

                for (int k = 0; k < 3; ++k) {
                    expect_gradient(gradient.lambda.leg_forces[l][j].angular[k], central_difference(in, u, 1e-2f, [&](Input& s) -> float& { return (&s.lambda.leg_forces[l][j].angular.x)[k]; }), scale, "leg torque", 3 * i + k);
                    expect_gradient(gradient.lambda.leg_forces[l][j].linear[k], central_difference(in, u, 1e-2f, [&](Input& s) -> float& { return (&s.lambda.leg_forces[l][j].linear.x)[k]; }), scale, "leg force", 3 * i + k);
                }
            }
        }

        for (int k = 0; k < 3; ++k) {
            expect_gradient(gradient.state.base_velocity.angular[k], central_difference(in, u, 1e-2f, [&](Input& s) -> float& { return (&s.state.base_velocity.angular.x)[k]; }), scale, "base angular velocity", k);
            expect_gradient(gradient.state.base_velocity.linear[k], central_difference(in, u, 1e-2f, [&](Input& s) -> float& { return (&s.state.base_velocity.linear.x)[k]; }), scale, "base linear velocity", k);
            expect_gradient(gradient.gravity[k], central_difference(in, u, 1e-2f, [&](Input& s) -> float& { return (&s.gravity.x)[k]; }), scale, "gravity", k);
            expect_gradient(gradient.lambda.base_force.angular[k], central_difference(in, u, 1e-2f, [&](Input& s) -> float& { return (&s.lambda.base_force.angular.x)[k]; }), scale, "base torque", k);
            expect_gradient(gradient.lambda.base_force.linear[k], central_difference(in, u, 1e-2f, [&](Input& s) -> float& { return (&s.lambda.base_force.linear.x)[k]; }), scale, "base force", k);
        }
    }
}

} // namespace


TEST(Adjoint, ForwardDynamicsMatchesCentralDifferences)
{
    expect_adjoint_matches_differences(21, 0.0f);
}

TEST(Adjoint, ImplicitForwardDynamicsMatchesCentralDifferences)
{
    expect_adjoint_matches_differences(22, 0.01f);
}

TEST(Adjoint, InverseDynamicsTorqueGradientIsTheAxisComponentOfTheSegmentForce)
{
    support::Generator g(23);
    const Input in = random_input(g, 0.0f);
    quadruped::LegTransforms x[LEGS];
    quadruped::GeneralizedForce force_gradient{};
    quadruped::adjoint::InverseDynamicsGradient gradient = quadruped::adjoint::InverseDynamicsGradient::zero();

    force_gradient.tau[1][2] = 1.0f;
    go2::BODIES.transforms(in.state.q, x);

    quadruped::adjoint::inverse_dynamics(go2::BODIES, x, in.state, in.gravity, quadruped::GeneralizedAcceleration::zero(), in.lambda, force_gradient, gradient);

    EXPECT_FLOAT_EQ(gradient.lambda.leg_forces[1][2].angular.y, -1.0f);
    EXPECT_FLOAT_EQ(gradient.lambda.leg_forces[1][2].angular.x, 0.0f);
    EXPECT_FLOAT_EQ(gradient.lambda.leg_forces[1][2].linear.z, 0.0f);
}

TEST(Adjoint, RobotStepMatchesCentralDifferences)
{
    constexpr float H = 0.0025f;
    support::Generator g(24);
    const quadruped::RobotState s = support::random_robot_state(g, 0.5f, 5.0f, 0.3f);
    quadruped::GeneralizedAcceleration acceleration{};
    quadruped::State state_next_gradient{};
    peach::featherstone::base::Pose pose_next_gradient{g.vector3(1.0f), {g.scalar(1.0f), g.scalar(1.0f), g.scalar(1.0f), g.scalar(1.0f)}};
    peach::featherstone::base::Pose pose_gradient{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    quadruped::State state_gradient{};
    quadruped::GeneralizedAcceleration acceleration_gradient{};

    acceleration.base_acceleration = {g.vector3(20.0f), g.vector3(20.0f)};
    state_next_gradient.base_velocity = {g.vector3(1.0f), g.vector3(1.0f)};

    for (int l = 0; l < LEGS; ++l) {
        for (int j = 0; j < 3; ++j) {
            acceleration.qdd[l][j] = g.scalar(100.0f);
            state_next_gradient.q[l][j] = g.scalar(1.0f);
            state_next_gradient.qd[l][j] = g.scalar(1.0f);
        }
    }

    quadruped::adjoint::semi_implicit_euler_step(s.pose, s.state, acceleration, H, pose_next_gradient, state_next_gradient, pose_gradient, state_gradient, acceleration_gradient);

    const auto objective = [&](const quadruped::RobotState& r, const quadruped::GeneralizedAcceleration& a) {
        peach::featherstone::base::Pose pose_next{};
        quadruped::State state_next{};

        quadruped::semi_implicit_euler_step(r.pose, r.state, a, H, pose_next, state_next);

        double sum = pose_next_gradient.position.dot(pose_next.position);

        sum += pose_next_gradient.orientation.w * pose_next.orientation.w + pose_next_gradient.orientation.x * pose_next.orientation.x;
        sum += pose_next_gradient.orientation.y * pose_next.orientation.y + pose_next_gradient.orientation.z * pose_next.orientation.z;
        sum += state_next_gradient.base_velocity.angular.dot(state_next.base_velocity.angular) + state_next_gradient.base_velocity.linear.dot(state_next.base_velocity.linear);

        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                sum += state_next_gradient.q[l][j] * state_next.q[l][j] + state_next_gradient.qd[l][j] * state_next.qd[l][j];
            }
        }

        return sum;
    };

    for (int l = 0; l < LEGS; ++l) {
        for (int j = 0; j < 3; ++j) {
            quadruped::RobotState plus = s;
            quadruped::RobotState minus = s;
            quadruped::GeneralizedAcceleration a_plus = acceleration;
            quadruped::GeneralizedAcceleration a_minus = acceleration;

            plus.state.q[l][j] += 1e-2f;
            minus.state.q[l][j] -= 1e-2f;
            EXPECT_NEAR(state_gradient.q[l][j], (objective(plus, acceleration) - objective(minus, acceleration)) / 2e-2, 1e-3);

            plus = s;
            minus = s;
            plus.state.qd[l][j] += 1e-2f;
            minus.state.qd[l][j] -= 1e-2f;
            EXPECT_NEAR(state_gradient.qd[l][j], (objective(plus, acceleration) - objective(minus, acceleration)) / 2e-2, 1e-3);

            a_plus.qdd[l][j] += 1.0f;
            a_minus.qdd[l][j] -= 1.0f;
            EXPECT_NEAR(acceleration_gradient.qdd[l][j], (objective(s, a_plus) - objective(s, a_minus)) / 2.0, 1e-4);
        }
    }

    for (int i = 0; i < 3; ++i) {
        quadruped::RobotState plus = s;
        quadruped::RobotState minus = s;

        (&plus.state.base_velocity.angular.x)[i] += 1e-2f;
        (&minus.state.base_velocity.angular.x)[i] -= 1e-2f;
        EXPECT_NEAR(state_gradient.base_velocity.angular[i], (objective(plus, acceleration) - objective(minus, acceleration)) / 2e-2, 2e-3);
    }
}
