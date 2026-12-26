
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "peach_featherstone/contact/huntcrossley.cuh"
#include "peach_featherstone/quadruped.cuh"
#include "peach_featherstone/quadruped/adjoint/model.cuh"
#include "peach_featherstone/quadruped/models/unitree_go2.cuh"
#include "peach_featherstone/terrain.cuh"
#include "support/generator.cuh"
#include "support/quadruped.cuh"


namespace {

namespace contact = peach::featherstone::contact;
namespace terrain = peach::featherstone::terrain;
namespace quadruped = peach::featherstone::quadruped;
namespace go2 = quadruped::unitree_go2;

using quadruped::LEGS;
using quadruped::NX;

constexpr int TRIALS = 6;
constexpr int INPUTS = static_cast<int>(NX) + 5 * quadruped::JOINTS;
constexpr float H = 0.0025f;
constexpr float STEP = 1e-3f;
constexpr std::size_t COLUMNS = 20;
constexpr std::size_t ROWS = 20;
constexpr float SPACING = 0.05f;
constexpr float VOXEL = 0.01f;
constexpr float BOTTOM = -0.2f;
constexpr std::size_t LAYERS = 41;

const contact::HuntCrossley CONTACT{26500.0f, 5.0f, 0.8f, 0.1f, 1e-4f};
const quadruped::BodyWrench WRENCHES[3] = {{quadruped::BASE_SEGMENT, {0.02f, 0.0f, 0.01f}, {30.0f, -10.0f, 5.0f}, {1.0f, 2.0f, -1.5f}}, {2, {0.0f, 0.01f, -0.05f}, {-5.0f, 8.0f, 3.0f}, {0.3f, -0.2f, 0.4f}}, {9, {0.0f, 0.0f, -0.1f}, {4.0f, 0.0f, -6.0f}, {0.0f, 0.5f, 0.0f}}};
const quadruped::BodySphere SPHERES[3] = {{quadruped::BASE_SEGMENT, {0.0f, 0.0f, -0.05f}, 0.08f}, {2, {0.0f, 0.0f, -0.1f}, 0.03f}, {3, {0.0f, 0.0f, -0.12f}, 0.02f}};


/// Flat distance field at height zero.
struct Ground {

    std::vector<float> heights = std::vector<float>(COLUMNS * ROWS, 0.0f);
    std::vector<float> points = std::vector<float>(terrain::HeightField::points_length(COLUMNS, ROWS));
    std::vector<float> distances = std::vector<float>(terrain::DistanceField::distances_length(COLUMNS, ROWS, SPACING, VOXEL, LAYERS));
    terrain::DistanceField field = terrain::DistanceField::from_heights(heights.data(), COLUMNS, ROWS, SPACING, -0.5f, -0.5f, 0.02f, BOTTOM, VOXEL, LAYERS, 0.12f, points.data(), distances.data());
};


/// Returns the robot state and the command from the inputs : state 37, then 12 joints x (q_des, qd_des, kp, kd, tau_ff).
void unpack(
    const float* x,
    quadruped::RobotState& s,
    quadruped::Command& c
)
{
    s = quadruped::RobotState::from_array(x);

    for (int i = 0; i < quadruped::JOINTS; ++i) {
        const float* u = x + NX + 5 * i;

        c.joint[i] = {u[0], u[1], u[2], u[3], u[4]};
    }
}


/// Returns u^T of the state after one step.
template <quadruped::StepOptions Options>
double objective(
    const quadruped::BasicModel<Options>& model,
    const terrain::DistanceField& field,
    const float* x,
    const float* u
)
{
    quadruped::RobotState s;
    quadruped::Command c;

    unpack(x, s, c);

    float next[NX];
    double sum = 0.0;

    model.step(s, c, field, CONTACT, SPHERES, 3, WRENCHES, 3, H).next.to_array(next);

    for (std::size_t i = 0; i < NX; ++i) {
        sum += static_cast<double>(u[i]) * next[i];
    }

    return sum;
}


/// Returns u^T of the state after one step plus the sum over the legs of w_l^T of the contact force of foot l.
template <quadruped::StepOptions Options>
double objective_with_feet(
    const quadruped::BasicModel<Options>& model,
    const terrain::DistanceField& field,
    const float* x,
    const float* u,
    const peach::math::Vector3f* w
)
{
    quadruped::RobotState s;
    quadruped::Command c;

    unpack(x, s, c);

    float next[NX];
    double sum = 0.0;
    const quadruped::Step r = model.step(s, c, field, CONTACT, SPHERES, 3, WRENCHES, 3, H);

    r.next.to_array(next);

    for (std::size_t i = 0; i < NX; ++i) {
        sum += static_cast<double>(u[i]) * next[i];
    }

    for (int l = 0; l < LEGS; ++l) {
        sum += static_cast<double>(w[l].dot(r.contacts[l].force));
    }

    return sum;
}

} // namespace


TEST(StepAdjoint, StepWithThePlainContactMatchesCentralDifferences)
{
    support::Generator g(101);
    const Ground ground;
    quadruped::Model base = go2::dynamics();
    base.base_inverse_mass = 0.0f;
    const auto model = base.with_joint_friction(0.3f).with_joint_stops(2000.0f, 5.0f);

    for (int t = 0; t < TRIALS; ++t) {
        quadruped::RobotState s = support::standing(model);
        float x[INPUTS];
        float u[NX];

        s.pose.position.z -= 0.003f;
        s.state.base_velocity = {{g.scalar(0.3f), g.scalar(0.3f), g.scalar(0.3f)}, {g.scalar(0.2f), g.scalar(0.2f), g.scalar(0.2f)}};

        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                s.state.qd[l][j] = g.scalar(1.0f);
            }
        }

        s.to_array(x);

        const quadruped::Command c = support::hold_home(30.0f, 1.0f);

        for (int i = 0; i < quadruped::JOINTS; ++i) {
            float* v = x + NX + 5 * i;

            v[0] = c.joint[i].q_des + g.scalar(0.1f);
            v[1] = g.scalar(0.5f);
            v[2] = c.joint[i].kp;
            v[3] = c.joint[i].kd;
            v[4] = g.scalar(1.0f);
        }

        for (std::size_t i = 0; i < NX; ++i) {
            u[i] = g.scalar(1.0f);
        }

        quadruped::RobotState state;
        quadruped::Command command;
        quadruped::adjoint::StepGradient gradient = quadruped::adjoint::StepGradient::zero();
        float analytic[INPUTS];

        unpack(x, state, command);
        quadruped::adjoint::step(model, state, command, ground.field, CONTACT, SPHERES, 3, WRENCHES, 3, H, quadruped::RobotState::from_array(u), gradient);
        gradient.state.to_array(analytic);

        for (int i = 0; i < quadruped::JOINTS; ++i) {
            const peach::featherstone::joint::Command& v = gradient.command.joint[i];
            float* a = analytic + NX + 5 * i;

            a[0] = v.q_des;
            a[1] = v.qd_des;
            a[2] = v.kp;
            a[3] = v.kd;
            a[4] = v.tau_ff;
        }

        for (int i = 0; i < INPUTS; ++i) {
            float plus[INPUTS];
            float minus[INPUTS];

            std::copy(x, x + INPUTS, plus);
            std::copy(x, x + INPUTS, minus);
            plus[i] += STEP;
            minus[i] -= STEP;

            const double numeric = (objective(model, ground.field, plus, u) - objective(model, ground.field, minus, u)) / (2.0 * STEP);

            EXPECT_NEAR(analytic[i], numeric, 2e-2 + 2e-2 * std::fabs(numeric)) << "trial " << t << ", input " << i;
        }
    }
}

TEST(StepAdjoint, TheForwardPassIsTheStep)
{
    support::Generator g(102);
    const Ground ground;
    const quadruped::Model model = go2::dynamics();

    for (int t = 0; t < TRIALS; ++t) {
        const quadruped::RobotState s = support::random_robot_state(g, 0.3f, 1.0f, 0.3f);
        const quadruped::Command c = support::random_command(g);
        quadruped::adjoint::StepGradient gradient = quadruped::adjoint::StepGradient::zero();
        float a[NX];
        float b[NX];

        quadruped::adjoint::step(model, s, c, ground.field, CONTACT, SPHERES, 3, WRENCHES, 3, H, quadruped::RobotState{}, gradient).to_array(a);
        model.step(s, c, ground.field, CONTACT, SPHERES, 3, WRENCHES, 3, H).next.to_array(b);

        for (std::size_t i = 0; i < NX; ++i) {
            EXPECT_EQ(a[i], b[i]) << "trial " << t << ", index " << i;
        }
    }
}

TEST(StepAdjoint, TheFootForceGradientMatchesCentralDifferences)
{
    support::Generator g(103);
    const Ground ground;
    quadruped::Model base = go2::dynamics();
    base.base_inverse_mass = 0.0f;
    const auto model = base.with_joint_friction(0.3f);

    int active = 0;

    for (int t = 0; t < TRIALS; ++t) {
        quadruped::RobotState s = support::standing(model);
        float x[INPUTS];
        float u[NX];
        peach::math::Vector3f w[LEGS];

        s.pose.position.z -= 0.003f;
        s.state.base_velocity = {{g.scalar(0.3f), g.scalar(0.3f), g.scalar(0.3f)}, {g.scalar(0.2f), g.scalar(0.2f), g.scalar(0.2f)}};

        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                s.state.qd[l][j] = g.scalar(1.0f);
            }
            w[l] = {g.scalar(0.01f), g.scalar(0.01f), g.scalar(0.01f)};
        }

        s.to_array(x);

        const quadruped::Command c = support::hold_home(30.0f, 1.0f);

        for (int i = 0; i < quadruped::JOINTS; ++i) {
            float* v = x + NX + 5 * i;

            v[0] = c.joint[i].q_des;
            v[1] = 0.0f;
            v[2] = c.joint[i].kp;
            v[3] = c.joint[i].kd;
            v[4] = g.scalar(1.0f);
        }

        for (std::size_t i = 0; i < NX; ++i) {
            u[i] = t % 2 == 0 ? 0.0f : g.scalar(1.0f);
        }

        quadruped::RobotState state;
        quadruped::Command command;
        quadruped::adjoint::StepGradient gradient = quadruped::adjoint::StepGradient::zero();
        float analytic[INPUTS];

        unpack(x, state, command);
        const quadruped::Step r = model.step(state, command, ground.field, CONTACT, SPHERES, 3, WRENCHES, 3, H);
        for (int l = 0; l < LEGS; ++l) {
            active += r.contacts[l].active ? 1 : 0;
        }
        quadruped::adjoint::step(model, state, command, ground.field, CONTACT, SPHERES, 3, WRENCHES, 3, H, quadruped::RobotState::from_array(u), gradient, w);
        gradient.state.to_array(analytic);

        for (int i = 0; i < quadruped::JOINTS; ++i) {
            const peach::featherstone::joint::Command& v = gradient.command.joint[i];
            float* a = analytic + NX + 5 * i;

            a[0] = v.q_des;
            a[1] = v.qd_des;
            a[2] = v.kp;
            a[3] = v.kd;
            a[4] = v.tau_ff;
        }

        for (int i = 0; i < INPUTS; ++i) {
            float plus[INPUTS];
            float minus[INPUTS];

            std::copy(x, x + INPUTS, plus);
            std::copy(x, x + INPUTS, minus);
            plus[i] += STEP;
            minus[i] -= STEP;

            const double numeric = (objective_with_feet(model, ground.field, plus, u, w) - objective_with_feet(model, ground.field, minus, u, w)) / (2.0 * STEP);

            EXPECT_NEAR(analytic[i], numeric, 2e-2 + 2e-2 * std::fabs(numeric)) << "trial " << t << ", input " << i;
        }
    }

    EXPECT_GT(active, 0);
}
