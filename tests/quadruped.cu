
#include <gtest/gtest.h>

#include <vector>

#include "peach_featherstone/contact/huntcrossley.cuh"
#include "peach_featherstone/quadruped.cuh"
#include "peach_featherstone/quadruped/models/unitree_go2.cuh"
#include "peach_featherstone/terrain.cuh"
#include "support/device.cuh"
#include "support/generator.cuh"
#include "support/quadruped.cuh"


namespace {

namespace contact = peach::featherstone::contact;
namespace terrain = peach::featherstone::terrain;
namespace quadruped = peach::featherstone::quadruped;

constexpr int STEPS = 10;
constexpr float H = 0.002f;


struct Input {
    quadruped::Model model;
    quadruped::RobotState state;
    quadruped::Command command;
};


struct Evaluate {

    __host__ __device__ void operator()(
        const Input& in,
        float* out
    ) const
    {
        quadruped::RobotState s = in.state;

        for (int i = 0; i < STEPS; ++i) {
            s = in.model.step(s, in.command, terrain::HeightPlane{}, contact::HuntCrossley{}, H).next;
        }

        s.to_array(out);
    }
};

} // namespace


TEST(Quadruped, DeviceResultsMatchTheHost)
{
    support::Generator g(1);
    const quadruped::Model model = quadruped::unitree_go2::dynamics();
    std::vector<Input> inputs;

    for (int i = 0; i < support::SAMPLES; ++i) {
        inputs.push_back({model, support::random_robot_state(g, 0.1f, 0.3f, 0.32f), support::random_command(g, 0.1f)});
    }

    support::expect_device_matches_host<Evaluate>(inputs, quadruped::NX, 1e-3);
}
