#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common.cuh"
#include "suites.hpp"


namespace peach::featherstone::verification {

    namespace {

        using quadruped::NX;


        __global__ void conservative_flight_kernel(
            quadruped::Model model,
            const quadruped::RobotState* starts,
            quadruped::RobotState* records,
            std::size_t count,
            float h,
            std::uint32_t steps_per_record,
            std::uint32_t intervals
        )
        {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count) { return; }

            const terrain::HeightPlane ground{-1.0e4f, 0.0f, 0.0f};
            const contact::HuntCrossley contact{0.0f, 0.0f, 0.0f, 1.0f, 1.0f};
            const quadruped::Command idle{};
            quadruped::RobotState s = starts[i];
            quadruped::RobotState* r = records + i * (intervals + 1);

            r[0] = s;
            for (std::uint32_t k = 1; k <= intervals; ++k) {
                for (std::uint32_t n = 0; n < steps_per_record; ++n) {
                    s = model.step(s, idle, ground, contact, h).next;
                }
                r[k] = s;
            }
        }

    } // namespace


    void energy(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    )
    {
        const EnergyParameters& c = parameters.energy;
        const quadruped::Description& robot = configured_robot(parameters);
        quadruped::Model model = robot.dynamics();
        model.gravity = {0.0f, 0.0f, 0.0f};
        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                model.bodies.legs[l].damping[j] = 0.0f;
                model.joint_limits[l][j].inverse_velocity_limit = 0.0f;
            }
        }

        std::vector<quadruped::RobotState> starts(c.trajectories);
        for (std::size_t t = 0; t < starts.size(); ++t) {
            Random g = Random::from(parameters.seed + 2, t);
            quadruped::RobotState s = robot.home_state();
            s.pose.position = {g.symmetric(0.5f), g.symmetric(0.5f), c.height};
            s.pose.orientation = random_orientation(g);
            s.state.base_velocity = {g.vector3(c.rate), g.vector3(c.rate)};
            for (int l = 0; l < LEGS; ++l) {
                for (int j = 0; j < 3; ++j) {
                    s.state.q[l][j] += g.symmetric(c.angle);
                    s.state.qd[l][j] = g.symmetric(c.rate);
                }
            }
            starts[t] = s;
        }

        const std::uint32_t intervals = static_cast<std::uint32_t>(std::lround(c.duration / c.record_period));
        std::ofstream csv = open_csv(out / "data" / "energy" / "featherstone.csv");
        csv << "trajectory,step_size,time";
        for (std::size_t k = 0; k < NX; ++k) { csv << ",x" << k; }
        csv << "\n";

        DeviceArray<quadruped::RobotState> device_starts(starts.size());
        DeviceArray<quadruped::RobotState> records(starts.size() * (intervals + 1));
        device_starts.upload(starts);
        for (const float h : c.step_sizes) {
            const double ratio = c.record_period / h;
            const std::uint32_t steps = static_cast<std::uint32_t>(std::lround(ratio));
            if (steps == 0 || std::fabs(ratio - steps) > 1.0e-3 * ratio) {
                throw std::invalid_argument("energy.record_period must be a multiple of each energy.step_sizes value");
            }
            conservative_flight_kernel<<<blocks(starts.size(), 64), 64>>>(model, device_starts.data(), records.data(), starts.size(), h, steps, intervals);
            check(cudaGetLastError(), "conservative_flight_kernel");
            const std::vector<quadruped::RobotState> host = records.download();
            for (std::size_t t = 0; t < starts.size(); ++t) {
                for (std::uint32_t k = 0; k <= intervals; ++k) {
                    float x[NX];
                    host[t * (intervals + 1) + k].to_array(x);
                    csv << t << "," << h << "," << static_cast<double>(k) * c.record_period;
                    for (float v : x) { csv << "," << v; }
                    csv << "\n";
                }
            }
        }

        log("energy : " + std::to_string(starts.size()) + " trajectories x " + std::to_string(c.step_sizes.size()) + " step sizes");
    }

} // namespace peach::featherstone::verification
