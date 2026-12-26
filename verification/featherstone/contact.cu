#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common.cuh"
#include "suites.hpp"


namespace peach::featherstone::verification {

    namespace {

        /**
         * @brief One drop : the start state, the stiffness, and the step size.
         */
        struct Case {

            quadruped::RobotState start;
            float stiffness;
            float h;
        };


        /**
         * @brief Everything that the drops share.
         */
        struct Drop {

            quadruped::Model model;
            quadruped::Command command;
            contact::HuntCrossley contact;
            float home[LEGS][3];
            float kd;
            float duration;
            float max_height;
            float max_speed;
        };


        __device__ bool finite(
            const quadruped::RobotState& s
        )
        {
            float x[quadruped::NX];
            s.to_array(x);
            float sum = 0.0f;
            for (std::size_t k = 0; k < quadruped::NX; ++k) {
                sum += x[k];
            }

            return isfinite(sum);
        }


        /**
         * @brief Runs each drop with the implicit contact of its step size, and writes 1 if it diverged.
         */
        __global__ void drop_kernel(
            Drop drop,
            const Case* cases,
            int* diverged,
            std::size_t count
        )
        {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count) { return; }

            const Case c = cases[i];
            const quadruped::Model model = drop.model.with_implicit_contact(drop.home, c.h, drop.kd);
            contact::HuntCrossley contact = drop.contact;
            contact.stiffness = c.stiffness;
            const terrain::HeightPlane ground{};
            const std::uint32_t steps = static_cast<std::uint32_t>(ceilf(drop.duration / c.h));

            int out = 0;
            quadruped::RobotState s = c.start;
            for (std::uint32_t k = 0; k < steps; ++k) {
                s = model.step(s, drop.command, ground, contact, c.h).next;
                const peach::math::Vector3f v = s.pose.orientation.to_world(s.state.base_velocity.linear);
                const float z = s.pose.position.z;
                if (!finite(s) || z > drop.max_height || v.norm() > drop.max_speed) {
                    out = 1;
                    break;
                }
            }
            diverged[i] = out;
        }


        /**
         * @brief Returns `count` values from `low` to `high` with equal ratios.
         */
        std::vector<float> geometric(
            float low,
            float high,
            std::uint32_t count
        )
        {
            std::vector<float> out(count);
            for (std::uint32_t k = 0; k < count; ++k) {
                const float u = count > 1 ? static_cast<float>(k) / static_cast<float>(count - 1) : 0.0f;
                out[k] = low * std::pow(high / low, u);
            }

            return out;
        }


        /**
         * @brief Returns the start of a drop : the home pose at the drop height ; trial 0 is level, the other trials have a random tilt.
         */
        quadruped::RobotState drop_state(
            const quadruped::Description& robot,
            const DropParameters& c,
            std::uint32_t trial,
            std::uint64_t seed
        )
        {
            quadruped::RobotState s = robot.home_state();
            s.pose.position.z = c.drop_height;
            if (trial > 0) {
                Random g = Random::from(seed, trial);
                const float heading = 6.28318531f * g.uniform();
                const float angle = c.tilt * g.uniform();
                s.pose.orientation = peach::math::Quaternionf::from_rotation_vector({angle * std::cos(heading), angle * std::sin(heading), 0.0f});
            }

            return s;
        }

        /**
         * @brief Penetration of one drop in meters : the deepest foot during the drop, and the mean of the feet in contact in the last window.
         */
        struct Penetration {

            int diverged;
            float peak;
            float steady;
        };


        /**
         * @brief Runs each drop with the implicit contact of its step size, and writes its penetration.
         */
        __global__ void penetration_kernel(
            Drop drop,
            float window,
            const Case* cases,
            Penetration* results,
            std::size_t count
        )
        {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count) { return; }

            const Case c = cases[i];
            const quadruped::Model model = drop.model.with_implicit_contact(drop.home, c.h, drop.kd);
            contact::HuntCrossley contact = drop.contact;
            contact.stiffness = c.stiffness;
            const terrain::HeightPlane ground{};
            const std::uint32_t steps = static_cast<std::uint32_t>(ceilf(drop.duration / c.h));
            const std::uint32_t window_start = steps - min(steps, static_cast<std::uint32_t>(ceilf(window / c.h)));

            Penetration r{};
            double sum = 0.0;
            std::uint32_t contacts = 0;
            quadruped::RobotState s = c.start;
            for (std::uint32_t k = 0; k < steps; ++k) {
                const quadruped::Step step = model.step(s, drop.command, ground, contact, c.h);
                s = step.next;
                for (int l = 0; l < LEGS; ++l) {
                    const contact::Sample& sample = step.contacts[l];
                    r.peak = fmaxf(r.peak, sample.penetration);
                    if (k >= window_start && sample.active) {
                        sum += sample.penetration;
                        ++contacts;
                    }
                }
                const peach::math::Vector3f v = s.pose.orientation.to_world(s.state.base_velocity.linear);
                const float z = s.pose.position.z;
                if (!finite(s) || z > drop.max_height || v.norm() > drop.max_speed) {
                    r.diverged = 1;
                    break;
                }
            }
            r.steady = contacts > 0 ? static_cast<float>(sum / contacts) : 0.0f;
            results[i] = r;
        }


        /**
         * @brief Returns the drop of a robot that holds the home pose.
         */
        Drop make_drop(
            const Parameters& parameters,
            const quadruped::Description& robot
        )
        {
            const DropParameters& c = parameters.drop;
            const quadruped::RobotState home = robot.home_state();
            Drop drop{};
            drop.model = robot.dynamics();
            drop.command = hold_command(home, parameters.gains);
            drop.contact = contact_model(parameters.contact);
            for (int l = 0; l < LEGS; ++l) {
                for (int j = 0; j < 3; ++j) {
                    drop.home[l][j] = home.state.q[l][j];
                }
            }
            drop.kd = parameters.gains.kd;
            drop.duration = c.duration;
            drop.max_height = c.max_height;
            drop.max_speed = c.max_speed;

            return drop;
        }

    } // namespace


    void contact_stability(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    )
    {
        const quadruped::Description& robot = configured_robot(parameters);
        const ContactStabilityParameters& c = parameters.contact_stability;
        const Drop drop = make_drop(parameters, robot);

        // one lane for each stiffness and trial ; a scan from small to large step sizes finds the first diverged step size, then a bisection in log scale refines it
        std::vector<Case> cases;
        for (const float stiffness : geometric(c.stiffness_min, c.stiffness_max, c.stiffnesses)) {
            for (std::uint32_t trial = 0; trial < c.trials; ++trial) {
                cases.push_back({drop_state(robot, parameters.drop, trial, parameters.seed), stiffness, 0.0f});
            }
        }
        const std::size_t count = cases.size();

        DeviceArray<Case> in(count);
        DeviceArray<int> diverged(count);
        std::vector<int> host(count);
        const auto run = [&](const std::vector<float>& h) {
            for (std::size_t i = 0; i < count; ++i) {
                cases[i].h = h[i];
            }
            in.upload(cases);
            drop_kernel<<<blocks(count, parameters.step_throughput.blocks), parameters.step_throughput.blocks>>>(drop, in.data(), diverged.data(), count);
            check(cudaGetLastError(), "drop_kernel");
            check(cudaMemcpy(host.data(), diverged.data(), count * sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy");
        };

        const std::vector<float> scan = geometric(c.step_size_min, c.step_size_max, c.scan);
        std::vector<float> low(count, 0.0f);
        std::vector<float> high(count, 0.0f);
        std::vector<int> found(count, 0);
        for (std::uint32_t k = 0; k < c.scan; ++k) {
            run(std::vector<float>(count, scan[k]));
            for (std::size_t i = 0; i < count; ++i) {
                if (!found[i] && host[i]) {
                    found[i] = 1;
                    high[i] = scan[k];
                    low[i] = k > 0 ? scan[k - 1] : 0.0f;
                }
            }
        }
        std::vector<int> low_diverged(count);
        std::vector<int> high_diverged(count);
        for (std::size_t i = 0; i < count; ++i) {
            low_diverged[i] = found[i] && low[i] == 0.0f;
            high_diverged[i] = found[i];
            if (!found[i] || low_diverged[i]) {
                low[i] = high[i] = found[i] ? c.step_size_min : c.step_size_max;
            }
        }

        for (std::uint32_t k = 0; k < c.iterations; ++k) {
            std::vector<float> mid(count);
            for (std::size_t i = 0; i < count; ++i) {
                mid[i] = std::sqrt(low[i] * high[i]);
            }
            run(mid);
            for (std::size_t i = 0; i < count; ++i) {
                if (low[i] < high[i]) {
                    (host[i] ? high[i] : low[i]) = mid[i];
                }
            }
        }

        std::ofstream csv = open_csv(out / "data" / "contact_stability" / "featherstone.csv");
        csv << "simulator,contact,stiffness,trial,step_size_limit,bound\n";

        // 'below' : diverged at the smallest step size ; 'above' : stable at the largest step size
        std::size_t inside = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const char* bound = low_diverged[i] ? "below" : (!high_diverged[i] ? "above" : "inside");
            const float limit = low_diverged[i] ? c.step_size_min : (!high_diverged[i] ? c.step_size_max : std::sqrt(low[i] * high[i]));
            inside += low_diverged[i] == 0 && high_diverged[i] == 1;
            csv << "featherstone,implicit," << cases[i].stiffness << "," << i % c.trials << "," << limit << "," << bound << "\n";
        }

        log("contact_stability : " + std::to_string(inside) + " of " + std::to_string(count) + " drops have a stability limit inside the step size range");
    }


    void contact_penetration(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    )
    {
        const quadruped::Description& robot = configured_robot(parameters);
        const ContactPenetrationParameters& c = parameters.contact_penetration;
        const Drop drop = make_drop(parameters, robot);

        // penetration on a grid of step sizes and stiffness values ; the step size is the slowest index, so that the threads of a block run the same number of steps
        std::vector<Case> grid;
        for (const float h : geometric(c.step_size_min, c.step_size_max, c.step_sizes)) {
            for (const float stiffness : geometric(c.stiffness_min, c.stiffness_max, c.stiffnesses)) {
                for (std::uint32_t trial = 0; trial < c.trials; ++trial) {
                    grid.push_back({drop_state(robot, parameters.drop, trial, parameters.seed), stiffness, h});
                }
            }
        }

        DeviceArray<Case> grid_in(grid.size());
        DeviceArray<Penetration> grid_out(grid.size());
        grid_in.upload(grid);
        penetration_kernel<<<blocks(grid.size(), parameters.step_throughput.blocks), parameters.step_throughput.blocks>>>(drop, c.window, grid_in.data(), grid_out.data(), grid.size());
        check(cudaGetLastError(), "penetration_kernel");
        const std::vector<Penetration> penetration = grid_out.download();

        std::ofstream grid_csv = open_csv(out / "data" / "contact_penetration" / "featherstone.csv");
        grid_csv << "simulator,contact,step_size,stiffness,trial,diverged,peak_penetration,steady_penetration\n";
        for (std::size_t i = 0; i < grid.size(); ++i) {
            const Penetration& r = penetration[i];
            grid_csv << "featherstone,implicit," << grid[i].h << "," << grid[i].stiffness << "," << i % c.trials << "," << r.diverged << "," << r.peak << "," << r.steady << "\n";
        }

        log("contact_penetration : " + std::to_string(grid.size()) + " drops");
    }

} // namespace peach::featherstone::verification
