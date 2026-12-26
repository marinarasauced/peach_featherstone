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


        /**
         * @brief Start state, command, and step size of one free flight.
         */
        struct Flight {

            quadruped::RobotState start;
            quadruped::Command command;
            float h;
            std::uint32_t steps_per_record;
        };


        /**
         * @brief Runs each free flight far above the ground, so that no foot touches it, and records the state at each record period.
         */
        __global__ void flight_kernel(
            quadruped::Model model,
            contact::HuntCrossley contact,
            const Flight* flights,
            quadruped::RobotState* records,
            std::size_t count,
            std::uint32_t intervals
        )
        {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count) { return; }

            const Flight f = flights[i];
            const terrain::HeightPlane ground{-1.0e4f, 0.0f, 0.0f};
            quadruped::RobotState s = f.start;
            quadruped::RobotState* r = records + i * (intervals + 1);

            r[0] = s;
            for (std::uint32_t k = 1; k <= intervals; ++k) {
                for (std::uint32_t n = 0; n < f.steps_per_record; ++n) {
                    s = model.step(s, f.command, ground, contact, f.h).next;
                }
                r[k] = s;
            }
        }


        /**
         * @brief Advances each free flight by one step, far above the ground.
         */
        __global__ void flight_step_kernel(
            quadruped::Model model,
            contact::HuntCrossley contact,
            const quadruped::Command* commands,
            quadruped::RobotState* states,
            float h,
            std::size_t count
        )
        {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count) { return; }

            const terrain::HeightPlane ground{-1.0e4f, 0.0f, 0.0f};
            states[i] = model.step(states[i], commands[i], ground, contact, h).next;
        }


        /**
         * @brief Returns a random robot state with a random orientation, joint angles near home, and random velocities.
         */
        quadruped::RobotState random_state(
            Random& g,
            const quadruped::Description& robot,
            const FlightParameters& c
        )
        {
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

            return s;
        }


        /**
         * @brief Returns the header fields `prefix0` to `prefix{n - 1}`.
         */
        std::string fields(
            const std::string& prefix,
            std::size_t n
        )
        {
            std::string out;
            for (std::size_t k = 0; k < n; ++k) {
                out += "," + prefix + std::to_string(k);
            }

            return out;
        }


        /**
         * @brief Writes a robot state as `NX` fields.
         */
        void write_state(
            std::ofstream& csv,
            const quadruped::RobotState& s
        )
        {
            float x[NX];
            s.to_array(x);
            for (std::size_t k = 0; k < NX; ++k) {
                csv << "," << x[k];
            }
        }


        void flights(
            const Parameters& parameters,
            const quadruped::Description& robot,
            const std::filesystem::path& out,
            const Log& log
        )
        {
            const FlightParameters& c = parameters.flight;
            const std::uint32_t intervals = static_cast<std::uint32_t>(std::lround(c.duration / c.record_period));

            std::vector<quadruped::RobotState> starts(c.trajectories);
            std::vector<quadruped::Command> commands(c.trajectories);
            std::ofstream inputs = open_csv(out / "data" / "flight" / "inputs.csv");
            inputs << "trajectory" << fields("x", NX) << fields("tau", 3 * LEGS) << "\n";

            for (std::size_t t = 0; t < starts.size(); ++t) {
                Random g = Random::from(parameters.seed + 1, t);
                starts[t] = random_state(g, robot, c);
                commands[t] = quadruped::Command{};
                inputs << t;
                write_state(inputs, starts[t]);
                for (int k = 0; k < 3 * LEGS; ++k) {
                    commands[t].joint[k].tau_ff = g.symmetric(c.torque);
                    inputs << "," << commands[t].joint[k].tau_ff;
                }
                inputs << "\n";
            }

            std::vector<Flight> cases;
            for (const float h : c.step_sizes) {
                const double ratio = c.record_period / h;
                const std::uint32_t steps = static_cast<std::uint32_t>(std::lround(ratio));
                if (steps == 0 || std::fabs(ratio - steps) > 1.0e-3 * ratio) {
                    throw std::invalid_argument("flight.record_period must be a multiple of each flight.step_sizes value");
                }
                for (std::size_t t = 0; t < starts.size(); ++t) {
                    cases.push_back({starts[t], commands[t], h, steps});
                }
            }

            const quadruped::Model model = robot.dynamics();
            const contact::HuntCrossley contact = contact_model(parameters.contact);
            const unsigned int threads = parameters.step_throughput.blocks;
            std::ofstream csv = open_csv(out / "data" / "flight" / "featherstone.csv");
            csv << "trajectory,mode,step_size,time" << fields("x", NX) << "\n";

            for (const std::string& mode : parameters.step_throughput.modes) {
                std::vector<quadruped::RobotState> host(cases.size() * (intervals + 1));

                if (mode == "fused") {
                    // one kernel runs all the steps of each flight
                    DeviceArray<Flight> in(cases.size());
                    DeviceArray<quadruped::RobotState> records(host.size());
                    in.upload(cases);
                    flight_kernel<<<blocks(cases.size(), threads), threads>>>(model, contact, in.data(), records.data(), cases.size(), intervals);
                    check(cudaGetLastError(), "flight_kernel");
                    host = records.download();
                } else if (mode == "graph") {
                    // one kernel launch per step, the steps of one record period in one CUDA graph
                    cudaStream_t stream;
                    check(cudaStreamCreate(&stream), "cudaStreamCreate");
                    for (std::size_t first = 0; first < cases.size(); first += starts.size()) {
                        const std::size_t count = starts.size();
                        std::vector<quadruped::RobotState> state(starts.begin(), starts.end());
                        DeviceArray<quadruped::RobotState> states(count);
                        DeviceArray<quadruped::Command> command(count);
                        states.upload(state);
                        command.upload(commands);

                        cudaGraph_t graph;
                        cudaGraphExec_t exec;
                        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
                        for (std::uint32_t n = 0; n < cases[first].steps_per_record; ++n) {
                            flight_step_kernel<<<blocks(count, threads), threads, 0, stream>>>(model, contact, command.data(), states.data(), cases[first].h, count);
                        }
                        check(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
                        check(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");
                        check(cudaGraphDestroy(graph), "cudaGraphDestroy");

                        for (std::size_t t = 0; t < count; ++t) {
                            host[(first + t) * (intervals + 1)] = starts[t];
                        }
                        for (std::uint32_t k = 1; k <= intervals; ++k) {
                            check(cudaGraphLaunch(exec, stream), "cudaGraphLaunch");
                            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
                            state = states.download();
                            for (std::size_t t = 0; t < count; ++t) {
                                host[(first + t) * (intervals + 1) + k] = state[t];
                            }
                        }
                        cudaGraphExecDestroy(exec);
                    }
                    cudaStreamDestroy(stream);
                } else {
                    throw std::invalid_argument("step_throughput.modes must be 'fused' or 'graph', not '" + mode + "'");
                }

                for (std::size_t n = 0; n < cases.size(); ++n) {
                    for (std::uint32_t k = 0; k <= intervals; ++k) {
                        csv << n % starts.size() << "," << mode << "," << cases[n].h << "," << static_cast<double>(k) * c.record_period;
                        write_state(csv, host[n * (intervals + 1) + k]);
                        csv << "\n";
                    }
                }
            }

            log("flight : " + std::to_string(starts.size()) + " trajectories x " + std::to_string(c.step_sizes.size()) + " step sizes x " + std::to_string(parameters.step_throughput.modes.size()) + " modes");
        }

    } // namespace


    void flight(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    )
    {
        const quadruped::Description& robot = configured_robot(parameters);

        flights(parameters, robot, out, log);
    }

} // namespace peach::featherstone::verification
