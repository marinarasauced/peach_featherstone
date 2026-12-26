#include <algorithm>
#include <chrono>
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
         * @brief Everything that one step of a robot needs besides its state.
         */
        struct Scene {

            quadruped::Model model;
            contact::HuntCrossley contact;
            terrain::HeightPlane ground;
            quadruped::Command command;
            float h;
        };


        __global__ void fused_kernel(
            Scene scene,
            const quadruped::RobotState* start,
            quadruped::RobotState* end,
            std::size_t count,
            std::uint32_t steps
        )
        {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count) { return; }

            quadruped::RobotState s = start[i];
            for (std::uint32_t k = 0; k < steps; ++k) {
                s = scene.model.step(s, scene.command, scene.ground, scene.contact, scene.h).next;
            }
            end[i] = s;
        }


        /**
         * @brief Returns standing robots near the home pose with small random joint and base velocity offsets.
         */
        std::vector<quadruped::RobotState> start_states(
            const quadruped::Description& robot,
            std::size_t count,
            std::uint64_t seed
        )
        {
            const quadruped::RobotState home = standing_state(robot);
            std::vector<quadruped::RobotState> out(count);

            for (std::size_t i = 0; i < count; ++i) {
                Random g = Random::from(seed, i);
                quadruped::RobotState s = home;

                s.state.base_velocity = {g.vector3(0.05f), g.vector3(0.05f)};
                for (int l = 0; l < LEGS; ++l) {
                    for (int j = 0; j < 3; ++j) {
                        s.state.q[l][j] += g.symmetric(0.05f);
                    }
                }
                out[i] = s;
            }

            return out;
        }


        /**
         * @brief Seconds of each timed repeat, and the fraction of robots with a finite end state.
         */
        struct Timing {

            std::vector<float> seconds;
            double finite;
        };


        /**
         * @brief Times one batch in one mode.
         */
        Timing time_batch(
            const Scene& scene,
            const std::string& mode,
            const std::vector<quadruped::RobotState>& start,
            const StepThroughputParameters& c
        )
        {
            const std::size_t count = start.size();
            DeviceArray<quadruped::RobotState> a(count);
            DeviceArray<quadruped::RobotState> b(count);
            a.upload(start);

            cudaStream_t stream;
            cudaEvent_t begin;
            cudaEvent_t finish;
            check(cudaStreamCreate(&stream), "cudaStreamCreate");
            check(cudaEventCreate(&begin), "cudaEventCreate");
            check(cudaEventCreate(&finish), "cudaEventCreate");

            const unsigned int grid = blocks(count, c.blocks);
            cudaGraphExec_t exec = nullptr;
            if (mode == "graph") {
                cudaGraph_t graph;
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
                for (std::uint32_t k = 0; k < c.steps; ++k) {
                    fused_kernel<<<grid, c.blocks, 0, stream>>>(scene, b.data(), b.data(), count, 1);
                }
                check(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
                check(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");
                check(cudaGraphDestroy(graph), "cudaGraphDestroy");
            } else if (mode != "fused") {
                throw std::invalid_argument("step_throughput.modes must be 'fused' or 'graph', not '" + mode + "'");
            }

            std::vector<float> seconds;
            for (std::uint32_t r = 0; r < c.warmup + c.repeats; ++r) {
                if (exec != nullptr) {
                    check(cudaMemcpyAsync(b.data(), a.data(), count * sizeof(quadruped::RobotState), cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync");
                }
                check(cudaEventRecord(begin, stream), "cudaEventRecord");
                if (exec != nullptr) {
                    check(cudaGraphLaunch(exec, stream), "cudaGraphLaunch");
                } else {
                    fused_kernel<<<grid, c.blocks, 0, stream>>>(scene, a.data(), b.data(), count, c.steps);
                }
                check(cudaGetLastError(), "kernel launch");
                check(cudaEventRecord(finish, stream), "cudaEventRecord");
                check(cudaEventSynchronize(finish), "cudaEventSynchronize");

                float ms = 0.0f;
                check(cudaEventElapsedTime(&ms, begin, finish), "cudaEventElapsedTime");
                if (r >= c.warmup) {
                    seconds.push_back(1.0e-3f * ms);
                }
            }

            if (exec != nullptr) {
                cudaGraphExecDestroy(exec);
            }
            cudaEventDestroy(begin);
            cudaEventDestroy(finish);
            cudaStreamDestroy(stream);

            const std::vector<quadruped::RobotState> end = b.download();
            std::size_t finite = 0;
            float x[quadruped::NX];
            for (const quadruped::RobotState& s : end) {
                s.to_array(x);
                finite += std::all_of(x, x + quadruped::NX, [](float v) { return std::isfinite(v); });
            }

            return {seconds, static_cast<double>(finite) / static_cast<double>(count)};
        }


        /**
         * @brief Returns the scene of robots that hold the home pose, with the implicit contact of a step size.
         */
        Scene make_scene(
            const quadruped::Description& robot,
            const Parameters& parameters,
            float h
        )
        {
            const quadruped::RobotState home = robot.home_state();

            Scene scene{};
            scene.model = robot.dynamics().with_implicit_contact(home.state.q, h, parameters.gains.kd);
            scene.contact = contact_model(parameters.contact);
            scene.ground = {};
            scene.command = hold_command(home, parameters.gains);
            scene.h = h;

            return scene;
        }

    } // namespace


    void step_throughput(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    )
    {
        const quadruped::Description& robot = configured_robot(parameters);
        const StepThroughputParameters& c = parameters.step_throughput;
        const Scene scene = make_scene(robot, parameters, c.step_size);

        std::ofstream csv = open_csv(out / "data" / "step_throughput" / "featherstone.csv");
        csv << "simulator,mode,contact,batch,steps,step_size,repeat,seconds,steps_per_second,finite\n";

        for (const std::string& mode : c.modes) {
            for (const std::uint64_t batch : c.batches) {
                const Timing t = time_batch(scene, mode, start_states(robot, batch, parameters.seed), c);
                std::vector<float> sorted = t.seconds;
                std::sort(sorted.begin(), sorted.end());

                for (std::size_t r = 0; r < t.seconds.size(); ++r) {
                    const double rate = static_cast<double>(batch) * c.steps / t.seconds[r];
                    csv << "featherstone," << mode << ",implicit," << batch << "," << c.steps << "," << c.step_size << "," << r << "," << t.seconds[r] << "," << rate << "," << t.finite << "\n";
                }

                const double median = static_cast<double>(batch) * c.steps / sorted[sorted.size() / 2];
                log("step throughput " + mode + " batch " + std::to_string(batch) + " : " + std::to_string(median / 1.0e6) + " M steps/s");
            }
        }
    }


    void step_time(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    )
    {
        const quadruped::Description& robot = configured_robot(parameters);
        const StepThroughputParameters& c = parameters.step_throughput;
        const StepTimeParameters& st = parameters.step_time;
        const Scene scene = make_scene(robot, parameters, c.step_size);

        std::ofstream csv = open_csv(out / "data" / "step_time" / "featherstone.csv");
        csv << "simulator,mode,contact,batch,step,milliseconds\n";
        std::ofstream mem_csv = open_csv(out / "data" / "step_memory" / "featherstone.csv");
        mem_csv << "simulator,mode,contact,batch,model_bytes,state_bytes,total_bytes,megabytes\n";

        cudaStream_t stream;
        check(cudaStreamCreate(&stream), "cudaStreamCreate");

        for (const std::string& mode : c.modes) {
            for (const std::uint64_t batch : c.batches) {
                const std::vector<quadruped::RobotState> start = start_states(robot, batch, parameters.seed);
                DeviceArray<quadruped::RobotState> states(batch);
                states.upload(start);
                const unsigned int grid = blocks(batch, c.blocks);

                // 'fused' : one kernel launch ; 'graph' : one launch of a CUDA graph of one step, as MuJoCo Warp
                cudaGraphExec_t exec = nullptr;
                if (mode == "graph") {
                    cudaGraph_t graph;
                    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
                    fused_kernel<<<grid, c.blocks, 0, stream>>>(scene, states.data(), states.data(), batch, 1);
                    check(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
                    check(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");
                    check(cudaGraphDestroy(graph), "cudaGraphDestroy");
                }

                // as a controller : launch one step of all robots, then wait for the result
                std::vector<double> ms;
                for (std::uint32_t k = 0; k < st.warmup + st.steps; ++k) {
                    const auto t0 = std::chrono::steady_clock::now();
                    if (exec != nullptr) {
                        check(cudaGraphLaunch(exec, stream), "cudaGraphLaunch");
                    } else {
                        fused_kernel<<<grid, c.blocks, 0, stream>>>(scene, states.data(), states.data(), batch, 1);
                    }
                    check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
                    const auto t1 = std::chrono::steady_clock::now();
                    if (k >= st.warmup) {
                        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                    }
                }
                check(cudaGetLastError(), "kernel launch");
                if (exec != nullptr) {
                    cudaGraphExecDestroy(exec);
                }

                for (std::size_t k = 0; k < ms.size(); ++k) {
                    csv << "featherstone," << mode << ",implicit," << batch << "," << k << "," << ms[k] << "\n";
                }
                const std::size_t model_bytes = sizeof(Scene);
                const std::size_t state_bytes = states.size() * sizeof(quadruped::RobotState);
                const std::size_t total_bytes = model_bytes + state_bytes;
                mem_csv << "featherstone," << mode << ",implicit," << batch << "," << model_bytes << "," << state_bytes << "," << total_bytes << "," << static_cast<double>(total_bytes) / 1.0e6 << "\n";

                std::vector<double> sorted = ms;
                std::sort(sorted.begin(), sorted.end());
                log("step time " + mode + " batch " + std::to_string(batch) + " : " + std::to_string(sorted[sorted.size() / 2]) + " ms, memory " + std::to_string(static_cast<double>(total_bytes) / 1.0e6) + " MB");
            }
        }

        cudaStreamDestroy(stream);
    }

} // namespace peach::featherstone::verification
