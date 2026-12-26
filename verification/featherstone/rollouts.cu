#include <chrono>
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

        constexpr int JOINTS = 3 * LEGS;


        /**
         * @brief Sampled joint targets of all rollouts, knot by knot.
         */
        struct Controls {
            std::uint32_t rollouts;
            std::uint32_t knots;
            std::vector<float> targets;                 ///< rollouts x knots x JOINTS
        };


        /**
         * @brief Everything a rollout needs besides its controls.
         */
        struct Rollout {
            quadruped::Model model;
            contact::HuntCrossley contact;
            quadruped::RobotState start;
            Gains gains;
            float h;
            float knot_period;
            float min_height;
            float max_height;
            float max_speed;
        };


        /**
         * @brief End of a rollout : 0 none, 1 non-finite state, 3 base too high, 4 base too fast.
         * A fall (base below the lowest height, through the floor because only the feet have contact) does not end a rollout.
         */
        struct Outcome {
            int reason;
            int step;                                   ///< step of the divergence, -1 for none
            int fall_step;                              ///< first step with the base too low, -1 for none
            float peak_penetration;                     ///< m
        };


        Controls sample_controls(
            const quadruped::RobotState& home,
            const ControlParameters& c,
            std::uint64_t seed
        )
        {
            const std::uint32_t knots = static_cast<std::uint32_t>(std::lround(c.duration / c.knot_period));
            const float rho = std::exp(-c.knot_period / c.correlation_time);
            const float innovation = std::sqrt(1.0f - rho * rho);
            Controls out{c.rollouts, knots, std::vector<float>(static_cast<std::size_t>(c.rollouts) * knots * JOINTS)};

            for (std::uint32_t r = 0; r < c.rollouts; ++r) {
                Random g = Random::from(seed + 3, r);
                float e[JOINTS];
                for (int j = 0; j < JOINTS; ++j) {
                    e[j] = c.sigma * g.normal();
                }
                for (std::uint32_t k = 0; k < knots; ++k) {
                    for (int j = 0; j < JOINTS; ++j) {
                        if (k > 0) {
                            e[j] = rho * e[j] + innovation * c.sigma * g.normal();
                        }
                        out.targets[(static_cast<std::size_t>(r) * knots + k) * JOINTS + j] = home.state.q[j / 3][j % 3] + e[j];
                    }
                }
            }

            return out;
        }


        void write_controls(
            const Controls& controls,
            const std::filesystem::path& path
        )
        {
            std::ofstream csv = open_csv(path);
            csv << "rollout,knot";
            for (int j = 0; j < JOINTS; ++j) { csv << ",target" << j; }
            csv << "\n";
            for (std::uint32_t r = 0; r < controls.rollouts; ++r) {
                for (std::uint32_t k = 0; k < controls.knots; ++k) {
                    csv << r << "," << k;
                    for (int j = 0; j < JOINTS; ++j) { csv << "," << controls.targets[(static_cast<std::size_t>(r) * controls.knots + k) * JOINTS + j]; }
                    csv << "\n";
                }
            }
        }


        __device__ __forceinline__ bool finite(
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
         * @brief Runs one rollout per thread with the controls of rollout (thread index modulo rollouts), knot by knot.
         */
        __global__ void rollout_kernel(
            Rollout p,
            const float* targets,
            std::uint32_t rollouts,
            std::uint32_t knots,
            std::uint32_t steps,
            Outcome* outcomes,
            quadruped::RobotState* ends,
            std::size_t count
        )
        {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count) { return; }

            const float* own = targets + static_cast<std::size_t>(i % rollouts) * knots * JOINTS;
            const terrain::HeightPlane ground{};
            quadruped::RobotState s = p.start;
            quadruped::Command command{};
            Outcome out{0, -1, -1, 0.0f};

            for (std::uint32_t k = 0; k < steps; ++k) {
                const std::uint32_t knot = min(static_cast<std::uint32_t>((static_cast<float>(k) + 0.5f) * p.h / p.knot_period), knots - 1);
                for (int j = 0; j < JOINTS; ++j) {
                    command.joint[j] = {own[knot * JOINTS + j], 0.0f, p.gains.kp, p.gains.kd, 0.0f};
                }
                const quadruped::Step step = p.model.step(s, command, ground, p.contact, p.h);
                s = step.next;
                if (outcomes != nullptr) {
                    for (int l = 0; l < LEGS; ++l) {
                        out.peak_penetration = fmaxf(out.peak_penetration, step.contacts[l].penetration);
                    }
                    const peach::math::Vector3f v = s.pose.orientation.to_world(s.state.base_velocity.linear);
                    const float z = s.pose.position.z;
                    if (out.fall_step < 0 && z < p.min_height) {
                        out.fall_step = static_cast<int>(k);
                    }
                    const int reason = !finite(s) ? 1 : (z > p.max_height ? 3 : (v.norm() > p.max_speed ? 4 : 0));
                    if (reason != 0) {
                        out.reason = reason;
                        out.step = static_cast<int>(k);
                        break;
                    }
                }
            }

            if (outcomes != nullptr) { outcomes[i] = out; }
            if (ends != nullptr) { ends[i] = s; }
        }


        Rollout make_rollout(
            const Parameters& parameters,
            const quadruped::Description& robot,
            float h,
            float stiffness
        )
        {
            const quadruped::RobotState home = standing_state(robot);
            const DropParameters& d = parameters.drop;
            Rollout p{};
            p.model = robot.dynamics().with_implicit_contact(home.state.q, h, parameters.gains.kd);
            p.contact = contact_model(parameters.contact);
            p.contact.stiffness = stiffness;
            p.start = home;
            p.gains = parameters.gains;
            p.h = h;
            p.knot_period = parameters.controls.knot_period;
            p.min_height = d.min_height;
            p.max_height = d.max_height;
            p.max_speed = d.max_speed;

            return p;
        }

    } // namespace


    void rollout_divergence(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    )
    {
        const quadruped::Description& robot = configured_robot(parameters);
        const ControlParameters& c = parameters.controls;
        const Controls controls = sample_controls(robot.home_state(), c, parameters.seed);
        const std::filesystem::path dir = out / "data" / "rollout_divergence";
        write_controls(controls, dir / "controls.csv");

        DeviceArray<float> targets(controls.targets.size());
        targets.upload(controls.targets);
        DeviceArray<Outcome> outcomes(controls.rollouts);

        std::ofstream csv = open_csv(dir / "featherstone.csv");
        csv << "simulator,contact,stiffness,step_size,rollout,diverged,reason,step,fell,fall_step,peak_penetration\n";
        for (const float stiffness : parameters.rollout_divergence.stiffnesses) {
            for (const float h : parameters.rollout_divergence.step_sizes) {
                const std::uint32_t steps = static_cast<std::uint32_t>(std::lround(c.duration / h));
                rollout_kernel<<<blocks(controls.rollouts, 64), 64>>>(make_rollout(parameters, robot, h, stiffness), targets.data(), controls.rollouts, controls.knots, steps, outcomes.data(), nullptr, controls.rollouts);
                check(cudaGetLastError(), "rollout_kernel");
                const std::vector<Outcome> host = outcomes.download();
                std::uint32_t diverged = 0;
                std::uint32_t fell = 0;
                for (std::uint32_t r = 0; r < controls.rollouts; ++r) {
                    const int d = host[r].reason != 0 ? 1 : 0;
                    const int f = host[r].fall_step >= 0 ? 1 : 0;
                    csv << "featherstone,implicit," << stiffness << "," << h << "," << r << "," << d << "," << host[r].reason << "," << host[r].step << "," << f << "," << host[r].fall_step << "," << host[r].peak_penetration << "\n";
                    diverged += static_cast<std::uint32_t>(d);
                    fell += static_cast<std::uint32_t>(f);
                }
                log("rollout_divergence : stiffness " + std::to_string(stiffness) + ", h " + std::to_string(h) + " s : " + std::to_string(diverged) + " diverged, " + std::to_string(fell) + " fell, of " + std::to_string(controls.rollouts));
            }
        }
    }


    void horizon_latency(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    )
    {
        const quadruped::Description& robot = configured_robot(parameters);
        const HorizonLatencyParameters& c = parameters.horizon_latency;
        const Controls controls = sample_controls(robot.home_state(), parameters.controls, parameters.seed);
        const Rollout p = make_rollout(parameters, robot, c.step_size, parameters.contact.stiffness);

        DeviceArray<float> targets(controls.targets.size());
        targets.upload(controls.targets);

        std::ofstream csv = open_csv(out / "data" / "horizon_latency" / "featherstone.csv");
        csv << "simulator,mode,batch,horizon,step_size,repeat,milliseconds,finite\n";
        for (const std::uint64_t batch : c.batches) {
            DeviceArray<quadruped::RobotState> ends(batch);
            for (const std::uint32_t horizon : c.horizons) {
                for (std::uint32_t r = 0; r < c.warmup + c.repeats; ++r) {
                    const auto t0 = std::chrono::steady_clock::now();
                    rollout_kernel<<<blocks(batch, 64), 64>>>(p, targets.data(), controls.rollouts, controls.knots, horizon, nullptr, ends.data(), batch);
                    check(cudaGetLastError(), "rollout_kernel");
                    check(cudaDeviceSynchronize(), "rollout_kernel");
                    const double ms = 1.0e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    if (r < c.warmup) { continue; }
                    std::size_t ok = 0;
                    for (const quadruped::RobotState& s : ends.download()) {
                        float x[quadruped::NX];
                        s.to_array(x);
                        bool good = true;
                        for (float v : x) { good = good && std::isfinite(v); }
                        ok += good ? 1 : 0;
                    }
                    const double finite = static_cast<double>(ok) / static_cast<double>(batch);
                    csv << "featherstone,fused," << batch << "," << horizon << "," << c.step_size << "," << (r - c.warmup) << "," << ms << "," << finite << "\n";
                }
            }
            log("horizon_latency : batch " + std::to_string(batch) + " done");
        }
    }

} // namespace peach::featherstone::verification
