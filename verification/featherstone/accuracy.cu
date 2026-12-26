#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common.cuh"
#include "suites.hpp"


namespace peach::featherstone::verification {

    namespace {

        using quadruped::NV;
        using quadruped::NX;

        constexpr int FEET = 3 * LEGS;                  ///< foot position or velocity components
        constexpr int MASS = NV * (NV + 1) / 2;         ///< upper triangle of the mass matrix, row by row
        constexpr int OUTPUTS = 2 * FEET + NV + MASS + NV + 1;

        namespace column {
            constexpr int FOOT_POSITION = 0;
            constexpr int FOOT_VELOCITY = FOOT_POSITION + FEET;
            constexpr int INVERSE_DYNAMICS = FOOT_VELOCITY + FEET;
            constexpr int MASS_MATRIX = INVERSE_DYNAMICS + NV;
            constexpr int FORWARD_DYNAMICS = MASS_MATRIX + MASS;
            constexpr int MIN_PIVOT = FORWARD_DYNAMICS + NV;
        } // namespace column


        /**
         * @brief Inputs of one state : the state vector, the joint torques, and the generalized acceleration of the inverse dynamics.
         */
        struct Input {
            float x[NX];
            float tau[LEGS][3];
            float acceleration[NV];
        };


        /**
         * @brief Returns entry (i, j) of the dense mass matrix in the generalized velocity order : base angular, base linear, joints leg by leg.
         */
        __device__ float mass_entry(
            const quadruped::MassMatrix& m,
            const peach::math::Symmetric6f& base,
            int i,
            int j
        )
        {
            if (i > j) {
                const int k = i;
                i = j;
                j = k;
            }
            if (j < 6) {
                return base.get(i, j);
            }
            const int l = (j - 6) / 3;
            const int b = (j - 6) % 3;
            if (i < 6) {
                const peach::math::Force6f& c = m.coupling[l][b];

                return i < 3 ? c.angular[i] : c.linear[i - 3];
            }
            if ((i - 6) / 3 != l) {
                return 0.0f;
            }
            const peach::math::Symmetric3f& s = m.legs[l];
            const int a = (i - 6) % 3;
            const float row[3][3] = {{s.xx, s.xy, s.xz}, {s.xy, s.yy, s.yz}, {s.xz, s.yz, s.zz}};

            return row[a][b];
        }


        __global__ void evaluate_kernel(
            quadruped::Model model,
            const Input* inputs,
            float* outputs,
            std::size_t count
        )
        {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count) { return; }

            const Input& in = inputs[i];
            float* out = outputs + i * OUTPUTS;
            const quadruped::RobotState s = quadruped::RobotState::from_array(in.x);
            const peach::math::Vector3f gravity = s.pose.gravity(model.gravity);
            const quadruped::ExternalForces none = quadruped::ExternalForces::zero();

            quadruped::LegTransforms transforms[LEGS];
            model.bodies.transforms(s.state.q, transforms);

            for (int l = 0; l < LEGS; ++l) {
                const quadruped::Foot f = quadruped::Foot::from_leg(model.bodies.legs[l], transforms[l], s.pose, s.state.base_velocity, s.state.qd[l]);
                f.position.to_array(out + column::FOOT_POSITION + 3 * l);
                f.velocity.to_array(out + column::FOOT_VELOCITY + 3 * l);
            }

            const quadruped::GeneralizedAcceleration a = quadruped::GeneralizedAcceleration::from_array(in.acceleration);
            model.bodies.inverse_dynamics(transforms, s.state, gravity, a, none).to_array(out + column::INVERSE_DYNAMICS);

            const quadruped::MassMatrix m = model.bodies.mass_matrix(transforms);
            const peach::math::Symmetric6f base = m.base.to_symmetric6();
            int k = column::MASS_MATRIX;
            for (int r = 0; r < static_cast<int>(NV); ++r) {
                for (int c = r; c < static_cast<int>(NV); ++c) {
                    out[k++] = mass_entry(m, base, r, c);
                }
            }

            model.bodies.forward_dynamics(s.state, gravity, in.tau, none).to_array(out + column::FORWARD_DYNAMICS);
            out[column::MIN_PIVOT] = m.factor().min_pivot();
        }


        /**
         * @brief Returns random states with a uniform orientation, joint positions in the joint ranges, velocities, torques, and accelerations.
         */
        std::vector<Input> random_inputs(
            const quadruped::Model& model,
            const AccuracyParameters& c,
            std::uint64_t seed
        )
        {
            std::vector<Input> out(c.states);
            for (std::uint32_t n = 0; n < c.states; ++n) {
                Random g = Random::from(seed, 0xACC0000ull + n);
                quadruped::RobotState s{};
                s.pose.position = {g.symmetric(1.0f), g.symmetric(1.0f), 0.5f + g.uniform()};
                s.pose.orientation = random_orientation(g);
                s.state.base_velocity = {g.vector3(c.base_rate), g.vector3(c.base_speed)};
                for (int l = 0; l < LEGS; ++l) {
                    for (int j = 0; j < 3; ++j) {
                        const joint::Limits& limit = model.joint_limits[l][j];
                        s.state.q[l][j] = limit.position_lower + (limit.position_upper - limit.position_lower) * g.uniform();
                        s.state.qd[l][j] = g.symmetric(c.joint_rate);
                        out[n].tau[l][j] = g.symmetric(c.torque * limit.torque_limit);
                    }
                }
                s.to_array(out[n].x);
                for (int k = 0; k < static_cast<int>(NV); ++k) {
                    out[n].acceleration[k] = g.symmetric(c.acceleration);
                }
            }

            return out;
        }


        std::string fields(
            const std::string& prefix,
            int n
        )
        {
            std::string out;
            for (int k = 0; k < n; ++k) {
                out += "," + prefix + std::to_string(k);
            }

            return out;
        }

    } // namespace


    void accuracy(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    )
    {
        const AccuracyParameters& c = parameters.accuracy;
        const quadruped::Model model = configured_robot(parameters).dynamics();
        const std::vector<Input> inputs = random_inputs(model, c, parameters.seed);
        log("accuracy : " + std::to_string(c.states) + " states");

        DeviceArray<Input> device_inputs(inputs.size());
        DeviceArray<float> device_outputs(inputs.size() * OUTPUTS);
        device_inputs.upload(inputs);
        evaluate_kernel<<<blocks(inputs.size(), 64), 64>>>(model, device_inputs.data(), device_outputs.data(), inputs.size());
        check(cudaGetLastError(), "evaluate_kernel");
        check(cudaDeviceSynchronize(), "evaluate_kernel");
        const std::vector<float> outputs = device_outputs.download();

        const std::filesystem::path dir = out / "data" / "accuracy";
        std::ofstream states = open_csv(dir / "states.csv");
        states << "state" << fields("x", NX) << fields("tau", 3 * LEGS) << fields("a", NV) << "\n";
        for (std::size_t n = 0; n < inputs.size(); ++n) {
            const Input& in = inputs[n];
            states << n;
            for (float v : in.x) { states << "," << v; }
            for (int l = 0; l < LEGS; ++l) {
                for (int j = 0; j < 3; ++j) { states << "," << in.tau[l][j]; }
            }
            for (float v : in.acceleration) { states << "," << v; }
            states << "\n";
        }

        std::ofstream csv = open_csv(dir / "featherstone.csv");
        csv << "state" << fields("foot_position", FEET) << fields("foot_velocity", FEET) << fields("inverse_dynamics", NV)
            << fields("mass_matrix", MASS) << fields("forward_dynamics", NV) << ",min_pivot\n";
        for (std::size_t n = 0; n < inputs.size(); ++n) {
            csv << n;
            for (int k = 0; k < OUTPUTS; ++k) { csv << "," << outputs[n * OUTPUTS + k]; }
            csv << "\n";
        }
    }

} // namespace peach::featherstone::verification
