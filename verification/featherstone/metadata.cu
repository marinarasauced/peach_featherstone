#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "common.cuh"
#include "suites.hpp"


namespace peach::featherstone::verification {

    namespace {

        std::string quoted(
            const std::string& s
        )
        {
            std::string out = "\"";
            for (const char ch : s) {
                if (ch == '"' || ch == '\\') { out += '\\'; }
                out += ch;
            }

            return out + "\"";
        }


        template <typename T>
        std::string list(
            const std::vector<T>& values
        )
        {
            std::ostringstream o;
            o.precision(9);
            o << "[";
            for (std::size_t i = 0; i < values.size(); ++i) {
                o << (i ? ", " : "");
                if constexpr (std::is_same_v<T, std::string>) {
                    o << quoted(values[i]);
                } else {
                    o << values[i];
                }
            }
            o << "]";

            return o.str();
        }

    } // namespace


    void write_metadata(
        const Parameters& parameters,
        const std::filesystem::path& out
    )
    {
        const quadruped::Description& robot = configured_robot(parameters);
        const quadruped::Model model = robot.dynamics();

        int device = 0;
        cudaDeviceProp prop{};
        check(cudaGetDevice(&device), "cudaGetDevice");
        check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
        int runtime = 0;
        int driver = 0;
        cudaRuntimeGetVersion(&runtime);
        cudaDriverGetVersion(&driver);

        std::vector<std::string> joints;
        std::vector<float> home(robot.home_positions, robot.home_positions + NQ);
        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                joints.emplace_back(robot.joint_names[l][j]);
            }
        }

        const StepThroughputParameters& t = parameters.step_throughput;
        const DropParameters& d = parameters.drop;
        const ContactStabilityParameters& s = parameters.contact_stability;
        const ContactPenetrationParameters& p = parameters.contact_penetration;
        const FlightParameters& fl = parameters.flight;
        const AccuracyParameters& a = parameters.accuracy;
        const EnergyParameters& e = parameters.energy;
        const ControlParameters& u = parameters.controls;
        const HorizonLatencyParameters& hl = parameters.horizon_latency;

        std::filesystem::create_directories(out);
        std::ofstream f(out / "metadata.json");
        f.precision(9);
        f << "{\n"
          << "  \"robot\": {\n"
          << "    \"name\": " << quoted(robot.name) << ",\n"
          << "    \"joints\": " << list(joints) << ",\n"
          << "    \"home_positions\": " << list(home) << ",\n"
          << "    \"foot_radius\": " << model.foot_radius << ",\n"
          << "    \"standing_height\": " << standing_state(robot).pose.position.z << "\n"
          << "  },\n"
          << "  \"device\": {\n"
          << "    \"name\": " << quoted(prop.name) << ",\n"
          << "    \"compute_capability\": " << quoted(std::to_string(prop.major) + "." + std::to_string(prop.minor)) << ",\n"
          << "    \"multiprocessors\": " << prop.multiProcessorCount << ",\n"
          << "    \"cuda_runtime\": " << runtime << ",\n"
          << "    \"cuda_driver\": " << driver << "\n"
          << "  },\n"
          << "  \"seed\": " << parameters.seed << ",\n"
          << "  \"gains\": {\"kp\": " << parameters.gains.kp << ", \"kd\": " << parameters.gains.kd << "},\n"
          << "  \"contact\": {\"stiffness\": " << parameters.contact.stiffness << ", \"damping\": " << parameters.contact.damping
          << ", \"friction\": " << parameters.contact.friction << ", \"slip\": " << parameters.contact.slip << ", \"epsilon\": " << parameters.contact.epsilon << "},\n"
          << "  \"step_throughput\": {\"batches\": " << list(t.batches) << ", \"steps\": " << t.steps << ", \"repeats\": " << t.repeats << ", \"warmup\": " << t.warmup
          << ", \"step_size\": " << t.step_size << ", \"modes\": " << list(t.modes) << ", \"blocks\": " << t.blocks << "},\n"
          << "  \"step_time\": {\"steps\": " << parameters.step_time.steps << ", \"warmup\": " << parameters.step_time.warmup << "},\n"
          << "  \"drop\": {\"duration\": " << d.duration << ", \"drop_height\": " << d.drop_height << ", \"tilt\": " << d.tilt
          << ", \"min_height\": " << d.min_height << ", \"max_height\": " << d.max_height << ", \"max_speed\": " << d.max_speed << "},\n"
          << "  \"contact_stability\": {\"step_size_min\": " << s.step_size_min << ", \"step_size_max\": " << s.step_size_max << ", \"scan\": " << s.scan << ", \"iterations\": " << s.iterations
          << ", \"stiffness_min\": " << s.stiffness_min << ", \"stiffness_max\": " << s.stiffness_max << ", \"stiffnesses\": " << s.stiffnesses << ", \"trials\": " << s.trials << "},\n"
          << "  \"contact_penetration\": {\"step_size_min\": " << p.step_size_min << ", \"step_size_max\": " << p.step_size_max << ", \"step_sizes\": " << p.step_sizes
          << ", \"stiffness_min\": " << p.stiffness_min << ", \"stiffness_max\": " << p.stiffness_max << ", \"stiffnesses\": " << p.stiffnesses
          << ", \"trials\": " << p.trials << ", \"window\": " << p.window << "},\n"
          << "  \"flight\": {\"angle\": " << fl.angle << ", \"rate\": " << fl.rate << ", \"torque\": " << fl.torque << ", \"trajectories\": " << fl.trajectories
          << ", \"height\": " << fl.height << ", \"duration\": " << fl.duration << ", \"record_period\": " << fl.record_period << ", \"step_sizes\": " << list(fl.step_sizes) << "},\n"
          << "  \"accuracy\": {\"states\": " << a.states << ", \"base_rate\": " << a.base_rate << ", \"base_speed\": " << a.base_speed
          << ", \"joint_rate\": " << a.joint_rate << ", \"torque\": " << a.torque << ", \"acceleration\": " << a.acceleration << "},\n"
          << "  \"energy\": {\"angle\": " << e.angle << ", \"rate\": " << e.rate << ", \"trajectories\": " << e.trajectories << ", \"height\": " << e.height
          << ", \"duration\": " << e.duration << ", \"record_period\": " << e.record_period << ", \"step_sizes\": " << list(e.step_sizes) << "},\n"
          << "  \"controls\": {\"rollouts\": " << u.rollouts << ", \"duration\": " << u.duration << ", \"knot_period\": " << u.knot_period
          << ", \"sigma\": " << u.sigma << ", \"correlation_time\": " << u.correlation_time << "},\n"
          << "  \"rollout_divergence\": {\"step_sizes\": " << list(parameters.rollout_divergence.step_sizes) << ", \"stiffnesses\": " << list(parameters.rollout_divergence.stiffnesses) << "},\n"
          << "  \"horizon_latency\": {\"batches\": " << list(hl.batches) << ", \"horizons\": " << list(hl.horizons) << ", \"step_size\": " << hl.step_size
          << ", \"repeats\": " << hl.repeats << ", \"warmup\": " << hl.warmup << "}\n"
          << "}\n";
    }

} // namespace peach::featherstone::verification
