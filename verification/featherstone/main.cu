#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "config.hpp"
#include "suites.hpp"


namespace {

    using peach::featherstone::verification::Log;
    using peach::featherstone::verification::Parameters;
    using Suite = std::function<void(const Parameters&, const std::filesystem::path&, const Log&)>;


    const std::vector<std::pair<std::string, Suite>> SUITES = {
        {"step_throughput", peach::featherstone::verification::step_throughput},
        {"step_time", peach::featherstone::verification::step_time},
        {"contact_stability", peach::featherstone::verification::contact_stability},
        {"contact_penetration", peach::featherstone::verification::contact_penetration},
        {"flight", peach::featherstone::verification::flight},
        {"accuracy", peach::featherstone::verification::accuracy},
        {"energy", peach::featherstone::verification::energy},
        {"rollout_divergence", peach::featherstone::verification::rollout_divergence},
        {"horizon_latency", peach::featherstone::verification::horizon_latency},
    };


    constexpr const char* USAGE =
        "usage: peach_featherstone_verification [--suites A,B] [--robot NAME] [--output DIR] [--seed N]\n"
        "\n"
        "Writes the featherstone data of the verification suites to DIR/data/<suite>/ and DIR/metadata.json.\n"
        "Default DIR : verification/results/NAME in the peach_featherstone source folder ; default NAME : unitree_go2.\n"
        "Suites : step_throughput, step_time (also step_memory), contact_stability, contact_penetration, flight, accuracy, energy,\n"
        "        rollout_divergence, horizon_latency ; default : all.\n";


    std::vector<std::string> split(
        const std::string& s
    )
    {
        std::vector<std::string> out;
        std::stringstream in(s);
        for (std::string item; std::getline(in, item, ',');) {
            if (!item.empty()) {
                out.push_back(item);
            }
        }

        return out;
    }

} // namespace


int main(
    int argc,
    char** argv
)
{
    Parameters parameters;
    bool output_set = false;
    std::vector<std::string> selected;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "-h" || arg == "--help") {
            std::fputs(USAGE, stdout);

            return 0;
        } else if (arg == "--suites" && has_value) {
            selected = split(argv[++i]);
        } else if (arg == "--robot" && has_value) {
            parameters.robot = argv[++i];
        } else if (arg == "--output" && has_value) {
            parameters.output = argv[++i];
            output_set = true;
        } else if (arg == "--seed" && has_value) {
            parameters.seed = std::stoull(argv[++i]);
        } else {
            std::fprintf(stderr, "unknown or incomplete argument : %s\n%s", arg.c_str(), USAGE);

            return 2;
        }
    }
    for (const std::string& name : selected) {
        bool known = false;
        for (const auto& [suite, run] : SUITES) {
            known = known || suite == name;
        }
        if (!known) {
            std::fprintf(stderr, "unknown suite : %s\n%s", name.c_str(), USAGE);

            return 2;
        }
    }

    if (!output_set) {
        parameters.output = (std::filesystem::path(PEACH_FEATHERSTONE_VERIFICATION_DIR) / "results" / parameters.robot).string();
    }
    const std::filesystem::path out = parameters.output;
    const Log log = [](const std::string& message) { std::printf("featherstone %s\n", message.c_str()); std::fflush(stdout); };

    try {
        peach::featherstone::verification::write_metadata(parameters, out);
        std::printf("featherstone robot %s, output %s\n", parameters.robot.c_str(), out.c_str());
        for (const auto& [suite, run] : SUITES) {
            if (!selected.empty() && std::find(selected.begin(), selected.end(), suite) == selected.end()) {
                continue;
            }
            const auto start = std::chrono::steady_clock::now();
            run(parameters, out, log);
            std::printf("featherstone %s done in %.1f s\n", suite.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error : %s\n", e.what());

        return 1;
    }

    return 0;
}
