#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "config.hpp"


namespace peach::featherstone::verification {

    /// Receiver of the progress messages of a suite.
    using Log = std::function<void(const std::string&)>;


    /**
     * @brief Writes the robot model, the GPU, and the parameters to `metadata.json`.
     * 
     * @param parameters Parameters.
     * @param out Output directory.
     */
    void write_metadata(
        const Parameters& parameters,
        const std::filesystem::path& out
    );


    /**
     * @brief Measures the steps per second of batches of robots on the GPU and writes `data/step_throughput/featherstone.csv`.
     * 
     * @param parameters Parameters.
     * @param out Output directory.
     * @param log Progress messages.
     */
    void step_throughput(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    );


    /**
     * @brief Measures the wall time and GPU memory of single steps of batches of robots, each one launch and wait, and writes `data/step_time/featherstone.csv` and `data/step_memory/featherstone.csv`.
     * 
     * @param parameters Parameters.
     * @param out Output directory.
     * @param log Progress messages.
     */
    void step_time(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    );


    /**
     * @brief Bisects the largest stable step size of drops for each stiffness, and writes `data/contact_stability/featherstone.csv`.
     * 
     * @param parameters Parameters.
     * @param out Output directory.
     * @param log Progress messages.
     */
    void contact_stability(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    );


    /**
     * @brief Runs drops on a grid of step sizes and stiffness values, and writes their penetration to `data/contact_penetration/featherstone.csv`.
     * 
     * @param parameters Parameters.
     * @param out Output directory.
     * @param log Progress messages.
     */
    void contact_penetration(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    );


    /**
     * @brief Runs free flights without contact in each mode of `step_throughput.modes`, and writes `data/flight/inputs.csv` and `data/flight/featherstone.csv`.
     * 
     * @param parameters Parameters.
     * @param out Output directory.
     * @param log Progress messages.
     */
    void flight(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    );


    /**
     * @brief Evaluates the kinematics and dynamics of random states, and writes `data/accuracy/states.csv` and `data/accuracy/featherstone.csv`.
     * 
     * @param parameters Parameters.
     * @param out Output directory.
     * @param log Progress messages.
     */
    void accuracy(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    );


    /**
     * @brief Runs free flights without gravity, damping, or torques, and writes `data/energy/featherstone.csv`.
     * 
     * @param parameters Parameters.
     * @param out Output directory.
     * @param log Progress messages.
     */
    void energy(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    );


    /**
     * @brief Runs rollouts with sampled controls at each step size and stiffness, and writes `data/rollout_divergence/controls.csv` and `data/rollout_divergence/featherstone.csv`.
     * 
     * @param parameters Parameters.
     * @param out Output directory.
     * @param log Progress messages.
     */
    void rollout_divergence(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    );


    /**
     * @brief Times one horizon of a batch of rollouts with a wait, and writes `data/horizon_latency/featherstone.csv`.
     * 
     * @param parameters Parameters.
     * @param out Output directory.
     * @param log Progress messages.
     */
    void horizon_latency(
        const Parameters& parameters,
        const std::filesystem::path& out,
        const Log& log
    );

} // namespace peach::featherstone::verification
