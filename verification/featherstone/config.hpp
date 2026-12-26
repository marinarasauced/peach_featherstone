#pragma once

#include <cstdint>
#include <string>
#include <vector>


namespace peach::featherstone::verification {

    /**
     * @brief PD gains that hold the home pose, as in controllers_mppi.
     */
    struct Gains {
        float kp = 60.0f;                               ///< Nm/rad
        float kd = 5.0f;                                ///< Nms/rad
    };


    /**
     * @brief Hunt-Crossley contact, as in controllers_mppi.
     */
    struct ContactParameters {
        float stiffness = 26500.0f;                     ///< N/m^1.5
        float damping = 5.0f;                           ///< s/m
        float friction = 0.5f;
        float slip = 0.1f;                              ///< m/s
        float epsilon = 0.0001f;                        ///< m/s
    };


    /**
     * @brief Steps per second of batches of robots.
     */
    struct StepThroughputParameters {
        std::vector<std::uint64_t> batches = {64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384};
        std::uint32_t steps = 1000;                     ///< steps of each robot in one repeat
        std::uint32_t repeats = 5;
        std::uint32_t warmup = 10;                      ///< repeats before the timed repeats
        float step_size = 0.002f;                       ///< s
        std::vector<std::string> modes = {"fused", "graph"};
        std::uint32_t blocks = 64;                      ///< threads per block
    };


    /**
     * @brief Wall time of one launch of one step of all robots and a wait, as a controller does.
     */
    struct StepTimeParameters {
        std::uint32_t steps = 1000;                     ///< timed steps of each batch
        std::uint32_t warmup = 10;
    };


    /**
     * @brief Drops of a robot that holds the home pose with the implicit Hunt-Crossley contact, and the bounds of a diverged robot.
     */
    struct DropParameters {
        float duration = 2.0f;                          ///< s
        float drop_height = 0.4f;                       ///< m
        float tilt = 0.2f;                              ///< rad ; trial 0 is level ; the other trials have a random tilt
        float min_height = 0.03f;                       ///< m ; a base below it fell (rollout_divergence) ; a drop that sinks below it is not diverged
        float max_height = 5.0f;                        ///< m
        float max_speed = 50.0f;                        ///< m/s
    };


    /**
     * @brief Largest stable step size of drops for each stiffness : a scan, then a bisection in log scale.
     */
    struct ContactStabilityParameters {
        float step_size_min = 0.0005f;                  ///< s
        float step_size_max = 0.05f;                    ///< s
        std::uint32_t scan = 32;
        std::uint32_t iterations = 12;
        float stiffness_min = 1000.0f;                  ///< N/m^1.5
        float stiffness_max = 10000000.0f;              ///< N/m^1.5
        std::uint32_t stiffnesses = 128;
        std::uint32_t trials = 32;
    };


    /**
     * @brief Penetration of drops on a grid of step sizes and stiffness values.
     */
    struct ContactPenetrationParameters {
        float step_size_min = 0.0005f;                  ///< s
        float step_size_max = 0.05f;                    ///< s
        std::uint32_t step_sizes = 48;
        float stiffness_min = 1000.0f;                  ///< N/m^1.5
        float stiffness_max = 10000000.0f;              ///< N/m^1.5
        std::uint32_t stiffnesses = 48;
        std::uint32_t trials = 4;
        float window = 0.5f;                            ///< s ; end part of a drop of the steady penetration
    };


    /**
     * @brief Free flights without contact ; MuJoCo is the reference.
     */
    struct FlightParameters {
        float angle = 0.5f;                             ///< rad ; largest joint deviation from the home pose
        float rate = 2.0f;                              ///< m/s, rad/s
        float torque = 2.0f;                            ///< Nm
        std::uint32_t trajectories = 32;
        float height = 1.0f;                            ///< m
        float duration = 1.0f;                          ///< s
        float record_period = 0.02f;                    ///< s ; a multiple of each step size
        std::vector<float> step_sizes = {0.0001f, 0.0002f, 0.0005f, 0.001f, 0.002f, 0.005f, 0.01f, 0.02f};
    };


    /**
     * @brief Free flights without gravity, damping, torques, contact, or joint limits ; the energy must stay constant.
     */
    struct EnergyParameters {
        float angle = 0.5f;                             ///< rad ; largest joint deviation from the home pose
        float rate = 2.0f;                              ///< m/s, rad/s
        std::uint32_t trajectories = 32;
        float height = 1.0f;                            ///< m
        float duration = 5.0f;                          ///< s
        float record_period = 0.05f;                    ///< s ; a multiple of each step size
        std::vector<float> step_sizes = {0.0005f, 0.001f, 0.002f, 0.005f, 0.01f};
    };


    /**
     * @brief Random states of the instantaneous accuracy against MuJoCo ; all quantities use the same states.
     */
    struct AccuracyParameters {
        std::uint32_t states = 2000;
        float base_rate = 4.0f;                         ///< rad/s ; largest base angular velocity component
        float base_speed = 2.0f;                        ///< m/s ; largest base linear velocity component
        float joint_rate = 10.0f;                       ///< rad/s
        float torque = 1.0f;                            ///< fraction of the torque limit of each joint
        float acceleration = 50.0f;                     ///< rad/s^2, m/s^2 ; largest generalized acceleration component
    };


    /**
     * @brief Sampled joint targets as an MPPI controller makes them : home pose plus AR(1) noise, held for one knot period.
     */
    struct ControlParameters {
        std::uint32_t rollouts = 256;                   ///< distinct control sequences
        float duration = 2.0f;                          ///< s
        float knot_period = 0.02f;                      ///< s ; plan period of the controller
        float sigma = 0.3f;                             ///< rad ; stationary standard deviation of the noise
        float correlation_time = 0.2f;                  ///< s
    };


    /**
     * @brief Rollouts from the home pose on the ground with sampled controls, at each step size and stiffness.
     */
    struct RolloutDivergenceParameters {
        std::vector<float> step_sizes = {0.0005f, 0.001f, 0.002f, 0.004f, 0.005f, 0.01f, 0.02f};
        std::vector<float> stiffnesses = {26500.0f, 265000.0f, 2650000.0f};   ///< N/m^1.5
    };


    /**
     * @brief Wall time of one horizon of a batch of rollouts, as one controller iteration with a wait.
     */
    struct HorizonLatencyParameters {
        std::vector<std::uint64_t> batches = {256, 512, 1024, 2048, 4096};
        std::vector<std::uint32_t> horizons = {50, 100, 250, 500};             ///< steps
        float step_size = 0.002f;                       ///< s
        std::uint32_t repeats = 20;
        std::uint32_t warmup = 3;
    };


    /**
     * @brief Parameters of all suites.
     */
    struct Parameters {
        std::string robot = "unitree_go2";
        std::string output = "results";
        std::uint64_t seed = 42;
        Gains gains;
        ContactParameters contact;
        StepThroughputParameters step_throughput;
        StepTimeParameters step_time;
        DropParameters drop;
        ContactStabilityParameters contact_stability;
        ContactPenetrationParameters contact_penetration;
        FlightParameters flight;
        AccuracyParameters accuracy;
        EnergyParameters energy;
        ControlParameters controls;
        RolloutDivergenceParameters rollout_divergence;
        HorizonLatencyParameters horizon_latency;
    };

} // namespace peach::featherstone::verification
