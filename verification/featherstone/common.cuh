#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include "config.hpp"
#include "peach_featherstone/contact/huntcrossley.cuh"
#include "peach_featherstone/quadruped.cuh"
#include "peach_featherstone/quadruped/models.cuh"
#include "peach_featherstone/terrain.cuh"


namespace peach::featherstone::verification {

    namespace contact = peach::featherstone::contact;
    namespace terrain = peach::featherstone::terrain;
    namespace quadruped = peach::featherstone::quadruped;

    using quadruped::LEGS;
    using quadruped::NQ;


    /**
     * @brief Throws if a CUDA call failed.
     * 
     * @param status Status of the call.
     * @param what Name of the call.
     */
    inline void check(
        cudaError_t status,
        const char* what
    )
    {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string(what) + " : " + cudaGetErrorString(status));
        }
    }


    /**
     * @brief Array in device memory.
     * 
     * @tparam T Element type.
     */
    template <typename T>
    class DeviceArray {
    public:

        explicit DeviceArray(
            std::size_t count
        ) :
            count_(count)
        {
            check(cudaMalloc(&data_, count * sizeof(T)), "cudaMalloc");
        }

        DeviceArray(const DeviceArray&) = delete;
        DeviceArray& operator=(const DeviceArray&) = delete;

        ~DeviceArray()
        {
            cudaFree(data_);
        }

        T* data() const { return data_; }
        std::size_t size() const { return count_; }

        void upload(
            const std::vector<T>& host
        )
        {
            check(cudaMemcpy(data_, host.data(), count_ * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
        }

        std::vector<T> download(
        ) const
        {
            std::vector<T> host(count_);
            check(cudaMemcpy(host.data(), data_, count_ * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy");

            return host;
        }

    private:

        T* data_ = nullptr;
        std::size_t count_;
    };


    /**
     * @brief Returns the number of blocks that cover a count.
     */
    inline unsigned int blocks(
        std::size_t count,
        unsigned int block
    )
    {
        return static_cast<unsigned int>((count + block - 1) / block);
    }


    /**
     * @brief Small deterministic random generator on the host and on the device (PCG32).
     */
    struct Random {

        std::uint64_t state;


        /**
         * @brief Makes the generator of one stream of a seed.
         * 
         * @param seed Seed.
         * @param stream Index of the stream.
         * 
         * @return The generator.
         */
        __host__ __device__ static Random from(
            std::uint64_t seed,
            std::uint64_t stream
        )
        {
            std::uint64_t z = seed + 0x9E3779B97F4A7C15ull * (stream + 1);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;

            return {z ^ (z >> 31)};
        }


        /**
         * @brief Returns a uniform sample in [0, 1).
         */
        __host__ __device__ float uniform(
        )
        {
            const std::uint64_t old = state;
            state = old * 6364136223846793005ull + 1442695040888963407ull;
            const std::uint32_t xorshifted = static_cast<std::uint32_t>(((old >> 18) ^ old) >> 27);
            const std::uint32_t rot = static_cast<std::uint32_t>(old >> 59);
            const std::uint32_t x = (xorshifted >> rot) | (xorshifted << ((32 - rot) & 31));

            return static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
        }


        /**
         * @brief Returns a uniform sample in [-a, a).
         */
        /**
         * @brief Returns a standard normal value (Box-Muller).
         */
        __host__ __device__ float normal(
        )
        {
            const float u1 = fmaxf(uniform(), 1.0e-7f);
            const float u2 = uniform();

            return sqrtf(-2.0f * logf(u1)) * cosf(6.28318531f * u2);
        }


        __host__ __device__ float symmetric(
            float a
        )
        {
            return a * (2.0f * uniform() - 1.0f);
        }


        /**
         * @brief Returns a vector with uniform components in [-a, a).
         */
        __host__ __device__ peach::math::Vector3f vector3(
            float a
        )
        {
            const float x = symmetric(a);
            const float y = symmetric(a);
            const float z = symmetric(a);

            return {x, y, z};
        }


    };


    /**
     * @brief Returns a uniform random orientation.
     */
    inline peach::math::Quaternionf random_orientation(
        Random& g
    )
    {
        const float u1 = g.uniform();
        const float u2 = 6.28318531f * g.uniform();
        const float u3 = 6.28318531f * g.uniform();
        const float a = std::sqrt(1.0f - u1);
        const float b = std::sqrt(u1);

        return peach::math::Quaternionf{a * std::cos(u2), a * std::sin(u2), b * std::cos(u3), b * std::sin(u3)}.normalized();
    }


    /**
     * @brief Returns the Hunt-Crossley model of the parameters.
     */
    inline contact::HuntCrossley contact_model(
        const ContactParameters& p
    )
    {
        return {p.stiffness, p.damping, p.friction, p.slip, p.epsilon};
    }


    /**
     * @brief Returns the joint command that holds the home pose with PD gains.
     */
    __host__ __device__ inline quadruped::Command hold_command(
        const quadruped::RobotState& home,
        Gains gains
    )
    {
        quadruped::Command c{};

        for (int l = 0; l < LEGS; ++l) {
            for (int j = 0; j < 3; ++j) {
                c.joint[3 * l + j] = {home.state.q[l][j], 0.0f, gains.kp, gains.kd, 0.0f};
            }
        }

        return c;
    }


    /**
     * @brief Returns the robot in the home pose, moved up or down so that its lowest foot sphere touches the floor at z = 0.
     */
    inline quadruped::RobotState standing_state(
        const quadruped::Description& robot
    )
    {
        quadruped::RobotState s = robot.home_state();
        const quadruped::Model model = robot.dynamics();
        quadruped::LegTransforms transforms[LEGS];
        model.bodies.transforms(s.state.q, transforms);

        float lowest = INFINITY;
        for (int l = 0; l < LEGS; ++l) {
            const quadruped::Foot f = quadruped::Foot::from_leg(model.bodies.legs[l], transforms[l], s.pose, s.state.base_velocity, s.state.qd[l]);
            lowest = std::fmin(lowest, f.position.z - model.foot_radius);
        }
        s.pose.position.z -= lowest;

        return s;
    }


    /**
     * @brief Opens a CSV file for writing with 9 significant digits, creating parent directories, or throws.
     */
    inline std::ofstream open_csv(
        const std::filesystem::path& path
    )
    {
        std::filesystem::create_directories(path.parent_path());
        std::ofstream csv(path);
        if (!csv) {
            throw std::runtime_error("cannot write " + path.string());
        }
        csv.precision(9);

        return csv;
    }


    /**
     * @brief Returns the robot description of the parameters, or throws.
     */
    inline const quadruped::Description& configured_robot(
        const Parameters& parameters
    )
    {
        const quadruped::Description* robot = quadruped::find_model(parameters.robot);
        if (robot == nullptr) {
            std::string known;
            for (const quadruped::Description& r : quadruped::MODELS) {
                known += (known.empty() ? "" : ", ") + std::string(r.name);
            }
            throw std::invalid_argument("robot '" + parameters.robot + "' is not compiled in ; known robots : " + known);
        }

        return *robot;
    }

} // namespace peach::featherstone::verification
