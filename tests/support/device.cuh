#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include "support/math.cuh"


namespace support {

    /// Number of inputs in a device test.
    inline constexpr int SAMPLES = 64;

    /// Threads per block of `evaluate_kernel`.
    inline constexpr unsigned int BLOCK = 64;


    namespace impl {

        struct Free {

            void operator()(void* p) const { cudaFree(p); }
        };


        template <typename T>
        using DevicePointer = std::unique_ptr<T, Free>;

    } // namespace impl


    template <typename F, typename I>
    __global__ void evaluate_kernel(
        const I* in,
        float* out,
        std::size_t count,
        std::size_t outputs
    )
    {
        const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

        if (i < count) {
            F{}(in[i], out + i * outputs);
        }
    }


    /**
     * @brief Runs the evaluator `F` on the host and on the device and expects the same outputs.
     * 
     * @tparam F Evaluator with `__host__ __device__ void operator()(const I&, float*) const`.
     * @tparam I Input type.
     * 
     * @param inputs Inputs, one for each thread.
     * @param outputs Number of floats that `F` writes for each input.
     * @param tolerance Relative tolerance of `near`.
     */
    template <typename F, typename I>
    void expect_device_matches_host(
        const std::vector<I>& inputs,
        std::size_t outputs,
        double tolerance
    )
    {
        const std::size_t count = inputs.size();
        std::vector<float> host(count * outputs, 0.0f);
        std::vector<float> device(count * outputs, 0.0f);

        for (std::size_t i = 0; i < count; ++i) {
            F{}(inputs[i], host.data() + i * outputs);
        }

        I* raw_in = nullptr;
        float* raw_out = nullptr;

        ASSERT_EQ(cudaMalloc(&raw_in, count * sizeof(I)), cudaSuccess);
        const impl::DevicePointer<I> in(raw_in);
        ASSERT_EQ(cudaMalloc(&raw_out, device.size() * sizeof(float)), cudaSuccess);
        const impl::DevicePointer<float> out(raw_out);

        ASSERT_EQ(cudaMemcpy(in.get(), inputs.data(), count * sizeof(I), cudaMemcpyHostToDevice), cudaSuccess);
        // NaN bytes, so that an output that F does not write fails the check.
        ASSERT_EQ(cudaMemset(out.get(), 0xFF, device.size() * sizeof(float)), cudaSuccess);

        const unsigned int blocks = static_cast<unsigned int>((count + BLOCK - 1) / BLOCK);
        evaluate_kernel<F><<<blocks, BLOCK>>>(in.get(), out.get(), count, outputs);

        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(device.data(), out.get(), device.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);

        for (std::size_t e = 0; e < host.size(); ++e) {
            EXPECT_TRUE(near(host[e], device[e], tolerance)) << "output " << e << ": " << host[e] << " against " << device[e];
        }
    }

} // namespace support
