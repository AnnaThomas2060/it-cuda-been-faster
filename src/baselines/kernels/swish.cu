// Baseline: swish(x) = x * sigmoid(x), elementwise.
// Vectorized float4 loads/stores with a grid-stride loop and a scalar tail.
#include "torch/extension.h"
#include "cuda_runtime.h"
#include "c10/cuda/CUDAStream.h"
#include "c10/cuda/CUDAException.h"
#include <stdint.h>

__device__ __forceinline__ float swish(float v) {
    return v / (1.0f + expf(-v));
}

__global__ void swish_vec4_kernel(
    const float4* __restrict__ input, float4* __restrict__ output, int64_t n_vec
) {
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_vec; i += stride) {
        float4 v = input[i];
        v.x = swish(v.x);
        v.y = swish(v.y);
        v.z = swish(v.z);
        v.w = swish(v.w);
        output[i] = v;
    }
}

__global__ void swish_scalar_kernel(
    const float* __restrict__ input, float* __restrict__ output, int64_t start, int64_t n
) {
    int64_t i = start + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        output[i] = swish(input[i]);
    }
}

torch::Tensor run_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "swish baseline expects a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "swish baseline expects float32");
    auto x_contig = x.contiguous();
    auto output = torch::empty_like(x_contig);
    int64_t n = x_contig.numel();
    if (n == 0) {
        return output;
    }
    const float* in_ptr = x_contig.data_ptr<float>();
    float* out_ptr = output.data_ptr<float>();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_contig.device().index());

    // A contiguous view can still start at an unaligned storage offset.
    bool aligned = (reinterpret_cast<uintptr_t>(in_ptr) % 16 == 0) &&
                   (reinterpret_cast<uintptr_t>(out_ptr) % 16 == 0);
    int64_t n_vec = aligned ? n / 4 : 0;
    const int block_size = 256;

    if (n_vec > 0) {
        int64_t blocks = (n_vec + block_size - 1) / block_size;
        int grid = (int)(blocks < 65535 ? blocks : 65535);
        swish_vec4_kernel<<<grid, block_size, 0, stream>>>(
            reinterpret_cast<const float4*>(in_ptr), reinterpret_cast<float4*>(out_ptr), n_vec
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    int64_t tail_start = n_vec * 4;
    int64_t tail = n - tail_start;
    if (tail > 0) {
        int grid = (int)((tail + block_size - 1) / block_size);
        swish_scalar_kernel<<<grid, block_size, 0, stream>>>(in_ptr, out_ptr, tail_start, n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}
