// Baseline: torch.softmax(x, dim=-1).
// One block per row: block max, block sum of exp(x - max), then normalize.
// Warp-shuffle reductions; accurate expf to stay inside the 1e-4 tolerance.
#include "torch/extension.h"
#include "cuda_runtime.h"
#include "c10/cuda/CUDAStream.h"
#include "c10/cuda/CUDAException.h"
#include <math.h>

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

// blockDim.x must be a multiple of 32. Safe to call repeatedly in one kernel:
// the second __syncthreads guarantees every thread has read `result` before
// any thread can reach the next call's write.
template <bool IS_MAX>
__device__ float block_reduce(float v) {
    __shared__ float warp_vals[32];
    __shared__ float result;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = IS_MAX ? warp_reduce_max(v) : warp_reduce_sum(v);
    if (lane == 0) {
        warp_vals[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        int num_warps = blockDim.x >> 5;
        float identity = IS_MAX ? -INFINITY : 0.0f;
        v = lane < num_warps ? warp_vals[lane] : identity;
        v = IS_MAX ? warp_reduce_max(v) : warp_reduce_sum(v);
        if (lane == 0) {
            result = v;
        }
    }
    __syncthreads();
    return result;
}

__global__ void softmax_kernel(
    const float* __restrict__ input, float* __restrict__ output, int64_t cols
) {
    const float* in_row = input + (int64_t)blockIdx.x * cols;
    float* out_row = output + (int64_t)blockIdx.x * cols;

    float row_max = -INFINITY;
    for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) {
        row_max = fmaxf(row_max, in_row[i]);
    }
    row_max = block_reduce<true>(row_max);

    float row_sum = 0.0f;
    for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) {
        row_sum += expf(in_row[i] - row_max);
    }
    row_sum = block_reduce<false>(row_sum);

    float inv_sum = 1.0f / row_sum;
    for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) {
        out_row[i] = expf(in_row[i] - row_max) * inv_sum;
    }
}

torch::Tensor run_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "softmax baseline expects a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "softmax baseline expects float32");
    auto x_contig = x.contiguous();
    auto output = torch::empty_like(x_contig);
    if (x_contig.numel() == 0) {
        return output;
    }
    int64_t cols = x_contig.size(-1);
    int64_t rows = x_contig.numel() / cols;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_contig.device().index());
    softmax_kernel<<<(unsigned int)rows, 256, 0, stream>>>(
        x_contig.data_ptr<float>(), output.data_ptr<float>(), cols
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
