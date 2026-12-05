// Baseline: x * rsqrt(mean(x * x, dim=-1) + eps), eps = 1e-5.
// One block per row: warp-shuffle block reduction for the sum of squares,
// then a second pass over the row (served from L1/L2) to scale.
#include "torch/extension.h"
#include "cuda_runtime.h"
#include "c10/cuda/CUDAStream.h"
#include "c10/cuda/CUDAException.h"

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

// blockDim.x must be a multiple of 32.
__device__ float block_reduce_sum(float v) {
    __shared__ float warp_sums[32];
    __shared__ float result;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) {
        warp_sums[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        int num_warps = blockDim.x >> 5;
        v = lane < num_warps ? warp_sums[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            result = v;
        }
    }
    __syncthreads();
    return result;
}

__global__ void rmsnorm_kernel(
    const float* __restrict__ input, float* __restrict__ output, int64_t cols, float eps
) {
    const float* in_row = input + (int64_t)blockIdx.x * cols;
    float* out_row = output + (int64_t)blockIdx.x * cols;
    float sum_sq = 0.0f;
    for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = in_row[i];
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);
    float scale = rsqrtf(sum_sq / (float)cols + eps);
    for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) {
        out_row[i] = in_row[i] * scale;
    }
}

torch::Tensor run_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "channel_rmsnorm baseline expects a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "channel_rmsnorm baseline expects float32");
    auto x_contig = x.contiguous();
    auto output = torch::empty_like(x_contig);
    if (x_contig.numel() == 0) {
        return output;
    }
    int64_t cols = x_contig.size(-1);
    int64_t rows = x_contig.numel() / cols;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_contig.device().index());
    rmsnorm_kernel<<<(unsigned int)rows, 256, 0, stream>>>(
        x_contig.data_ptr<float>(), output.data_ptr<float>(), cols, 1e-5f
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
