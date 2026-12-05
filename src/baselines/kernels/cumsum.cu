// Baseline: torch.cumsum(x, dim=-1).
// One block per row. Each thread scans a contiguous chunk serially, the chunk
// totals are combined with a two-level warp-shuffle exclusive scan, and each
// thread rescans its chunk adding its offset.
// Chunked reads are strided across threads (not coalesced); staging the row in
// shared memory would fix that for rows up to ~12k floats.
#include "torch/extension.h"
#include "cuda_runtime.h"
#include "c10/cuda/CUDAStream.h"
#include "c10/cuda/CUDAException.h"

#define BLOCK_SIZE 256

__global__ void cumsum_kernel(
    const float* __restrict__ input, float* __restrict__ output, int64_t cols
) {
    __shared__ float warp_totals[32];
    const float* in_row = input + (int64_t)blockIdx.x * cols;
    float* out_row = output + (int64_t)blockIdx.x * cols;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    int64_t chunk = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int64_t begin = threadIdx.x * chunk;
    int64_t end = begin + chunk < cols ? begin + chunk : cols;

    float total = 0.0f;
    for (int64_t i = begin; i < end; ++i) {
        total += in_row[i];
    }

    // Inclusive scan of chunk totals within each warp.
    float inclusive = total;
    for (int offset = 1; offset < 32; offset <<= 1) {
        float up = __shfl_up_sync(0xffffffff, inclusive, offset);
        if (lane >= offset) {
            inclusive += up;
        }
    }
    if (lane == 31) {
        warp_totals[warp] = inclusive;
    }
    __syncthreads();

    // Inclusive scan of the per-warp totals, done by warp 0.
    if (warp == 0) {
        float w = lane < (BLOCK_SIZE / 32) ? warp_totals[lane] : 0.0f;
        for (int offset = 1; offset < 32; offset <<= 1) {
            float up = __shfl_up_sync(0xffffffff, w, offset);
            if (lane >= offset) {
                w += up;
            }
        }
        warp_totals[lane] = w;
    }
    __syncthreads();

    float running = (inclusive - total) + (warp > 0 ? warp_totals[warp - 1] : 0.0f);
    for (int64_t i = begin; i < end; ++i) {
        running += in_row[i];
        out_row[i] = running;
    }
}

torch::Tensor run_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "cumsum baseline expects a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "cumsum baseline expects float32");
    auto x_contig = x.contiguous();
    auto output = torch::empty_like(x_contig);
    if (x_contig.numel() == 0) {
        return output;
    }
    int64_t cols = x_contig.size(-1);
    int64_t rows = x_contig.numel() / cols;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_contig.device().index());
    cumsum_kernel<<<(unsigned int)rows, BLOCK_SIZE, 0, stream>>>(
        x_contig.data_ptr<float>(), output.data_ptr<float>(), cols
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
