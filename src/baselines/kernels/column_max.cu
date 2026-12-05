// Baseline: torch.max(x, dim=0).values.
// Each block owns 32 adjacent columns (coalesced reads); 8 thread rows split the
// reduction over dim 0 and combine through shared memory. NaN propagates like torch.
#include "torch/extension.h"
#include "cuda_runtime.h"
#include "c10/cuda/CUDAStream.h"
#include "c10/cuda/CUDAException.h"
#include <math.h>

#define TILE_X 32
#define TILE_Y 8

__device__ __forceinline__ float nan_max(float a, float b) {
    return (b > a || isnan(b)) ? b : a;
}

__global__ void column_max_kernel(
    const float* __restrict__ input, float* __restrict__ output, int64_t rows, int64_t cols
) {
    __shared__ float partial[TILE_Y][TILE_X + 1];
    int64_t col = (int64_t)blockIdx.x * TILE_X + threadIdx.x;
    float m = -INFINITY;
    if (col < cols) {
        for (int64_t r = threadIdx.y; r < rows; r += TILE_Y) {
            m = nan_max(m, input[r * cols + col]);
        }
    }
    partial[threadIdx.y][threadIdx.x] = m;
    __syncthreads();
    if (threadIdx.y == 0 && col < cols) {
        for (int i = 1; i < TILE_Y; ++i) {
            m = nan_max(m, partial[i][threadIdx.x]);
        }
        output[col] = m;
    }
}

torch::Tensor run_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "column_max baseline expects a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "column_max baseline expects float32");
    TORCH_CHECK(x.dim() >= 1 && x.size(0) > 0, "column_max baseline needs a non-empty dim 0");
    auto x_contig = x.contiguous();
    auto output = torch::empty(x_contig.sizes().slice(1), x_contig.options());
    int64_t rows = x_contig.size(0);
    int64_t cols = x_contig.numel() / rows;
    if (cols == 0) {
        return output;
    }
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_contig.device().index());
    dim3 block(TILE_X, TILE_Y);
    int grid = (int)((cols + TILE_X - 1) / TILE_X);
    column_max_kernel<<<grid, block, 0, stream>>>(
        x_contig.data_ptr<float>(), output.data_ptr<float>(), rows, cols
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
