// Baseline: avg_pool2d(x, kernel_size=2, stride=2) on NCHW input.
// One thread per output element; odd trailing rows/columns are dropped (floor),
// matching torch's default ceil_mode=False.
#include "torch/extension.h"
#include "cuda_runtime.h"
#include "c10/cuda/CUDAStream.h"
#include "c10/cuda/CUDAException.h"

__global__ void avg_pool2d_kernel(
    const float* __restrict__ input, float* __restrict__ output,
    int64_t planes, int64_t in_h, int64_t in_w, int64_t out_h, int64_t out_w
) {
    int64_t total = planes * out_h * out_w;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int64_t ow = idx % out_w;
        int64_t oh = (idx / out_w) % out_h;
        int64_t plane = idx / (out_w * out_h);
        const float* top = input + plane * in_h * in_w + (2 * oh) * in_w + 2 * ow;
        const float* bottom = top + in_w;
        output[idx] = (top[0] + top[1] + bottom[0] + bottom[1]) * 0.25f;
    }
}

torch::Tensor run_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "avg_pool2d baseline expects a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "avg_pool2d baseline expects float32");
    TORCH_CHECK(x.dim() == 4, "avg_pool2d baseline expects NCHW input");
    auto x_contig = x.contiguous();
    int64_t n = x_contig.size(0), c = x_contig.size(1);
    int64_t in_h = x_contig.size(2), in_w = x_contig.size(3);
    int64_t out_h = in_h / 2, out_w = in_w / 2;
    auto output = torch::empty({n, c, out_h, out_w}, x_contig.options());
    int64_t total = output.numel();
    if (total == 0) {
        return output;
    }
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_contig.device().index());
    const int block_size = 256;
    int64_t blocks = (total + block_size - 1) / block_size;
    int grid = (int)(blocks < 65535 ? blocks : 65535);
    avg_pool2d_kernel<<<grid, block_size, 0, stream>>>(
        x_contig.data_ptr<float>(), output.data_ptr<float>(),
        n * c, in_h, in_w, out_h, out_w
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
