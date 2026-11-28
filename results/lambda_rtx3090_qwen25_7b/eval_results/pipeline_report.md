# End-to-End Pipeline Report

- Profile: `qwen25_7b`
- Output root: `outputs_qwen25_7b`

## Stage Timings
- sft: 36.2s
- grpo_arm_a: 10701.3s
- grpo_arm_b: 13374.2s
- eval_sft: 1085.6s
- eval_arm_b: 1241.4s
- eval_arm_a: 670.2s
- eval_sft_unscored_diag: 204.7s
- eval_sft_diag: 153.2s
- eval_arm_b_mt: 2969.1s
- eval_arm_a_mt: 1958.6s
- compare_all: 0.0s
- compare_training: 0.0s
- compare_holdout: 0.0s
- analytics: 0.2s

## Checkpoint Evaluation Summary (Single-Turn Greedy)

| Checkpoint | Correctness | Unresolved Timing | Fast >= 1.0x | Fast >= 1.1x | Median Speedup | Mean Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Control | 16.7% | 0 | 16.7% | 16.7% | 2.42x | 382.8 |
| SFT Warmup | 16.7% | 0 | 0.0% | 0.0% | 0.15x | 349.3 |
| Arm B (Reference-Only) | 50.0% | 0 | 16.7% | 16.7% | 0.73x | 345.2 |
| Arm A (Contrastive) | 50.0% | 0 | 16.7% | 16.7% | 0.15x | 329.7 |
| SFT Unscored Diagnostic (Train) | 0.0% | 0 | 0.0% | 0.0% | 0.00x | 422.0 |
| SFT Scored Diagnostic (Train) | 0.0% | 0 | 0.0% | 0.0% | 0.00x | 409.7 |
| Arm B (Multi-Turn Ablation) | 50.0% | 0 | 16.7% | 16.7% | 0.74x | 1312.0 |
| Arm A (Multi-Turn Ablation) | 50.0% | 0 | 16.7% | 16.7% | 0.15x | 1326.7 |

## Training Diagnostics: Arm A (Contrastive)
- Rollout steps: 12
- Actual optimizer steps: 21
- Zero-advantage groups skipped: 59
- Groups with >=2 scored examples: 36
- Groups falling back to reference-only: 0

## Training Diagnostics: Arm B (Reference-Only)
- Rollout steps: 12
- Actual optimizer steps: 53
- Zero-advantage groups skipped: 17
- Groups with >=2 scored examples: 0
- Groups falling back to reference-only: 36

## Arm A vs Arm B Paired Comparison (All Tasks)
- Arm A median: 0.0050x
- Arm B median: 0.0700x
- Paired median diff: +0.0000x CI [-0.365, 0.01]
- Wins A=2, Ties=3, Wins B=1

## Failure Mode Taxonomy Across Checkpoints

| Checkpoint | Compiled | Numerically Correct | Unresolved Timing | Stable Pass |
| :--- | ---: | ---: | ---: | ---: |
| Base Control | 66.7% | 16.7% | 0 | 16.7% |
| SFT Warmup | 66.7% | 16.7% | 0 | 16.7% |
| Arm B (Single-Turn) | 83.3% | 50.0% | 0 | 50.0% |
| Arm A (Single-Turn) | 83.3% | 50.0% | 0 | 50.0% |

## Turn-by-Turn Refinement (Arm B Multi-Turn)

| Turn | Attempts | OK Rate | Mean Speedup (OK) |
| ---: | ---: | ---: | ---: |
| 0 | 6 | 50.0% | 1.10x |
| 1 | 5 | 40.0% | 0.40x |
| 2 | 5 | 40.0% | 0.40x |
| 3 | 5 | 40.0% | 0.40x |

## Turn-by-Turn Refinement (Arm A Multi-Turn)

| Turn | Attempts | OK Rate | Mean Speedup (OK) |
| ---: | ---: | ---: | ---: |
| 0 | 6 | 50.0% | 0.86x |
| 1 | 5 | 20.0% | 0.01x |
| 2 | 5 | 20.0% | 0.01x |
| 3 | 5 | 20.0% | 0.01x |

## Top Generated Kernel Showcase (Arm A: swish, 2.41x)

```cpp
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>

__global__ void swish_kernel(float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = x[idx];
        y[idx] = val * (1.0f / (1.0f + exp(-val)));
    }
}

torch::Tensor run_cuda(torch::Tensor x) {
    if (x.numel() == 0) {
        return x;
    }

    auto y = torch::empty_like(x);
    const int n = x.numel();
    const int threads_per_block = 256;
    const int blocks_per_grid = (n + threads_per_block - 1) / threads_per_block;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index());
    swish_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);

    return y;
}
```
