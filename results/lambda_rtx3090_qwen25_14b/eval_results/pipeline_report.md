# End-to-End Pipeline Report

- Profile: `qwen25_14b`
- Output root: `outputs_qwen25_14b`

## Stage Timings
- grpo_arm_a: 14042.6s
- grpo_arm_b: 9055.9s
- eval_sft: 1363.5s
- eval_arm_b: 933.8s
- eval_arm_a: 722.8s
- eval_sft_unscored_diag: 681.2s
- eval_sft_diag: 279.2s
- eval_arm_b_mt: 2269.6s
- eval_arm_a_mt: 2269.9s
- compare_all: 0.1s
- compare_training: 0.0s
- compare_holdout: 0.0s
- analytics: 0.3s

## Checkpoint Evaluation Summary (Single-Turn Greedy)

| Checkpoint | Correctness | Unresolved Timing | Fast >= 1.0x | Fast >= 1.1x | Median Speedup | Mean Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Control | 16.7% | 0 | 16.7% | 16.7% | 2.41x | 380.7 |
| SFT Warmup | 16.7% | 0 | 16.7% | 16.7% | 2.41x | 368.8 |
| Arm B (Reference-Only) | 33.3% | 0 | 16.7% | 16.7% | 1.33x | 371.7 |
| Arm A (Contrastive) | 16.7% | 0 | 16.7% | 16.7% | 2.41x | 371.2 |
| SFT Unscored Diagnostic (Train) | 33.3% | 0 | 0.0% | 0.0% | 0.56x | 453.7 |
| SFT Scored Diagnostic (Train) | 0.0% | 0 | 0.0% | 0.0% | 0.00x | 429.7 |
| Arm B (Multi-Turn Ablation) | 33.3% | 0 | 33.3% | 33.3% | 3.69x | 1398.7 |
| Arm A (Multi-Turn Ablation) | 16.7% | 0 | 16.7% | 16.7% | 2.41x | 1417.0 |

## Training Diagnostics: Arm A (Contrastive)
- Rollout steps: 12
- Actual optimizer steps: 23
- Zero-advantage groups skipped: 60
- Groups with >=2 scored examples: 36
- Groups falling back to reference-only: 0

## Training Diagnostics: Arm B (Reference-Only)
- Rollout steps: 12
- Actual optimizer steps: 51
- Zero-advantage groups skipped: 12
- Groups with >=2 scored examples: 0
- Groups falling back to reference-only: 36

## Arm A vs Arm B Paired Comparison (All Tasks)
- Arm A median: 0.0000x
- Arm B median: 0.0000x
- Paired median diff: +0.0000x CI [-0.13, 0.0]
- Wins A=0, Ties=5, Wins B=1

## Failure Mode Taxonomy Across Checkpoints

| Checkpoint | Compiled | Numerically Correct | Unresolved Timing | Stable Pass |
| :--- | ---: | ---: | ---: | ---: |
| Base Control | 100.0% | 16.7% | 0 | 16.7% |
| SFT Warmup | 100.0% | 16.7% | 0 | 16.7% |
| Arm B (Single-Turn) | 100.0% | 33.3% | 0 | 33.3% |
| Arm A (Single-Turn) | 100.0% | 16.7% | 0 | 16.7% |

## Turn-by-Turn Refinement (Arm B Multi-Turn)

| Turn | Attempts | OK Rate | Mean Speedup (OK) |
| ---: | ---: | ---: | ---: |
| 0 | 6 | 33.3% | 1.28x |
| 1 | 5 | 0.0% | 0.00x |
| 2 | 5 | 20.0% | 4.96x |
| 3 | 4 | 0.0% | 0.00x |

## Turn-by-Turn Refinement (Arm A Multi-Turn)

| Turn | Attempts | OK Rate | Mean Speedup (OK) |
| ---: | ---: | ---: | ---: |
| 0 | 6 | 16.7% | 2.41x |
| 1 | 5 | 0.0% | 0.00x |
| 2 | 5 | 0.0% | 0.00x |
| 3 | 5 | 0.0% | 0.00x |

## Top Generated Kernel Showcase (Arm A: swish, 2.41x)

```cpp
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>

__global__ void swish_kernel(const float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = x[idx];
        float sigmoid_val = 1.0f / (1.0f + expf(-val));
        y[idx] = val * sigmoid_val;
    }
}

torch::Tensor run_cuda(torch::Tensor x) {
    x = x.contiguous();
    if (x.numel() == 0) {
        return torch::empty_like(x);
    }

    auto* input_data = x.data_ptr<float>();
    auto output = torch::empty_like(x);
    auto* output_data = output.data_ptr<float>();

    int threads_per_block = 256;
    int blocks_per_grid = (x.numel() + threads_per_block - 1) / threads_per_block;

    swish_kernel<<<blocks_per_grid, threads_per_block, 0, c10::cuda::getCurrentCUDAStream(x.device().index())>>>(input_data, output_data, x.numel());

    return output;
}
```
