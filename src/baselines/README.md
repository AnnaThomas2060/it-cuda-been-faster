# Baselines

Owner: Mohamed Ziyadh Mohamed

Status: these kernels are written but have not yet been compiled, verified or benchmarked. They are future work and are not used in any reported result.

## Overview
Hand-written CUDA reference kernels, one for each task registered in `data/tasks.py`.
Each file in `kernels/` exposes `torch::Tensor run_cuda(torch::Tensor x)`, the same
entry point the teacher kernels and model-generated kernels use.

| Task | File | Approach |
| :--- | :--- | :--- |
| `swish` | `kernels/swish.cu` | Vectorized `float4` grid-stride loop with a scalar tail |
| `column_max` | `kernels/column_max.cu` | 32-column tiles, coalesced reads, shared-memory combine over dim 0 |
| `channel_rmsnorm` | `kernels/channel_rmsnorm.cu` | One block per row, warp-shuffle sum of squares |
| `average_pooling_2d` | `kernels/average_pooling_2d.cu` | One thread per output element, 2x2 window |
| `softmax` | `kernels/softmax.cu` | One block per row, warp-shuffle max and sum reductions |
| `cumsum` | `kernels/cumsum.cu` | One block per row, per-thread chunk scan plus warp-shuffle prefix of chunk totals |

`src.baselines.baseline_source(task_id)` returns a kernel's source as a string.

## Status
These kernels are standalone reference code. They are not used by the training or
evaluation pipeline, and they were written after the project's GPU budget was spent,
so they have **not** been compiled, verified for correctness, or benchmarked.

The baseline numbers the pipeline actually reports come from elsewhere:
- PyTorch eager and `torch.compile` timings: `scripts/benchmark_baselines.py`.
- Verified teacher kernels and their measured RTX 3090 speedups:
  `data/example_store.py` and `data/teacher_measurements.json`.

## Future work
- Compile and verify each kernel against its task with the existing verifier
  (`engine.compiler.compile_kernel_ex` and `engine.verifier.verify_kernel`).
- Add a hand-written column to `scripts/benchmark_baselines.py`.
- Use per-task baseline speedups as the plausibility ceiling in
  `src/analytics/fake_gain.py`, in place of the fixed 10x limit.
