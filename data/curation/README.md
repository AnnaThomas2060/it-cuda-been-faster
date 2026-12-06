# Data Curation

This folder documents how the benchmark, teacher kernels and SFT data were chosen. In total we collected and audited about 16,700 items across five sources (1,250 + 270 + 6,000 + 8,920 + 256).

## Sources

| Source | Link | Volume | Audit and curation findings | Use in the final study |
| --- | --- | --- | --- | --- |
| CUDA-L1 release | https://github.com/deepreinforce-ai/CUDA-L1 | 1,250 GPU/task entries (1,064 non-empty, 415 unique hashes) | Only 85 of 250 A100 entries declare `__global__`. Positive eager mean 3.05x vs. median 1.40x (top 12 of 241 entries make up 47% of the sum); on H100 the top 11 of 227 make up 61% | Teacher kernel bodies were extracted and stream-repaired. Motivated the `__global__` filter and median reporting |
| KernelBench | https://github.com/ScalingIntelligence/KernelBench | 270 PyTorch reference tasks (Levels 1 to 4) | Screened task semantics; flagged degenerate ops (for example Level 2 Task 83, whose clamp makes the output always 0) | Defined the 6-task float32 split and the fast_p metrics |
| CUDA-Agent-Ops-6K | https://huggingface.co/datasets/BytedTsinghua-SIA/CUDA-Agent-Ops-6K | 6,000 workloads (5,648 unique hashes) | Deduplicated by SHA-256; provenance hashes recorded | Retained for future multi-task scaling only |
| cudaLLM SFT | https://huggingface.co/datasets/ByteDance-Seed/cudaLLM-data (`sft_cuda_llm_r1.parquet`) | 8,920 prompt/response pairs | Screened format and potential overlap with holdout tasks | Excluded from SFT to keep the holdout split clean |
| Team starter corpus | Not included in this repository (team-internal). | 256 hand-written CUDA files | Catalogued coalescing, shared-memory tree and warp-shuffle patterns (Mohamed Ziyadh Mohamed) | Informed the teacher stream repairs and roofline baselines |

## Curated final split

- 6 tasks in `data/tasks.py`: 3 training (`swish`, `column_max`, `channel_rmsnorm`) and 3 holdout (`average_pooling_2d`, `softmax`, `cumsum`).
- 9 verified teacher kernels in `data/example_store.py`, extracted from CUDA-L1 and repaired: all now launch on PyTorch's current CUDA stream, and the float4 swish tail bug is fixed.
- Measured speedups in `data/teacher_measurements.json`, timed on an RTX 3090 under the strict protocol (1,000 cases, Compute Sanitizer memcheck, 30 s paired timing).
- Used for: Stage-1 SFT (the 6 training-task teachers), Arm A example seeding, and strict evaluation.
