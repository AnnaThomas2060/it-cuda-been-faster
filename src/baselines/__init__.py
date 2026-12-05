"""Hand-written reference CUDA kernels, one per registered task.

Owner: Mohamed Ziyadh Mohamed.

Standalone reference code: not imported by the pipeline, and not compiled or
benchmarked. Each kernel exposes ``torch::Tensor run_cuda(torch::Tensor x)``,
the same entry point as the teacher kernels in ``data.example_store``.
"""

from pathlib import Path

KERNEL_DIR = Path(__file__).with_name("kernels")


def baseline_source(task_id: str) -> str:
    """Return the CUDA source of the baseline kernel for ``task_id``."""
    path = KERNEL_DIR / f"{task_id}.cu"
    if not path.is_file():
        raise KeyError(f"No baseline kernel for task {task_id}.")
    return path.read_text(encoding="utf-8")


__all__ = ["KERNEL_DIR", "baseline_source"]
