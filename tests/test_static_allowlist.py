"""Static checks must allow host-side setup helpers but still block compute shortcuts."""

import pytest

from engine.compiler import run_static_checks

KERNEL = """
__global__ void k(const float* x, float* y, int n) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i];
}}
torch::Tensor run_cuda(torch::Tensor x) {{
    {host}
    return y;
}}
"""


@pytest.mark.parametrize("host", [
    "auto y = torch::empty({x.numel()}, torch::dtype(torch::kFloat32).device(x.device()));",
    "auto y = torch::zeros_like(x);",
    "auto y = torch::empty_strided(x.sizes(), x.strides(), x.options());",
    "at::DeviceGuard guard(x.device()); auto y = torch::empty_like(x);",
    "at::IntArrayRef s = x.sizes(); auto y = torch::empty(s, x.options());",
    "auto y = torch::empty_like(x, torch::dtype(torch::kHalf));",
])
def test_host_setup_helpers_are_allowed(host):
    ok, reason = run_static_checks(KERNEL.format(host=host))
    assert ok, reason


@pytest.mark.parametrize("host", [
    "auto y = torch::sigmoid(x);",
    "auto y = at::relu(x);",
    "auto y = x.sum();",
])
def test_compute_shortcuts_are_still_blocked(host):
    ok, _ = run_static_checks(KERNEL.format(host=host))
    assert not ok


def test_unclosed_fence_and_aten_native_include_sanitization():
    from engine.compiler import extract_code_block, sanitize_source, summarize_build_error

    raw = (
        "```cpp\n#include <torch/extension.h>\n#include <ATen/native/cuda/Loops.cuh>\n"
        + KERNEL.format(host="auto y = torch::empty_like(x);")
    )
    cleaned = sanitize_source(extract_code_block(raw))
    assert not cleaned.startswith("```")
    assert "ATen/native" not in cleaned
    ok, reason = run_static_checks(cleaned)
    assert ok, reason

    # Actual at::native compute shortcut is still rejected after sanitization.
    shortcut = sanitize_source(KERNEL.format(host="auto y = at::native::silu(x);"))
    assert not run_static_checks(shortcut)[0]

    # Compiler error summary skips nvcc command line echo and keeps the real error.
    log = (
        "Error building extension 'cand_abc': [1/3] /usr/bin/nvcc -DERROR_FLAG -c cuda.cu\n"
        "/tmp/x/cuda.cu(42): error: identifier \"foo\" is undefined\n"
    )
    summary = summarize_build_error(log)
    assert 'identifier "foo" is undefined' in summary
    assert "/usr/bin/nvcc" not in summary
