"""Measure resident FP16 operations on one T4. Requires the CUDA build of PyTorch."""

from __future__ import annotations

import json
import platform
import statistics
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Rows use one card, irrespective of the number attached to the host. Only the first
# four rows calibrate the machine. Keep the rest independent of those estimates.
READOUT = "t4-fp16.json"
SEED = 20261227
RUNS = 9
WARMUP = 8
# label, operation, shape, operations per timed interval
# For GEMM use [M, K, N]. For dense non-causal attention use [heads, queries, keys, dim].
CASES = (
    ("read", "sum", [16777216], 24),
    ("decode", "mm", [256, 8192, 2048], 24),
    ("prefill", "mm", [1024, 8192, 2048], 12),
    ("attention", "sdpa", [16, 512, 512, 64], 16),
    ("test_read", "sum", [33554432], 12),
    ("test_gemv", "mm", [1, 8192, 2048], 48),
    ("test_batch16", "mm", [16, 8192, 2048], 32),
    ("test_batch64", "mm", [64, 8192, 2048], 32),
    ("test_prompt", "mm", [512, 2048, 8192], 16),
    ("test_ffn", "mm", [768, 3072, 1024], 24),
    ("test_short_attention", "sdpa", [16, 128, 128, 64], 48),
    ("test_long_attention", "sdpa", [16, 1024, 1024, 64], 12),
    ("test_cached_attention", "sdpa", [16, 1, 2048, 128], 48),
)


def driver() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"],
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def operation(torch: Any, kind: str, shape: list[int]) -> Callable[[], Any]:
    def tensor(*dims: int) -> Any:
        return torch.randn(*dims, dtype=torch.float16, device="cuda:0")

    if kind == "sum":
        data = torch.randn(shape[0], dtype=torch.float32, device="cuda:0")
        return lambda: torch.sum(data)
    if kind == "mm":
        m, k, n = shape
        a, w = tensor(m, k), tensor(n, k).t()
        return lambda: torch.mm(a, w)
    if kind != "sdpa":
        raise ValueError(kind)
    h, q, s, d = shape
    query, key, value = tensor(1, h, q, d), tensor(1, h, s, d), tensor(1, h, s, d)
    return lambda: torch.nn.functional.scaled_dot_product_attention(
        query, key, value, dropout_p=0.0, is_causal=False
    )


def sample(torch: Any, fn: Callable[[], Any], count: int) -> list[float]:
    cuda = torch.cuda
    begin, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    for _ in range(WARMUP):
        result = fn()
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Non-finite output")
    cuda.synchronize()
    ms = []
    for _ in range(RUNS):
        begin.record()
        for _ in range(count):
            fn()
        end.record()
        end.synchronize()
        ms.append(round(begin.elapsed_time(end), 6))
    return ms


def capture() -> dict[str, Any]:
    import torch

    started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA T4 is required")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    if "T4" not in props.name.split() or (props.major, props.minor) != (7, 5):
        raise RuntimeError("Expected an NVIDIA T4 with compute capability 7.5")
    torch.cuda.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    raw: dict[str, Any] = {
        "gpu": props.name,
        "compute_capability": [props.major, props.minor],
        "device_index": 0,
        "total_memory_bytes": props.total_memory,
        "driver": driver(),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "seed": SEED,
        "intervals": RUNS,
        "warmup": WARMUP,
        "fp16_reduced_precision_reduction": False,
        "measurements": {},
    }
    with torch.inference_mode():
        # Initialise cuBLAS and let the device leave the idle power state.
        warm = operation(torch, "mm", [1024, 4096, 4096])
        for _ in range(256):
            warm()
        torch.cuda.synchronize()
        del warm
        for label, kind, shape, count in CASES:
            if time.monotonic() - started > 120:
                raise TimeoutError("Aborted at the local two-minute compute budget")
            times = sample(torch, operation(torch, kind, shape), count)
            if min(times) <= 0:
                raise ValueError("Non-positive CUDA event duration")
            raw["measurements"][label] = {
                "kind": kind,
                "shape": shape,
                "repeats": count,
                "interval_ms": times,
            }
            print(label, "median us", round(1000 * statistics.median(times) / count, 3))
    raw["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
    raw["elapsed_s"] = round(time.monotonic() - started, 3)
    return raw


def main() -> None:
    raw = capture()
    text = json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False)
    Path(READOUT).write_text(text + "\n", encoding="utf-8")
    print("T4_RAW_BEGIN", text, "T4_RAW_END", sep="\n")


if __name__ == "__main__":
    main()
