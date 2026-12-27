"""Rebuild the single-card T4 profile from raw CUDA events and test it on new shapes."""

from __future__ import annotations

import json
import math
import statistics as stats
from pathlib import Path
from typing import Any

import yaml
from capture import CASES, RUNS, SEED, WARMUP

HERE = Path(__file__).resolve().parent
MACHINE = HERE.parents[1] / "machines/t4-fp16-1.yaml"
# NVIDIA T4 Tensor Core GPU datasheet, page 1. Decimal GB/s and dense FP16/FP32.
PEAK = 65e12
BANDWIDTH = 300e9
CALIBRATION = ("decode", "prefill", "attention")
HELD_OUT = {
    "test_read": "read",
    "test_gemv": "decode",
    "test_batch16": "decode",
    "test_batch64": "decode",
    "test_prompt": "prefill",
    "test_ffn": "prefill",
    "test_short_attention": "attention",
    "test_long_attention": "attention",
    "test_cached_attention": "attention",
}


def validate(raw: dict[str, Any]) -> None:
    assert "T4" in raw["gpu"].split() and raw["compute_capability"] == [7, 5]
    assert raw["device_index"] == 0 and raw["total_memory_bytes"] > 0
    assert not raw["fp16_reduced_precision_reduction"]
    assert (raw["seed"], raw["intervals"], raw["warmup"]) == (SEED, RUNS, WARMUP)
    rows = raw["measurements"]
    assert set(rows) == {"read", *CALIBRATION, *HELD_OUT} == {c[0] for c in CASES}
    for key, op, dims, count in CASES:
        row = rows[key]
        assert (row["kind"], row["shape"], row["repeats"]) == (op, dims, count), key
        times = row["interval_ms"]
        assert len(times) == RUNS and all(math.isfinite(x) and x > 0 for x in times), key


def work(row: dict[str, Any]) -> tuple[int, int]:
    """FP16 matrix weights or KV reads in bytes, followed by dense FLOPs."""
    shape = row["shape"]
    if row["kind"] == "sum":
        return 4 * shape[0], 0  # FP32 input
    if row["kind"] == "mm":
        m, k, n = shape
        return 2 * k * n, 2 * m * k * n
    heads, queries, keys, width = shape
    # QK^T and PV, including every pair. No causal mask, no softmax FLOPs.
    return 4 * heads * keys * width, 4 * heads * queries * keys * width


def durations(row: dict[str, Any]) -> list[float]:
    return [ms / (1000 * row["repeats"]) for ms in row["interval_ms"]]


def derive(rows: dict[str, Any]) -> tuple[float, dict[str, float]]:
    bw = work(rows["read"])[0] / stats.median(durations(rows["read"]))
    eff = {}
    for label in CALIBRATION:
        row = rows[label]
        eff[label] = round(work(row)[1] / stats.median(durations(row)) / PEAK, 6)
    return round(bw / 1e8) * 100_000_000, eff


def main() -> None:
    raw = json.loads((HERE / "raw.json").read_text(encoding="utf-8"))
    validate(raw)
    rows = raw["measurements"]
    bw, eff = derive(rows)
    spec = yaml.safe_load(MACHINE.read_text(encoding="utf-8"))
    dev = spec["device"]
    assert spec["device_count"] == spec["topology"][0]["devices"] == 1
    assert dev["tiers"][0]["capacity_bytes"] == raw["total_memory_bytes"]
    assert dev["tiers"][0]["kv_formats"] == ["fp16"]
    assert dev["paths"][0]["read_bytes_per_s"] == f"{bw / 1e9:.1f}GB/s"
    assert dev["compute"]["peak_flops_per_s"] == {"fp16": PEAK}
    assert dev["compute"]["efficiency"] == eff
    print(f"Read {bw / 1e9:.1f} GB/s, {bw / BANDWIDTH:.1%} of the published bandwidth")
    print(f"Device memory {raw['total_memory_bytes']:,} B")
    for label in CALIBRATION:
        seconds = durations(rows[label])
        midpoint = stats.median(seconds)
        mad = stats.median(abs(s - midpoint) for s in seconds)
        print(f"{label}: {eff[label] * PEAK / 1e12:.3f} TFLOP/s, relative MAD {mad / midpoint:.1%}")
    print("Held-out kernel        measured_us  roofline_us    error")
    errors = []
    for label, path in HELD_OUT.items():
        held = rows[label]
        assert held["shape"] != rows[path]["shape"]
        data, flops = work(held)
        estimate = max(data / bw, flops / (PEAK * eff.get(path, 1.0)))
        elapsed = stats.median(durations(held))
        error = estimate / elapsed - 1
        errors.append(abs(error))
        print(f"{label:22} {elapsed * 1e6:11.2f} {estimate * 1e6:12.2f} {error:+8.1%}")
    print(
        f"Median absolute percentage error across {len(errors)} shapes: {stats.median(errors):.1%}"
    )


if __name__ == "__main__":
    main()
