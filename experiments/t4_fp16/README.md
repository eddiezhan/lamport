# Resident FP16 inference on one NVIDIA T4

This profile is for a single T4 with weights and KV in device memory. It gives
a useful first estimate for streaming a large projection. It is optimistic for
small attention calls. For example, the held-out 128-query attention call took
21.77 μs, about 3.8 times the estimate.

## Reproduce the check without a GPU

From the repository root, with Lamport built and the development environment active, run

```sh
lamport check machines/t4-fp16-1.yaml
python experiments/t4_fp16/replay.py
python experiments/hackathon/score.py machine machines/t4-fp16-1.yaml
python -m pytest -q tests/python/test_t4_fp16.py
```

The replay reads [raw.json](raw.json), verifies the operation shapes and all 117
CUDA event intervals, then checks the derived values against the YAML. The
capacity test asks Lamport whether a one-card FP16 plan with a 2,048-token
context fits. Llama 3.2 1B fits. Qwen3 30B A3B exceeds the available memory
because its inactive experts also need storage.

## Device and timing

On 27 December 2026, I ran [capture.py](capture.py) once on Kaggle with internet
access disabled. Kaggle offered two T4s. All computations and timing events
used device 0. The zero link speed and hop time in the one-device topology
mean that this profile has no inter-device traffic. They say nothing about
the host's physical links.

- Tesla T4, compute capability 7.5, driver 580.178.04, CUDA runtime 13.0
- Python 3.13.16, PyTorch 2.11.0+cu130, inference mode, seed 20261227
- PyTorch reported 15,636,037,632 bytes of device memory, before runtime and
  application buffers. [NVIDIA's T4 datasheet, page 1](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf)
  lists 16 GB GDDR6, 300 GB/s and 65 TFLOP/s mixed FP16/FP32.

To take a separate measurement, run `python experiments/t4_fp16/capture.py`
on a T4 with CUDA-enabled PyTorch. It writes `t4-fp16.json` in the working
directory, leaving the committed measurements intact. No model weights or
network calls are needed.

The script warms up cuBLAS, then each shape. It records nine intervals per
shape, each spanning the number of operations in `repeats`. Each reported time
is the median interval divided by that count. The measurements include gaps
on the device timeline between enqueued operations. No intervals were removed.
Inputs are generated before timing. The matrices use FP16 inputs with
reduced-precision reduction disabled. The attention inputs use full, unmasked
attention, no dropout and the backend selected by PyTorch.

## Four calibration shapes

The read test sums 16,777,216 FP32 values. Dividing the 64 MiB input by
250.54 μs gives **267.9 GB/s**, 89.3% of NVIDIA's published bandwidth. The
held-out 128 MiB reduction gives 272.1 GB/s. The profile uses the first
measurement only. The capacity is copied directly from the device properties.

Each GEMM uses a contiguous M × K activation and a transposed N × K weight.
Its operation count is 2MKN. In attention, QKᵀ and PV account for 4HQSD
operations for H heads, Q queries, S keys and width D. This counts the two
matrix products and leaves the softmax cost in the measured duration.
The YAML efficiencies are the measured rates divided by 65 TFLOP/s.

| Operation | Shape | Median μs | TFLOP/s | Efficiency | Relative MAD |
|---|---|---:|---:|---:|---:|
| Decode projection | 256 × 8192 × 2048 | 558.34 | 15.385 | 0.236690 | 35.4% |
| Prefill projection | 1024 × 8192 × 2048 | 1508.75 | 22.774 | 0.350363 | 1.4% |
| Attention | 16 × 512 × 512 × 64 | 91.57 | 11.725 | 0.180391 | 0.2% |

The decode projection varied from 359 to 833 μs per operation. The median
absolute deviation divided by the median was 35.4%. The run did not capture
clock frequencies or other tenants' activity, so it cannot identify the cause.
This is the least stable of the three compute inputs.

## Nine held-out shapes

For an isolated kernel, the replay takes the maximum of the estimated read
time and compute time. The read term covers the FP32 reduction input, the
FP16 weight matrix (2KN bytes), or K and V (4HSD bytes). The compute term
uses the measured efficiency of the corresponding operation above. Input
activation reads, writes, launch costs and intermediate buffers are omitted.
This check evaluates the device profile at kernel scale. It does not measure
a serving stack or predict end-to-end request latency.

| Kernel | Shape | Measured μs | Predicted μs | Signed error |
|---|---|---:|---:|---:|
| FP32 read | 128 MiB | 493.26 | 501.00 | +1.6% |
| Decode | 1 × 8192 × 2048 | 133.20 | 125.25 | −6.0% |
| Decode | 16 × 8192 × 2048 | 165.57 | 125.25 | −24.4% |
| Decode | 64 × 8192 × 2048 | 176.50 | 139.58 | −20.9% |
| Prefill | 512 × 2048 × 8192 | 977.81 | 754.38 | −22.9% |
| Prefill | 768 × 3072 × 1024 | 303.91 | 212.17 | −30.2% |
| Attention | 16 × 128 × 128 × 64 | 21.77 | 5.72 | −73.7% |
| Attention | 16 × 1024 × 1024 × 64 | 423.25 | 366.30 | −13.5% |
| Attention | 16 × 1 × 2048 × 128 | 143.68 | 62.62 | −56.4% |

The median absolute percentage error is **22.9%** across the nine shapes.
All eight held-out compute estimates are low. A single efficiency from a
512-query attention call transfers poorly to a one-token query. In particular,
the 62.62 μs read estimate for cached attention leaves 81.06 μs unexplained.
Treat the profile as an optimistic bound in that regime. No held-out result
contributes to a machine field.
