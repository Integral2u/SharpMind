# GPU inference accuracy run - Vultr A16 - 2026-12-10

Instance: `155.138.218.227`, Vultr A16 16 GB, Ubuntu 24.04.5, 6 vCPU, 58 GB RAM.
Driver: 580.178.04. CUDA: 13.0. cuBLAS: 13.10. .NET: 10.0.405.
Target model: `Qwen2.5-0.5B-Instruct` Q8_0 (151942 vocab), plus F16 and a mixed
Q4_K_M as controls.

Artifacts: `/root/results` on the instance and a local copy at
`C:\Users\tarra\AppData\Local\Temp\gpu-accuracy-2026-12-10`.

---

## Result summary

| Case | Result |
|---|---|
| GPU test subset (inference, quant, GEMM, attention, norm, rope, elementwise, gate, linear, profiler) | **796 passed, 0 failed** in 16 s |
| Q8_0 full model vs exact CPU, 32 greedy steps, cuBLAS | **pass**: top1 32/32, maxAbs `7.9e-5`, cosine `1.0` |
| Q8_0 same, tiled GEMM (cuBLAS forced off) | **pass**: identical metrics |
| Q8_0 model-scale kernel vs scalar (K=896, N=4864/151936, M=1/2) | **pass** |
| Q5_0 model-scale kernel vs scalar (K=896, N=4864/151936) | **pass** |
| Q8_0 501-token prefill + 8 decode steps | **pass**: top1 8/8, maxAbs `6.6e-5`, cosine `1.0` |
| Qwen2.5 Q6_K full model, 8 steps | **pass**: top1 8/8, maxAbs `4.2e-5`, cosine `1.0` |
| Qwen2.5 Q5_0 full model, 8 steps | **pass**: top1 8/8, maxAbs `6.4e-5`, cosine `1.0` |
| Llama-3.2-1B Q8_0, 128k vocab, 8 steps | **pass**: top1 8/8, maxAbs `2.9e-5`, cosine `1.0` |
| Qwen2.5 F16 full model vs CPU, 4 steps | **pass**: maxAbs `1.7e-4`, cosine `1.0` |
| Q4_K_M (mixed Q5_0/Q8_0/Q4_K/Q6_K) vs exact CPU, 8 steps | top1 8/8 but maxAbs `0.48` - follow-up |
| Q5_0 gather/matmul at model scale | **pass** vs scalar |
| OpenCL path on this NVIDIA host | not testable: ILGPU selected the CPU fallback |

The large-vocabulary zero-logit failure seen on the AMD OpenCL laptop did **not**
reproduce on CUDA. Q8 logits are finite, non-zero and match the exact CPU Q8
kernel.

---

## Main finding: the CPU wide repack is the approximate path

The production CPU Q8_0 path uses `Q8_0WideWeights`, which quantizes activations
to int8 and dots them against int8 weights. On the 32-step Qwen2.5 Q8 run:

| Comparison | top1 | first divergence | maxAbs |
|---|---|---|---|
| GPU vs exact-CPU Q8 | 32/32 | - | `7.9e-5` |
| GPU vs production-wide CPU Q8 | 21/32 | step 17 | `21.6` (later steps) |
| exact-CPU Q8 vs production-wide CPU Q8 | 21/32 | step 17 | `0.62` (step 0) |

So the GPU dequant kernels are accurate; the CPU fast path deliberately trades
accuracy for speed. F16 does not use the wide repack and matches at `1.7e-4`.

This is user-visible: the same model can produce a different continuation on
CPU versus GPU after roughly 17 tokens on this prompt. It is not a new GPU bug,
but it means "GPU matches CPU" only holds against the exact CPU kernel unless
the wide repack is disabled.

Options:

1. Disable the wide repacks by default (exact CPU, slower; ~1.7x slower decode
   in this Q8 run).
2. Keep the CPU fast path and document that GPU is the numerically exact path.
3. Port the int8-activation approximation to the GPU if cross-backend identical
   text is a requirement.
4. Add an explicit exact/inference-accuracy mode used by tests and validation.

---

## Speed (A16, 4-core-equivalent VM)

| Case | CPU exact | GPU CUDA + cuBLAS |
|---|---:|---:|
| Qwen2.5 Q8, 8-token prompt, 32 decode | 0.43 s prefill, 2.23 s decode | 0.47 s prefill, 5.60 s decode |
| Qwen2.5 Q8, 501-token prompt, 8 decode | 2.03 s prefill, 0.53 s decode | 24.74 s prefill, 1.57 s decode |

The A16 is not a speed win for 0.5B inference; it is a correctness target. Note
that the Vultr A16 may be a fractional slice, and the 501-token prefill includes
first-use kernel setup in a fresh process.

---

## Tiled GEMM

Forcing `SHARPMIND_GPU_NO_CUBLAS=1` selected `tiled16 (forced)` and produced the
same Q8 accuracy as cuBLAS. The tiled math is therefore sound on CUDA. The AMD
OpenCL zero-logit issue is backend-specific, not a fundamental tiled-GEMM error.

OpenCL on the NVIDIA host was not usable: `clinfo` sees the NVIDIA OpenCL
platform, but ILGPU's `GetCLDevices()` returned none, so
`SHARPMIND_GPU_BACKEND=opencl` fell back to ILGPU's CPU accelerator. An AMD
OpenCL instance is still needed to reproduce the original failure.

---

## Decision: keep the CPU wide repacks

The wide repacks stay enabled by default. They are a CPU-only speed feature, and
a host normally runs either CPU or GPU, not both for the same token stream. The
GPU is the more numerically exact path; the difference only matters when
comparing the two or mixing them for one conversation.

For validation, `GpuAccuracy` disables the wide repacks in its CPU reference by
default. Set `SHARPMIND_ACC_EXACT=0` to measure the production wide path
instead. No product default changes are proposed here.

---

## Q4_K_M note

The Q4_K_M file is mixed: mostly Q5_0 block tensors, Q8_0 V projections,
Q4_K/Q6_K FFN-down tensors, F32 norms/biases. Against the exact CPU reference it
keeps the same top-1 for all 8 steps but shows a `0.48` max logit error. The
Q8_0, Q5_0, Q4_K and Q6_K model-scale kernels each match their scalar oracles,
and the pure Q5_0, Q6_K and Q8_0 checkpoints match at `6.4e-5`, `4.2e-5` and
`7.9e-5`. GPU output is also distinct from the CPU wide path (maxAbs `0.56`),
so this is a mixed-model integration question, not simply the wide repack.
Follow-up: compare per-dtype host routing for Q5_0/Q4_K/Q6_K and the
row-padded K-quant path.

---

## Repro

```bash
# CPU exact reference (wide repacks disabled by the harness)
dotnet run --project tools/GpuAccuracy -c Release -- \
  cpu <model.gguf> "What is the capital of France?" 32 ref.bin

# GPU comparison
dotnet run --project tools/GpuAccuracy -c Release -- \
  gpu <model.gguf> ref.bin report.json

# tiled GEMM
SHARPMIND_GPU_NO_CUBLAS=1 dotnet run ... gpu ...
```

The CPU reference deliberately disables `Q8_0WideWeights`, `Q4KWideWeights`,
`Q6KWideWeights` and `WideByteWeights`; set `SHARPMIND_ACC_EXACT=0` to measure the
production wide path instead.

---

## Changes worth keeping

- `tools/GpuAccuracy`: `device`, `dtypes`, `cpu`, `gpu` modes with JSON reports
  and binary logits; separate CPU/GPU processes.
- `GpuDevice` env switches: `SHARPMIND_GPU_NO_CUBLAS=1` (tiled GEMM) and
  `SHARPMIND_GPU_BACKEND=opencl` (force OpenCL).
- Model-scale Q8_0/Q5_0 kernel tests at K=896 and N up to 151936.
- This report.

---

## Cleanup

The instance is still running with a shutdown timer. Copy any remaining
artifacts first, then destroy it; a stopped Vultr instance can still accrue
charges. Current spend at the time of writing is well under the 3-hour cap.
