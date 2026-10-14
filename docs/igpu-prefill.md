# Integrated-GPU prefill (STRA-219) — experimental

Status: **experimental, off by default, not wired into the worker yet.** Crates: `leleka-igpu` (WGSL kernels on
`wgpu`, Vulkan or DX12), `leleka-gptoss-igpu` (the layer driver, implements `leleka_gptoss::PrefillAccelerator`).
Production serving stays Python-free and works without a GPU; the GPU path is an optional accelerator for the
prompt-processing phase only.

## What runs where

* Prefill of a long prompt: all layers on the GPU, layer after layer. One layer's weights are repacked
  (threaded) and uploaded, every batch of up to 512 tokens runs through it, and the layer's keys and values are
  read back as half-precision rows into the CPU decoder's cache (`State::store_kv`). Only one layer of weights is
  on the GPU at a time; the hidden states of the prompt stay there between layers.
* The output projection of the last token and all decoding stay on the CPU (decode is memory-bandwidth bound and
  the iGPU shares that bandwidth: ~40 GB/s measured on both sides, see `experiments/igpu-spike`).
* Prompts shorter than the threshold passed to `Model::prefill_reuse_accelerated` and prefix-cache hits take the
  CPU path (the cached prefix is uploaded to the GPU per layer when the GPU continues a prompt).

## Kernels (all tested against the CPU decoder's own functions, `crates/igpu/tests`)

int8 `dot4I8Packed` GEMM over Q8_0 and MXFP4 weights with bias and residual-accumulate epilogues, grouped MoE
GEMM with a tile table and row gather, RMSNorm+Q8_0 quantize, Q8_0 quantize, SwiGLU-OAI+quantize, RoPE (the
decoder's own rotation table), half-precision KV store, grouped-query attention with sinks (full and sliding),
router logits + top-4 + softmax, slot-ordered expert combine.

Two findings worth keeping: the compiler folds `unpack2x16float(pack2x16float(x))` to `x`, so Q8_0 block scales
are rounded to half with an explicit bit-level round-to-nearest-even (`f16_round`); and dynamically indexed
private arrays spill, so the generated GEMM code uses named scalars.

## Numerics and quality gate

Not bit-identical to the CPU path: activations are quantized to int8 with the same rule (scales rounded to half
exactly like ggml), but the GPU sums in other orders and its division/inverse square root are not exactly
rounded, so about 0.04% of quantized values land one step away. Teacher-forced comparison on the 383-token gate
text (`benchmarks/quality/gpt-oss-20b-teacher-forced`, 2026-10-15, Core Ultra 7 265U, Intel iGPU via Vulkan,
batch 512):

| Pair | best token agrees | mean KL (shared top-20) | NLL (ours vs reference) |
| --- | --- | --- | --- |
| GPU prefill vs llama.cpp | 97.1% (372/383) | 0.0100 | 1.2976 vs 1.2828 (+0.0148) |
| GPU prefill vs Leleka CPU (AVX-VNNI) | 97.4% (373/383) | 0.0067 | 1.2976 vs 1.2979 |
| CPU (AVX-VNNI) vs llama.cpp (from the gate README) | 97.1% | 0.0080 | +0.0061 |

The GPU path meets the gate's pass criteria (≥95% agreement, KL ≤ 0.012, NLL within 0.02) and differs from the
CPU path by about the CPU's own scalar-vs-SIMD noise floor (0.0048). One text, one machine: a gate, not a proof.
Greedy continuations of a 128-token synthetic prompt were identical from both caches (8 tokens).

## Speed (first measurements, no claim yet)

Not a performance result: no paired A/B at the workloads in the charter, single runs, uncontrolled machine.
128-token synthetic prompt: CPU 7.0 s (18 tok/s), GPU 11.3 s (6.2 s of it repacking and uploading weights). 383-token gate
text on the GPU: 17.0 s (upload 4.7, attention half 2.9, experts 8.7; the CPU was not timed on it). So at short prompts the
GPU path is not faster; the upload per prefill, the partially filled expert tiles and per-batch synchronization
are the visible costs, and attention over long contexts needs the scoring loop optimized (one full layer over a
512-token batch ending at position 4096 takes about 0.52 s). Measured TOPS of the GEMM alone is in
`crates/igpu/examples/gemm_bench.rs`.

## Next

Long-prompt A/B (2k-8k tokens) against the CPU path with token counts and distributions as the charter requires;
overlap weight upload with GPU work; optional resident weights when free RAM allows; attention scoring
optimization; the worker-side switch with free-RAM admission (Phase D).

## The worker (`leleka-igpu-worker`)

`cargo build --release -p leleka-igpu-worker` makes a worker with the CPU worker's protocol and decoder plus the
GPU prefill: `leleka-igpu-worker --serve --model <gpt-oss.gguf> [--gpu-min-tokens 256] [--gpu-batch 512]` (other
arguments as for `leleka-cpu-worker`). It is a separate executable so that the CPU worker keeps no GPU dependency.
Prompts with at least `--gpu-min-tokens` tokens to compute (after prefix reuse) are prefilled on the GPU; shorter
ones and all decoding run on the CPU. With no usable GPU it says so on standard error and serves from the CPU; if
a GPU prefill fails the request is redone on the CPU and the GPU is not used again in that session. The control
plane starts it like any worker (set the worker executable to this binary).

Not done yet: admission by free RAM (the GPU path needs about 2 GB of device memory beside the model mapping at
batch 512, and the repacking thread competes with the GPU for memory bandwidth), and an A/B run of a full agent
workload through the control plane.
