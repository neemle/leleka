# Long-prompt PLE serving control, 2026-10-03

## Setup

An opt-in Linux CUDA engine compared three PLE sources on the same RTX 5090:
native IQ4_NL from the original GGUF, level-2 KAR decoded on CPU, and a
64 MiB compressed KAR row cache decoded on GPU. All other weights used the
same IQ3_S native pack. The host ran NVIDIA driver 595.91.07, CUDA 13.2.86,
and a 600 W reported GPU power limit. The engine binary SHA-256 was
`de121803e66479e64f7976c12540b2d2bc2e31faf78ea3069b1f88f2197575e9`.
Source shard and KAR archive identities are in the
[CPU KAR comparison](2026-10-03-kar-ple-ab.md). The private archive remained
on NTFS; this run checked KAR payload CRCs during startup and did not repeat
a full remote SHA-256 pass.

The prompt came from public fixture `cold-alpha` in
`benchmarks/fixtures/chat/cold-prefill-v1.json`. It contains a valid audit
code amid decoys and filler, with a required exact final answer. The Rust
tokenizer and a Qwen user/assistant frame produced 79,255 token IDs;
formatted prompt SHA-256 was
`bf5b5803d6b325b31ce640f1b94dd1ceb0bd34c77a697ac34b0b2a2b04165bca`.
Each arm used one 256K slot, INT8 K+V cache with 32,768 resident cells,
MTP depth 4, 11,763 actual expert slots, static expert residency, normal
end-of-turn stopping, and at most 128 output tokens. The native `--serve`
protocol had prompt and conversation reuse disabled. One warmup and two
measured requests ran per arm, in native, CPU KAR, GPU KAR order. Startup
and 55 GB archive verification were excluded from request rates. Raw token
IDs and private engine logs stayed outside Git and were removed after quality
inspection.

## First measured result

| PLE source | Median prefill tok/s | Median decode tok/s | Generated tokens | Output-ID hash stable |
| --- | ---: | ---: | ---: | --- |
| Native GGUF | 6,235.5 | 143.4 | 94 | Yes |
| CPU KAR level 2 | 6,223.7 | 148.9 | 100 | Yes |
| GPU KAR level 2 cache | 6,263.6 | 150.1 | 100 | Yes |

The two GPU outputs were token-exact against the two CPU KAR outputs, but
both KAR arms differed from native at the token level. Decode rates across
native and KAR are therefore **not paired on the same generated sequence**.
GPU-versus-CPU KAR rates differed by less than 1% on this prompt; two repeats
and fixed arm order cannot establish a throughput improvement. Native and GPU
prefill medians differ by about +0.45% in favor of GPU, below a credible
improvement claim with this sample. Decode rates across native and KAR also
have different generated sequences and cannot be treated as matched work.

The GPU cache reported 3,803,080 hits and 1,112 misses across warmup and
measured requests, a 99.97% hit rate. This repeated-filler prompt has very
high row reuse. The candidate uploaded 55,600 compressed row bytes and
15,279,040 H2D argument bytes in all. These are requested API payload bytes,
not measured PCIe transactions. A highly repetitive prompt may conceal the
cache-miss cost of a varied agent workload.

## Quality check

A separate private run captured token IDs for one measured native request and
one measured GPU KAR request after one warmup each. The output hashes were
stable against the first run: native
`4b7bbab11e1ab5b17d5d4af9fba622805418f9fa0bd0c9882d272559c2708af3`
(94 tokens), GPU KAR
`6ad5326860d9111a3b5c3572445870a61d75e2c2fc28be6fb2f24c0b71b0a293`
(100 tokens). Rust detokenization showed different reasoning trajectories,
but **both final answers were exactly `amber-731`**, satisfying the fixture's
required text. This one task passes for both arms. It is not a perplexity,
tool-call, agent-workflow, or broad long-context quality gate. The current
test runtime remains unchanged.

## Opt-in agent harness profile

The private `codex-qwen-ctl` model list now includes
`strata-next-kar-ple-gpu`, labeled experimental. Its tracked remote controller
source is `scripts/strata-agent-profile.py`; it selects the level-2 archive,
64 MiB compressed GPU PLE cache, and the unchanged INT8 K+V 1×256K profile.
The launcher entry on the laptop is outside this repository. The durable
Linux engine build SHA-256 is
`f5a2dfb49a7a1c35a6549f41901dabf5505b98c6a5a9b4801ea3d2c70729f0e5`.
The separate server on port 18081 reached readiness, reported context
262,144, and returned HTTP 200, `finish_reason=stop`, content `OK` for a
short Chat Completions smoke. It was then stopped and its temporary logs
removed; the normal Strata endpoint on port 8080 was not changed. No agent
task has yet been run through this GPU profile. The V-only KV profile is not
listed because it has no physical runtime or passing quality gate.
