# Two agent requests at once: an iGPU worker and an NPU worker in one pool (STRA-220, experimental)

The control plane can supervise several workers behind its one request channel (`engine.extra_workers`,
`control-plane/src/pool.rs`, contract in `docs/api-contract.md`). With `leleka-igpu-worker` and `leleka-npu-worker` in a
pool, two agent requests run at the same time, one prefilling on the integrated GPU and one on the NPU (both decode on
the CPU). The dispatcher sends a request to an idle worker whose last prompt shares the longest prefix with it, so each
conversation keeps finding its cached prefix in the same worker.

```json
{ "engine": {
    "executable": "target/release/leleka-igpu-worker.exe",
    "args": ["--model", "<gpt-oss-20b-MXFP4.gguf>", "--ctx", "16384", "--threads", "7"],
    "gptoss_gguf": "<gpt-oss-20b-MXFP4.gguf>",
    "extra_workers": [
      { "executable": "target/release/leleka-npu-worker.exe",
        "args": ["--model", "<gpt-oss-20b-MXFP4.gguf>", "--ctx", "16384", "--threads", "7",
                 "--openvino-root", "<openvino_toolkit_windows_*>"] } ] } }
```

The two workers map the same model file (the pages are shared) and each holds its own KV cache (about 0.8 GB at 16k
context), so memory use rises by one cache, the NPU service and the GPU scratch.

## Paired A/B: two concurrent agent episodes (2026-10-16)

`benchmarks/tools/Compare-ConcurrentEpisodes.ps1`, raw lines in `benchmarks/results/concurrent-episodes-pool-ab-2026-10-16.jsonl`.
Two different scripted episodes (four turns each; turn k carries k tool outputs of about 1,500 tokens of pseudo-source,
so about 2,060 new tokens per turn and 32 output tokens) are sent at the same time; each turn waits for the previous
one of its episode. Core Ultra 7 265U, gpt-oss-20b-MXFP4 (SHA-256 65d06d31...cde53ab), base commit 3ebcb3f plus the
pool, otherwise idle machine, power and clocks not controlled. Single worker: 10 CPU threads; pool: 7 each. One
untimed warm-up request per worker. Time until both episodes are done, three alternating pairs per comparison:

| arms | pair 1 | pair 2 | pair 3 | speed-up (mean) |
| --- | --- | --- | --- | --- |
| one iGPU worker, both episodes at once | 691.7 s | 712.8 s | 686.0 s | |
| iGPU + NPU pool, both at once | 253.8 s | 306.4 s | 271.2 s | 2.73, 2.33, 2.53 (2.53x) |
| one iGPU worker, the episodes one after the other | 325.2 s | 317.2 s | 341.7 s | |
| iGPU + NPU pool, both at once | 292.0 s | 302.5 s | 299.2 s | 1.11, 1.05, 1.14 (1.10x) |

What the two comparisons separate:

* Most of the 2.5x is the second cache. A single worker serving two interleaved conversations keeps only the last
  request's prefix, so every turn recomputed its whole context (116 tokens cached of 2,191-8,425); in the pool each
  turn reused its conversation's previous prompt (2,191-6,379 tokens cached).
* The second device itself adds about 1.1x: against the best schedule one worker can have (the two episodes in
  sequence, full prefix reuse), the pool finished both 5-14% sooner.
* Each turn is slower in the pool (38-93 s against 31-53 s for the same turns on the single worker in sequence),
  because the two devices, the two CPU decoders and the NPU path's CPU work share the memory channel and the 15 W
  budget. The pool trades per-request latency for total throughput.

Limits: scripted episodes rather than an agent trace, three pairs per comparison, uncontrolled power state; the answers
were not compared between arms (the decoders are the same; the NPU path's numerics are the experimental ones of
`docs/npu-service.md`). A single worker that kept several conversations' caches would get most of the 2.5x without a
second device; that is not built.
