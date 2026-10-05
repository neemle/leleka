# Ordinary Strata: stability and speed check

The separately installed ordinary Strata server was tested before and after
client-disconnect and engine-restart fixes. The established native agent
baseline is in the [Three.js agent report](2026-10-03-agent-gpu-kar-threejs.md):
49 model requests, 59 tool calls, 49,854 output tokens, 115.7 weighted decode
tok/s, 634.27 s wall, and 6/6 independent browser checks. The HTTP check
below isolates serving behaviour; it is not a new end-to-end agent result
or a KAR comparison.

## Setup

- Linux RTX 5090, driver 595.91.07, CUDA 13.2.2, 600 W power limit.
- Qwen3.8-Flash-Next IQ3_S, two source GGUF shard SHA-256 digests:
  `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3`,
  `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`.
- Same engine binary for both arms, SHA-256
  `f631b32495440f1dde716734559e757b76f5436c34ca49164cb97bd80b4b18e7`,
  build manifest version 0.1.30, source ID `5117b3ee3a6ffbaf`.
- Ordinary Strata HTTP server source: baseline `30ec18e`; patched branch
  `stability-client-disconnect-20261003`, commits `ee8c926`, `5361247`,
  `9ed8d4d`, `df83985`.
- One 256K slot, INT8 K+V cache, 32K resident KV, MTP `--spec 4`,
  `--spec-min-p 0.5`, automatic expert cache, same engine arguments and
  model for both arms.
- Identical 124,984-token prompt, `temperature=0`, `max_tokens=512`,
  non-streaming Chat Completions. Prompt SHA-256:
  `d2edd95ece7ed1530373dbc833efb7ebb553becef2bcde641a132c86b1ee9ce0`.
  Each arm starts a fresh server, makes one cold request, then repeats the
  request with a warm prefix cache. Arms run sequentially without GPU
  contention. Raw, private result files and the benchmark script are under
  `/home/para/.cache/strata-next/ordinary-ab/` on the GPU host. The result
  JSON contains a prompt digest rather than the prompt body and excludes
  credentials. Server logs remain private on that host.

## Initial five-request A/B

| Arm | Cold wall | Cold prefill | Warm cache | Warm wall median (p10–p90) | Warm weighted decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 39.538 s | 124,984 tokens / 22.856 s | 124,979 / 124,984 tokens | 6.938 s (4.807–13.096) | 62.9 tok/s |
| Patched through `5361247` | 31.367 s | 124,984 tokens / 22.840 s | 124,979 / 124,984 tokens | 5.617 s (4.984–6.133) | 95.8 tok/s |

All requests returned exactly 512 output tokens and `finish_reason=length`.
The two cold-prefill rates were 5,468 and 5,472 tokens/s, respectively.
The four warm requests per arm had substantial decode variation, including
within the original arm. Exact greedy output hashes differed even among
repeats within the same arm, so this run does **not** pass an exact-output
quality gate and does not establish a speed improvement. TTFT was not
captured separately. The initial result is a useful smoke test but too
small for a performance claim.

## Stability checks

The patched Python HTTP server cancels buffered and streamed requests when
the client disconnects. If an abandoned engine run does not acknowledge STOP,
cleanup times out and kills the engine instead of holding the single FIFO
indefinitely. An old stdout pump is tied to its own process and queue; a
restart resets the new engine's ended state after process creation so the
old pump cannot revoke it during startup. A 60-second socket-write timeout
also bounds an SSE client that remains connected but stops reading. This
timeout is a mitigation for a plausible delivery stall, not proof of the
exact cause of the earlier incident.

The ordinary server's `serve.test_disconnect` and `serve.test_server` suite
passed 59 tests. The added tests cover all four OpenAI/Anthropic ×
buffered/streaming disconnect cases, STOP timeout, both stdout-pump
restart races, and a client that stops reading SSE while the model is
producing a large response. On the real IQ3_S model, closing a long request while the
slot was processing released the slot in **4.817 s**; a following request
completed with `finish_reason=stop` and 27 output tokens. The temporary
server was unloaded and stopped after the check.

These fixes bound abandoned-work cleanup and recoverability. They do not
identify the root cause of the earlier 968-second dual-worker stall, which
occurred before client timeout and may involve response parsing or delivery.
The ordinary Python server remains distinct from the Strata Next Rust
control plane.

An attempted full agent run on the patched ordinary server was interrupted
before completion. It has no comparable task time, token total, or quality
score and is excluded from the table. The isolated server was stopped, GPU
memory returned to 34 MiB, and its temporary credential config was removed.
