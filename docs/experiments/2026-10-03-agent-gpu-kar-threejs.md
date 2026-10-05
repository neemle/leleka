# Three.js agent task with GPU KAR PLE, 2026-10-03

## Workload

The same coding task as the earlier [native versus CPU KAR agent run](2026-10-03-agent-ab-threejs.md) was sent through `codex-qwen` to each available profile. The prompt SHA-256 was
`e10a433962e47b191b8269348cf26f9756d070ca800f2fe77213aa13f78023b1`.
Each agent worked alone in a separate empty directory, built a single-file
Three.js/WebGL tic-tac-toe game, verified it, and advanced one new task in the
dedicated LeaseVibe test project. The operator did not change any agent's
files or guide its MCP calls. Runs were sequential on the same RTX 5090
(driver 595.91.07, CUDA 13.2); one 256K slot, INT8 K+V, 32K resident KV cells,
and MTP depth 4. All normal expert weights stayed in the native IQ3_S pack.
The KAR arms replaced only the PLE table; GPU KAR used a 64 MiB compressed
GPU row cache. The private archive was never published.

The three runs below use the current launcher and fresh engine starts.
Native engine SHA-256 was
`0f62ffb4dd30561bd4e56cd5e4da412a09f56b7ef6a19f5e23d0cea7e4381b1f`;
CPU KAR engine SHA-256 was
`099c32ce2195385b0367755c25f8e9a9cdf56282980208c6c4879712bbe0e5bc`;
GPU KAR engine SHA-256 was
`f5a2dfb49a7a1c35a6549f41901dabf5505b98c6a5a9b4801ea3d2c70729f0e5`.

## Completed agent results

"Iterations" below means completed model requests. Tool calls count completed
shell and MCP calls. The decode rate is total engine-generated tokens divided
by total engine-reported decode time across completed requests. CLI token
counts include the agent's full conversation accounting. One task per profile
is an end-to-end observation, not a paired inference benchmark.

| Profile | Requests | Tool calls | CLI input tokens | Cached input tokens | CLI output tokens | Weighted decode tok/s | Full task time | Independent browser checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native, fresh repeat | 49 | 59 | 3,380,308 | 3,325,362 | 49,854 | 115.7 | 634.27 s | 6/6 |
| CPU KAR PLE, fresh repeat | 70 | 70 | 5,498,472 | 5,440,802 | 64,006 | 150.3 | 707.59 s | 6/6 |
| GPU KAR PLE, fresh | 68 | 73 | 4,955,852 | 4,908,060 | 69,101 | 150.1 | 712.29 s | 6/6 |

The independent browser check loaded each game without page errors, found a
visible WebGL canvas, played a row win with real clicks, verified that moves
stop after a win, restarted the board, and played a draw. It did not score
visual polish, accessibility, or broad model quality. Agent-authored test
suites differed and their assertion counts are not comparable.

The fresh native agent finished 78.02 s sooner than GPU KAR and 73.32 s sooner
than CPU KAR, while generating 19,247 and 14,152 fewer output tokens,
respectively. Its weighted decode throughput was lower. The two KAR arms
finished within 4.70 s of each other and had essentially the same weighted
decode rate, despite following different agent paths. All three fresh runs
had heavy prefix reuse: 98.4% of CLI input tokens cached for native, 99.0%
for CPU KAR, and 99.0% for GPU KAR. The older native/CPU KAR runs had much
lower cache reuse, so their wall times cannot isolate the GPU row decoder's
effect. A separate fixed-prompt serving comparison found no established GPU
KAR speedup.

All outputs are different games and different agent trajectories. These
observations show task completion and quantify cost; they do not establish a
GPU KAR throughput gain or broad quality preservation. GPU KAR's higher
generation rate than native in this sample did not compensate for the extra
agent work in full task time. GPU and CPU KAR were nearly equal. There is no
accepted end-to-end performance improvement for the PLE-only GPU cache.

The private output files and logs remain outside Git at
`/Users/para/.cache/strata-next/agent-ab-threejs-20261003/`. The GPU game's
SHA-256 is
`6704a931d08e05377f7d0f3479078dbba338636f29152c9b681c9163681085a0`;
the native repeat's is
`ba4c30e32352cab5e0971d1e7d3c82357010a2b3237beb1df2b440b08d4e159b`;
the CPU KAR repeat's is
`682137c96cf99fa06aec1789e098662a60060a9e3d49f8845ef86097b4da737d`.

## Unavailable profiles

The current server has one FIFO inference sequence. `conversation-cache-slots`
parks state between requests; it does not run two simultaneous 256K agents.
The QSA attention path still stores and reads K and V. The custom offline
V→K regression had 0.3023 relative L2 attention-output error on a limited
held-out proxy. It did not implement the cited Keyless Attention method.
No physical without-key serving profile or model-level quality gate exists.
V-only has no agent result; its speed and quality effect are unmeasured.
The later two-process 2×256K agent experiment is recorded separately in
[the dual-worker report](2026-10-03-dual-256-agent.md); it does not implement
two slots within one engine.
