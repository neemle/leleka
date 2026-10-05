# PLE compressed-row cache locality screen, 2026-10-03

## Question and scope

The [row-major packet probe](2026-10-03-row-major-ple-probe.md) made small
compressed-row gathers cheaper in warm host RAM. This offline screen asks how
often a bounded GPU cache *might* reuse those rows, and whether admitting
whole 16- or 64-row blocks would waste capacity and transfers. It does not
run inference or measure GPU cache performance.

Repository HEAD for the screen was `7998f814bc8d431914de9811f594a6d3c7f1533f`.
The PLE hash constants and EOS boundary semantics came from the pinned
`engine/strata/src/kernels/ngram.cpp` and
`engine/strata/include/strata/kernels/ngram.hpp` at that revision. The script
replays the same 16 head indices per token. The target representation is the
private Qwen3.8-Flash-Next IQ3_S KAR v4 archive's level-2 PLE row: 160 values
stored in 50 compressed bytes. This 50-byte value excludes metadata, hash
tables, allocator fragmentation, cache control, and GPU transaction overhead.
The archive provenance is recorded in the [paired KAR report](2026-10-03-kar-ple-ab.md).

## Inputs and method

All source text, token IDs, agent events, model assets, and per-row traces
remained outside Git. The script `scripts/ple-cache-reuse.py` stores only
aggregate results. The code corpus was the first 59 sorted tracked source
files with code suffixes from `engine/strata/src`, `control-plane/src`, and `gpu/kar/src`, up to
1,104,686 bytes; its SHA-256 is
`ceaa7f954876bc39f9802965aea8f5599dec3474988f3286acca58cff64189a8`.
The pinned Strata Qwen tokenizer returned 314,064 tokens; the first 262,144
were analyzed. The private token-array SHA-256 is
`59bcbbfb986eee79086faf1f3fa4f86a1bdd93e9ed0b68e56313b00c98880aad`.

The other two corpora reconstruct text from completed Three.js agent event
logs: visible reasoning/messages, command text/output, and MCP call
arguments/results. They are **proxies**, not captured model request token
streams. Repeated tool output or serialized fields can exaggerate locality;
omitted system/prompt formatting can shift it. The baseline event file
SHA-256 is `5b939b92e0961274ec99be1fc6661a6566003143bdc053fa9fa442d897a96073`;
it yielded 352,676 IDs from the Rust Qwen tokenizer, of which 262,144 were
analyzed (private token-array SHA-256
`df3d3521ecce8625d093535c20c0ae889953e9230da750854c1ad804cb0d1474`). The
KAR-ple event SHA-256 is
`f72f686a7e69851b2f3661beb27c7d4f02394565592ac97886631906c683ab47`;
all 80,628 tokenizer IDs were analyzed (private token-array SHA-256
`c6fd5510ea5efa0e8d44f4dc012624167b7057097a5d1b7aa15d7af231146cb1`). The two arms have different text
lengths and composition, so their hit rates are not a paired performance
comparison.

For each token the script computes eight bigram and eight trigram PLE row IDs
with the engine's 64-bit wrapping XOR hash. It then simulates fully
associative LRU caches, initially empty, at 64, 256, and 1,024 MiB nominal
compressed-payload budgets. A miss admits either the requested 50-byte row,
the aligned 16-row group (800 bytes), or the aligned 64-row group (3,200
bytes). `Ideal admission` is miss count times those sizes. It is not measured
PCIe traffic or storage I/O. The simulation assumes free lookups and eviction,
perfect packing, and no GPU cache or producer work.

| Corpus | Tokens | PLE row accesses | Unique rows | 64 MiB row hit | 64 MiB 16-row hit | 64 MiB 64-row hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tracked code | 262,144 | 4,194,304 | 1,080,010 | 74.25% | 67.82% | 58.41% |
| Baseline agent event proxy | 262,144 | 4,194,304 | 255,930 | 93.90% | 93.76% | 92.32% |
| KAR-ple agent event proxy | 80,628 | 1,290,048 | 383,788 | 70.25% | 67.21% | 57.92% |

| Corpus | 64 MiB row admission | 64 MiB 16-row admission | 64 MiB 64-row admission | 256 MiB 64-row hit | 1,024 MiB 64-row hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tracked code | 54.0 MB | 1,079.9 MB | 5,581.6 MB | 68.26% | 74.92% |
| Baseline agent event proxy | 12.8 MB | 209.4 MB | 1,031.4 MB | 93.83% | 94.05% |
| KAR-ple agent event proxy | 19.2 MB | 338.4 MB | 1,737.2 MB | 67.62% | 71.06% |

The largest unique-row set occupies 54.0 MB of compressed payload, so the
ideal 64 MiB row cache has no capacity misses in these finite prefixes: its
misses are compulsory. The 16- and 64-row groups also fetch many adjacent
rows never requested. Larger block budgets recover some hits, but the ideal
admission volume remains far above row admission. This argues for
**row-granular GPU admission** or compact packets containing only requested
rows, even if the private on-disk representation uses larger blocks for
indexing and sequential reads.

## Decision and next verification

Treat this as a design screen, not evidence of faster inference. Implement a
small bounded compressed-row cache with explicit hit/miss and upload-byte
telemetry, plus eviction under expert/KV pressure. Measure the same token
stream and model output against the native baseline on the Linux RTX 5090.
Capture actual PLE row-ID traces from prefill and decode to repeat the reuse
analysis, especially for 256K/512K contexts and two slots. A quality gate
and paired end-to-end agent runs are required before enabling the path.

To reproduce with the private token array and pinned source:

```text
python3 scripts/ple-cache-reuse.py --tokens TOKENS.json --ngram-source engine/strata/src/kernels/ngram.cpp --ngram-header engine/strata/include/strata/kernels/ngram.hpp --max-tokens 262144
```
