# V-only KV feasibility screen, 2026-10-03

## Question and scope

**Methodology correction:** this custom V→K regression screen is not a
replication of the cited Keyless Attention method. Its results cannot be
used to judge that method or the quality effect of physically removing K.
The cited [Keyless Attention paper, §§2.2–2.4 and §4](https://arxiv.org/html/2606.21848v1)
uses a dedicated value-space query-routing projection and trains its
evaluated models from scratch. Exact conversion of existing multi-head
weights has an explicit subspace condition. Our earlier small activation
regressions did not establish that condition or implement that routing.

Can the full QSA attention key be replaced by a cheap transform of the cached
value? This is an **offline activation and attention screen**, not a V-only
serving run. The normal K+V cache remained allocated in every model run. The
separate QSA indexer keys were unchanged. The user goal requires model quality
and throughput with a real V-only cache; these data only reject the simple
candidate studied here.

The host was the Linux RTX 5090 (driver 595.91.07, CUDA 13.2) and the same
Qwen3.8-Flash-Next IQ3_S shards and Strata source as
[the paired report](2026-10-03-kar-ple-ab.md). Greedy runs used `--kv int8`,
one 4K context slot, `--kv-resident 4096`, `--expert-cache 8192`,
`--prefill 512`, `--spec 4`, and 160 output tokens. The short context makes
this a screening experiment, not the charter's 256K quality gate.

An opt-in debug build copied K, V and Q activations from Strata's ordinary
speculative verifier into private files. Only the first token of each verifier
window was used, excluding speculative draft rows. The second prompt's 160
greedy output IDs were **identical** between the original engine, the K/V
trace build and the final K/V/Q trace build. A first attempt to copy Q before
the attention kernel changed output IDs after token 26; those measurements
were discarded. Moving the diagnostic copy after attention restored all 160
greedy IDs. Trace collection is refused in `--serve` and for more than 512
generated tokens.

## Reconstruction on held-out activations

For each of 12 QSA layers and two KV heads, the candidate learned an
independent affine 2×2 map for every adjacent V pair to predict the
post-normalization, post-RoPE K pair. This is 128 small maps per head, fitted
with ridge regularization on the first coding prompt. It was compared with
directly copying V into K and with predicting each K dimension by its
training mean. The independent second coding prompt had 51 captured verifier
windows; the first had 57. Lower relative L2 error is better.

| Held-out K predictor | Relative L2 error |
| --- | ---: |
| Copy V | 1.0933 |
| Per-dimension training mean | 0.8595 |
| Learned 2×2 V→K maps | 0.8788 |

A within-prompt 34/23-window split also gave 0.8685 for the learned maps
versus 0.8537 for the mean. Thus the proposed small transform did not beat
the mean-K control in either split.

## Attention proxy on real Q activations

Using an independent, output-parity-checked trace of the second prompt,
offline attention compared each real Q with only the earlier generated-token
keys captured by this diagnostic. It did **not** include the complete prompt,
QSA indexer's selected cells, cache quantization, or the rest of the model.
Across 13,248 head/query comparisons, the results were:

| K proxy | Best-key agreement | Mean top-5 overlap | Attention-output relative L2 |
| --- | ---: | ---: | ---: |
| Copy V | 5.87% | 27.51% | 0.3680 |
| Learned 2×2 V→K | 8.07% | 31.19% | 0.3555 |
| Position-aware 2×2 V→K | 10.74% | 35.21% | 0.3479 |
| Position-aware ridge V→K | 26.77% | 55.02% | 0.3023 |

The third candidate removes the model's default, unscaled NeoX RoPE
(64 rotated dimensions, base 10 million) from calibration K before fitting
the same per-pair map, then applies RoPE at each held-out position to the
predicted K. It used the same 57 calibration and 51 independent held-out
verifier windows, and the same 13,248 attention comparisons. The new result
was reproduced by `scripts/kv-keyless-attention.py --rope-base 10000000`.
The fourth candidate fits a full per-layer, per-head linear V→unrotated-K map
with ridge regularization. Ridge strength was chosen solely within the
calibration trace using a chronological training/validation split, then
refitted on all 57 calibration windows. No held-out rows selected its
strength. It improved this limited attention proxy, but a 30.2% relative
attention-output error and 26.8% best-key agreement remain far from a
demonstrated quality pass.

These errors concern only the custom predictors tested above. They do not
evaluate the paper's trained query-routing method. `Wq_keyless` conversion,
its treatment of Q/K normalization and RoPE, and a physical V-only runtime
were not implemented. No V-only memory, agent quality, or runtime speed
was measured.

The maximum **theoretical** saving from deleting INT8 K codes and scales in
the current QSA layout is 528 bytes per token per QSA layer: 198 MiB of
resident VRAM for one 32,768-cell slot, 396 MiB for two such slots, plus up to
1.547 GiB of host mirror at 256K context per slot. The independent indexer
keys and page tables still use memory. A keyless transform or corrective
residual would have its own cost.

The private prompts, K/V/Q traces, output IDs, and numerical reports remain
outside Git under `/home/para/.cache/strata-next/keyless-feasibility/` on the
GPU host. The repository contains only the opt-in diagnostic capture and
offline analysis scripts. The next candidate needs a held-out attention
quality pass before implementing a physical V-only cache; then it needs real
256K model output, tool-call, and agent-task comparisons against K+V.
