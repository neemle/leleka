# S3.5 sm_86 exact-speed-switch audit (STRA-249)

Static comparison of the sm_86 speed switches that vanilla Strata turns on by default against our counterparts. Reading only: no build,
no GPU job, no code change, no measurement. A gap found here is a second-wave leaf, not a fix in this leaf.

## 1. Basis

| Item | Value |
| --- | --- |
| Source read | `engine/strata/` in the branch worktree `.git/wt/stra-249` (branch `claude/stra-249`, cut from `claude/merge-opt` at `2457d81d`), never the main checkout |
| Upstream pin | `41cf05a06a25dd29103b7b27a2279a3f60c21876` (engine 0.1.50, app 0.2.5), `docs/upstream.md` "Current pin" |
| Cited lines | all file:line cites below are lines of that tree; the check command of section 6 prints nothing |
| Out of scope | identifying a kernel from our sealed PTX (hashed entry names); any timing; any quality run |

## 2. Counts, side by side

| Source | Count | Names |
| --- | --- | --- |
| `sed -n '26,34p' engine/strata/src/core/nv_defaults.cpp` (inside the `mj == 8 && mn == 6` block, opened at `engine/strata/src/core/nv_defaults.cpp:21`, off switch `:22`) | 9 | ADAPT_NOWAIT, ADAPT_LAG=2, CPU_IQ_ALL_EXACT1, SIDE_MIXER=2, ATTN_DAILY, GR_UP75, GU_SWIGLU, QSA_ROWS, B6_MMVQ_ROWS |
| the start-up line, `engine/strata/src/core/nv_defaults.cpp:65` (prints `set.size()`, which skips a switch the user already set, `:55`) | 9 on an untouched sm_86 environment | the same nine (the name list is printed at `:67`) |
| `docs/laptop-vs-vanilla.md` line 24 | 9 | the same nine |
| `docs/upstream-digest-2026-10-25.md` line 80 (section 1.3) | 10 | the nine plus DEQUANT_WIDE |
| this page | 12 rows | the nine, DEQUANT_WIDE (row 10), and two further sm_86-keyed defaults found by source search (rows 11, 12) |

Why the digest has ten and the engine prints nine: DEQUANT_WIDE is NOT in the `nv_defaults.cpp` table. Its sm_86 default lives in the kernel file
(`engine/strata/src/kernels/cuda/dequant_bf16.cu:284`, cc 6.1 or 8.6 at `:295`), so `STRATA_SM86_PERF=0` does not turn it off (only `STRATA_DEQUANT_WIDE=0` does,
`:285`) and the start-up line does not list it.

Command 2 of the leaf, `grep -rn "SM86_PERF" engine/strata/src`, prints exactly three lines, all in `nv_defaults.cpp` (`:22` the table's off switch, `:66` the message, `:82`
the off switch of `apply_spec_adapt_default`, which is opt-in and not part of the nine):

```
engine/strata/src/core/nv_defaults.cpp:22:        if (off("STRATA_SM86_PERF")) return t;
engine/strata/src/core/nv_defaults.cpp:66:                     sm86 ? "sm_86 (Ampere)" : "sm_60 (Pascal)", set.size(), sm86 ? "STRATA_SM86_PERF" : "STRATA_SM60_PERF");
engine/strata/src/core/nv_defaults.cpp:82:    if (off("STRATA_SM86_PERF")) return;
```

How the table is applied: `engine/strata/src/program/generate.cpp:2889` calls `apply_nv_defaults` only when every visible CUDA device has the same compute capability.
On the laptop RTX 3080 (sm_86, one GPU) that holds. A second search for other per-card switches (`major == 8 && minor == 6`, `sm86`, `sm_86`) found rows 10, 11 and 12 and
nothing else; `engine/strata/src/core/arch_defaults.cpp:126` prints a similar line but only for gfx12 / gfx1151 (AMD), not sm_86.

## 3. Legends

Speed: `ours slower` / `ours equal` / `ours faster` / `unknown`. At delivery every speed cell is `unknown`: a speed claim cannot be made from reading alone.

Lossless: every cell is a reading of source comments and code ("by source reading"). It is NOT the tensor or greedy comparison that `AGENTS.md` requires for a real non-lossy claim.
The vendor's own claim is quoted where it exists (`engine/strata/include/strata/core/nv_defaults.hpp:4`: a switch is in the table only when "its token ids equal the default's").

Counterpart: a lookup in `docs/upstream-port-plan.md` rows 2.1 and 2.2 (lines 38-39, quoted in section 4) plus the diff list at lines 255-290, row 2.4 (line 41), row 3.3 (line 51),
and a grep of `crates/` (command and result stated in the cell). `none` = no row and no grep hit.

Owner: the port-plan row. STRA-221 is the tracker item for the sm_86 companions of sealed PTX (STRA-221, Backlog); it is named only where no port-plan row exists, and is not an owner table.

## 4. The table

| # | Switch (value) | Default-on evidence | Kernel or path selected (vanilla) | Our counterpart | Lossless (by source reading) | Speed (ours vs vanilla) | Owner |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `STRATA_ADAPT_NOWAIT=1` | `engine/strata/src/core/nv_defaults.cpp:26` | no kernel; host policy: a verify window starts before the adaptive expert tier's copies have landed (`engine/strata/src/program/generate.cpp:1539`; users `:10237`, `:10329`) | none implemented: port-plan row 3.3 (line 51, status todo) names ADAPT_LAG but not NOWAIT; grep `ADAPT_NOWAIT\|NOWAIT` in `crates/`: 0 hits | NOT established, by source reading: `engine/strata/src/program/generate.cpp:10329` says evictions reach the device table before the copies land and the pool computes an evicted expert from the earlier activation, so which device rounds an expert can change; the vendor table header claims equal token ids (`nv_defaults.hpp:4`), the digest (1.3) says "adapt flags yes" change output. Not recommended for default until a greedy comparison | unknown (no speed claim from reading) | port-plan row 3.3 |
| 2 | `STRATA_ADAPT_LAG=2` | `engine/strata/src/core/nv_defaults.cpp:27` | no kernel; host policy: a window takes the tier's swaps only when 2 windows old (`engine/strata/src/program/generate.cpp:1549`; user `:10237`) | none implemented: port-plan row 3.3 (line 51, status todo); grep `ADAPT_LAG\|adapt_lag` in `crates/`: 0 hits | NOT established, by source reading: the comment at `engine/strata/src/program/generate.cpp:1546` says the answers are "as reproducible" as lag 1, i.e. deterministic in window count, not equal to lag 1; swapped-in experts reach the GPU one window later than at lag 1. Not recommended for default until a greedy comparison | unknown (no speed claim from reading) | port-plan row 3.3 |
| 3 | `STRATA_CPU_IQ_ALL_EXACT1=1` | `engine/strata/src/core/nv_defaults.cpp:28` | CPU: `iq256_gu_rows_exact_one` for a one-token gate/up row of IQ types 16, 17, 18, 21, 22 (`engine/strata/src/kernels/cpu/native_expert.cpp:329`, call `:333`). Gate `:323-325` needs ggml-cpu built for AVX2 and not AVX-512, and `:329` needs `!cpu_avx512_ok()`, so on an AVX-512 core it is inert unless `STRATA_FORCE_AVX2=1` (source reading; the log line `strata ab: GATE=STRATA_CPU_IQ_ALL_EXACT1 active=1` at `:332` shows when it fires) | none: grep `exact_one\|EXACT1\|ALL_EXACT` in `crates/` gives only an unrelated `exact128-slot` comment at `crates/cuda-driver/src/original_expert_slots.rs:206`; the vendored `crates/native-cpu-expert/src/native_expert.cpp` has 0 matches of `exact_one`; no port-plan row (row 2.3 does not name it) | equal output claimed, by source reading: `engine/strata/src/kernels/cpu/native_expert.cpp:320` says the rows are ggml-cpu's AVX2 single-token dot "bit for bit" | unknown (no speed claim from reading; may be inert on both of our AVX-512 hosts, which STRA-247 and STRA-271 can read off the vanilla start-up log) | no port-plan row; STRA-221 tracker; second-wave candidate only if the switch is active |
| 4 | `STRATA_SIDE_MIXER=2` | `engine/strata/src/core/nv_defaults.cpp:29` | no new kernel; scheduling: the mixer's input-only work (GDN gates, QSA indexer chain, gate projection, QSA queries) on side streams inside the verify graph (`engine/strata/src/core/verify.cpp:189`; uses `:1145`, `:1069`; side stream member `engine/strata/include/strata/core/verify.hpp:552`) | none implemented: port-plan row 2.1 and diff-list line 271 say MISSING (our window is one stream); grep `SIDE_MIXER\|side_mixer` in `crates/`: 0 hits | equal output claimed, by source reading: `engine/strata/src/core/verify.cpp:187` "bitwise the same outputs" (scheduling only) | unknown (no speed claim from reading; the port-plan estimate of 300-700 us is an estimate, not a measurement) | port-plan row 2.1 |
| 5 | `STRATA_ATTN_DAILY=1` | `engine/strata/src/core/nv_defaults.cpp:30` | CUDA decode attention: chunk pass `attn_chunk_kernel_pre75` (`engine/strata/src/kernels/cuda/qsa_decode_attn.cu:561`, selected via `daily_attn` `:854` and `pre75_attn` `:882`) and the merge `attn_merge_v2_kernel` (`:943`, follows ATTN_DAILY) | none implemented: port-plan row 2.1 and diff-list line 269 say MISSING (ours is the old decode chunk kernel); grep `ATTN_DAILY\|attn_daily` in `crates/`: 0 hits | equal output claimed, by source reading: `engine/strata/src/kernels/cuda/qsa_decode_attn.cu:849` "bit for bit the default kernel's partials"; the merge is "bitwise the same output" (`:951`) | unknown (no speed claim from reading) | port-plan row 2.1 |
| 6 | `STRATA_GR_UP75=1` | `engine/strata/src/core/nv_defaults.cpp:31` | CUDA hyper-connection up projection: `gr_up75_kernel` for 3 or more tokens (`engine/strata/src/kernels/cuda/fused_gr.cu:442`, launched `:1350`, gate `up75_on` `:1193`) | partial: port-plan row 2.1 and diff-list line 272 say PARTIAL (`chain_gr_up8/16` already hoist the loads); grep `GR_UP75\|up75` in `crates/`: 0 hits | equal output claimed, by source reading: `engine/strata/src/kernels/cuda/fused_gr.cu:1191` "bitwise gr_up_multi_kernel" | unknown (no speed claim from reading) | port-plan row 2.1 |
| 7 | `STRATA_GU_SWIGLU=1` | `engine/strata/src/core/nv_defaults.cpp:32` | CUDA routed experts: gate/up, SwiGLU and the q8_1 blocks in one launch, `native_gu_swiglu_kernel` (`engine/strata/src/kernels/cuda/iq_kernels.cu:2766`, launched `:4145`, gate `gu_swiglu_on` `:4110`) | partial or none: port-plan row 2.1 and diff-list line 275 say MISSING / PARTIAL (our `chain_swiglu_quant_kernel` fuses SwiGLU with the quantizer only, `crates/cuda-driver/src/chain_window.cu:701`); grep `GU_SWIGLU\|gu_swiglu` in `crates/`: 0 hits | equal output claimed, by source reading: `engine/strata/src/kernels/cuda/iq_kernels.cu:4107` "bitwise the same hq" | unknown (no speed claim from reading) | port-plan row 2.1 |
| 8 | `STRATA_QSA_ROWS=1` | `engine/strata/src/core/nv_defaults.cpp:33` | CUDA QSA block scores for up to 4 queries: `block_scores_rows_kernel` (`engine/strata/src/kernels/cuda/qsa_select.cu:1075`, taken at `:1719` only for the exact value "1", wrapper `:1795`) | none: no port-plan row names QSA_ROWS (row 2.5 is top-k, not scores); grep `QSA_ROWS\|block_scores_rows` in `crates/`: 0 hits (only an unrelated JSON key `completed_qsa_rows`); our stage names `qsa_block_scores_topk` (`crates/cuda-driver/src/original_verify_window_planner.rs:129`) say nothing about the variant, and PTX is out of scope | equal output claimed, by source reading: `engine/strata/src/kernels/cuda/qsa_select.cu:1718` "the same bits" | unknown (no speed claim from reading) | no port-plan row; STRA-221 tracker; gap candidate for a second-wave leaf |
| 9 | `STRATA_B6_MMVQ_ROWS=1` | `engine/strata/src/core/nv_defaults.cpp:34` | CUDA MMVQ multi-column exact layout, activation fragment loaded once per weight block, 2 rows (`b6_launch` `engine/strata/src/kernels/cuda/native_mmvq.cu:1457`, call `:1478`, mode `:1161`); only formats with a B6 specialization, and not with `STRATA_TSUM` (`:1461`) | none: no port-plan row names it (row 2.1 names interleaved MMVQ, a different switch); grep `B6_MMVQ\|b6_rows` in `crates/`: 0 hits | equal output claimed, by source reading: `engine/strata/src/kernels/cuda/native_mmvq.cu:1315` "every output is bitwise the default exact layout's" | unknown (no speed claim from reading) | no port-plan row; STRA-221 tracker; gap candidate for a second-wave leaf |
| 10 | `STRATA_DEQUANT_WIDE` (not in the table; card default on cc 6.1 and 8.6) | `engine/strata/src/kernels/cuda/dequant_bf16.cu:295` (kernel file, not `nv_defaults.cpp`; `STRATA_SM86_PERF=0` does not turn it off) | CUDA dequantization of Q4_K, Q5_K, Q6_K, IQ4_XS (types 12, 13, 14, 23, `:282`) as 8 values per thread, 16-byte stores (`wide8`, taken at `:363-364` via `dequant_wide_on` `:284`) | not ported: port-plan row 2.4 (line 41) and analysis line 106 ("not applicable" to sm_120; our `leleka_prefill_dequant_*` run one thread per element; a thread-per-8 variant "could only matter on the 3080 (not measured)"); grep `DEQUANT_WIDE\|dequant_wide` in `crates/`: 0 hits | equal output claimed, by source reading: `engine/strata/src/kernels/cuda/dequant_bf16.cu:200` "bitwise the same (dequant_wide_parity)" | unknown (no speed claim from reading; port-plan line 146 bounds it at 0.3 % of a chunk on the 5090 only, not on the 3080) | port-plan row 2.4 |
| 11 | Q8_0 dense MMVQ, one row per block (no switch name; opt-out `STRATA_NO_MMVQ_ROWS2`) | `engine/strata/src/kernels/cuda/native_mmvq.cu:1307` (cc 8.6 class at `:1275`, `n_out >= 2048`) | CUDA: `native_mmvq_multi_kernel` with 1 row per block for Q8_0 projections (`q8_0_rows1` `:1296`, used `:1491-1498`); not governed by `STRATA_SM86_PERF` | none: no port-plan row; grep `MMVQ_ROWS2\|q8_0_rows1` in `crates/`: 0 hits | equal output claimed, by source reading: `engine/strata/src/kernels/cuda/native_mmvq.cu:1270` "every output is the same bits" | unknown (no speed claim from reading) | no port-plan row; STRA-221 tracker; gap candidate for a second-wave leaf |
| 12 | MMVQ_IL rows tables keyed to cc 86 (opt-outs `STRATA_MMVQ_IL_T1`, `STRATA_MMVQ_IL_Q3K`) | `engine/strata/src/kernels/cuda/native_mmvq.cu:3104` (2-4 columns, `kIlRows_86` `:3031`) and `:3090` (1 column, `kIl1Rows_86` `:3078`); the opt-outs default on (`il_env_on` `:3092`); lookup `native_mmvq_il_rows_for` `:3143`, `il_rows` `:3195`. Whether the whole IL path is default-on was not traced here (digest 1.3 lists MMVQ_IL as a default bitwise switch for all cards) | CUDA interleaved-activation MMVQ, rows per warp from a per-architecture table (`native_mmvq_il_kernel` `:1669`) | none: port-plan row 2.1 names "interleaved MMVQ 2-4 columns" and diff-list line 276 says MISSING (we run the old exact `head_n*_t*` kernels); grep `MMVQ_IL\|mmvq_il` in `crates/`: 0 hits | equal output claimed, by source reading: `engine/strata/src/kernels/cuda/native_mmvq.cu:2985` "bitwise the same output, so the table is only speed" | unknown (no speed claim from reading) | port-plan row 2.1 |

Row-by-row result: 12 rows. 9 are in the vanilla table (rows 1-9), 1 is a card default outside it (row 10), 2 are further sm_86-keyed defaults found by source search (rows 11, 12).
Lossless by source reading: 10 rows give an equal-output claim (3-12), 2 rows (1, 2) are NOT established and are not recommended for default.

Port-plan rows 2.1 and 2.2, `sed -n '38,39p' docs/upstream-port-plan.md`, quoted:

> | 2.1 | sm_120 bitwise decode set (`SIDE_MIXER=2`, `ATTN_DAILY`, `GR_UP75`, `GR_DOWN_TG=1`, `GU_SWIGLU`; interleaved MMVQ 2-4 columns; `ba2c2d5f`, `94104176`, `75afe3f4`, `ffac97f7`, ...) | compare each against our chain kernels / MMVQ; port what is not already ours | I, R | diff list below, nothing implemented |
> | 2.2 | #783 decode series and F7 ports (multi-token router, float4 combine, fused per-head RMSNorm+RoPE, batched K/V append, exact-T GDN, MTP catch-up skipping rejected rows, late shared-expert fork, multi-block argmax) | diff the list against `docs/chain-kernels.md`; port the missing | I, R | diff list below, nothing implemented |

Row 2.2 names none of the twelve switches. Of the twelve, 5 are named by row 2.1 (4, 5, 6, 7, 12), 1 by row 2.4 (10), 2 by row 3.3 (1, 2), 4 by no row (3, 8, 9, 11).

## 5. Rows handed to STRA-271 (S3.4) for measurement

Every speed cell above is `unknown`. All twelve rows are passed to STRA-271 at COMPONENT level (kernel or stage timing, same workload, paired); nothing here is an end-to-end claim.
Suggested order for STRA-271, by what source reading shows:

| Group | Rows | Why measure first |
| --- | --- | --- |
| we have no counterpart and the switch is bitwise by claim | 4, 5, 7, 8, 9, 11, 12 | decode-path kernels the 3080 runs every round; the port-plan numbers for 4, 5, 7, 12 are estimates, rows 8, 9, 11 have no estimate at all |
| partial counterpart | 6 | delta against `chain_gr_up8/16` unknown |
| not ported, bounded only on the 5090 | 10 | the 0.3 % bound in the port plan is for sm_120, not the 3080 |
| placement policy, equal output NOT established | 1, 2 | a speed result is only usable after a greedy comparison against lag 1 and against vanilla |
| may be inert on our hosts | 3 | read the vanilla start-up log for `GATE=STRATA_CPU_IQ_ALL_EXACT1 active=1` before measuring (STRA-247 records that log) |

Gaps this audit found, for second-wave leaves (not fixed here): rows 3, 8, 9, 11 have no port-plan row and no counterpart; rows 1, 2 sit in port-plan row 3.3 (todo) and need a quality gate;
row 10 is marked "not applicable" in the plan on 5090 evidence only. None of these is a claim that ours is behind: it is `unknown` until measured.

## 6. Verification commands (run in the worktree root)

```
sed -n '26,34p' engine/strata/src/core/nv_defaults.cpp
grep -rn "SM86_PERF" engine/strata/src
grep -o 'engine/strata/[A-Za-z0-9_/.+-]*:[0-9]*' docs/experiments/2026-10-28-s3-5-sm86-switch-audit.md | while IFS=: read f n; do sed -n "${n}p" "$f" | grep -q . || echo "MISSING $f:$n"; done
grep -c "by source reading" docs/experiments/2026-10-28-s3-5-sm86-switch-audit.md
grep '^| ' docs/experiments/2026-10-28-s3-5-sm86-switch-audit.md | grep -ci "faster\|slower"
grep '^| ' docs/experiments/2026-10-28-s3-5-sm86-switch-audit.md | grep -ci "unknown"
grep -c "STRA-271" docs/experiments/2026-10-28-s3-5-sm86-switch-audit.md
grep -c "none\|port-plan\|grep" docs/experiments/2026-10-28-s3-5-sm86-switch-audit.md
git diff --name-only <base>..HEAD
```

Limits: no kernel was identified from PTX; no output was compared; no speed was measured; the 3080 laptop and the 5090 server were not touched. "Lossless" is a reading of comments and code
paths, not a result.
