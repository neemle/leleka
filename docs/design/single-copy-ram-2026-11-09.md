# One copy of the model in host RAM (design, 2026-11-09, branch `claude/single-copy-ram`)

Base `claude/hexagonal-finish-14ee3a` (b686f6ab7). Evidence labels as in `memory-single-copy-and-elastic-state.md`: **M** measured (record named), **S** read from source, **E** estimate, **U** not verified.
No GPU job and no server command were run for this page; the server numbers are the owner's 2026-11-09 reading. Nothing here is a performance claim.

## 1. Finding

The product already holds one copy. The lab does not. Everything the single-copy work built is merged (`claude/sparse-memfd`, `claude/kar-file-source`, `claude/single-copy`, `-base`, `-win` are all ancestors of `main`
and of the base; `rtx5090-32g` has `memfd_extents: ple_only`, the extents digest is pinned, the checklist rows Q12/A6 record bitwise identity and MemAvailable 8.5 -> 45.1 GiB). What the owner measured on 2026-11-09 is the
**lab holder's full 55.3 GB memfd**, not the sparse memfd of `leleka up`:

| measured 2026-11-09 (M, owner) | GiB (from GB) | explained by (S/E) |
|---|---:|---|
| Shmem 58.6 GB | 54.6 | full memfd 51.50 + pinned K/V 3.09 + head/MTP pins 0.57 = 55.2 (a sparse memfd would give 14.90 + 3.09 + 0.57 = 18.6, which is the A6 measurement) |
| engine touches 3.9 GB of the memfd | 3.6 | PLE rows only: ~1M distinct rows after ~250k tokens, one 4 KiB page each (`design` A.4) |
| RssAnon 55.1 GB (one region 46.54 GiB + heap 0.95 GiB) | 51.3 | resident expert bank 46.84 GiB (GGUF shard 0) + dense host copy 1.37 + arena/pool/rings ~2 |
| MemAvailable 7-8 GB, Free ~1 GB, page cache ~2.6 GB | | 121 - 54.6 - 51.3 - 2.6 - ~4 (kernel, gateway, Codex, node) |

Why the holder: `scripts/e2e/decode/single-copy-holder.sh` ran `leleka seal-exec --file KAR --expect-bytes 55295529472 -- python3 single-copy-holder.py` **without `--sparse-ple`**; `single-copy-window.sh` and
`cmp_window.sh` restart the holder with that script, and the older `run_holder2.sh` / `kar_holder2.py` (outside the repository) copy the whole file too. Every holder job (`spd_ab_job.sh`, `cmp_codex_job.sh`, the Codex replays)
runs `leleka up --foreground --kar-fd FD`; the supervisor then pins the extents digest (profile `ple_only`), the engine hashes only the extents inside the full copy, and starts without complaint. The run is bitwise correct and
wastes 36.6 GiB (S: `supervisor/archive.rs` `open_inherited_archive`, `engine .../inherited_kar_archive.rs` `open_sparse`). U until `holder3.out` (`holder3 ready fd=.. bytes=.. allocated=..`) or
`scripts/e2e/decode/ram-inventory.sh` (memfd block: apparent vs allocated) is read on the server: both are read-only.

## 2. Where the model bytes live (S)

| copy | built by | file / function | class | GiB | read by |
|---|---|---|---|---:|---|
| resident expert bank (GGUF shard 0, 144 tensors, native IQ3_S/IQ4_NL blocks) | the engine at stack open | `model-format/src/qwen4exp_expert_source_bank/qwen4_exp_artifact.rs` `load_resident_expert_source` -> `load_banks` -> `gguf_resident/verified_gguf_file.rs` `load_resident_tensor` (heap or huge-page buffer; `bulk_read::read_into`, O_DIRECT by default) | anon, page-locked later | 46.84 | VRAM tier fill, PCIe staging, CPU leg, prefill ring |
| sealed KAR memfd, full | the holder (`seal-exec` without `--sparse-ple`, or `kar_holder2.py`) | `deploy/src/sealed/linux.rs` `seal_file_report` (parallel O_DIRECT fill, `sealed/linux/copy.rs`) | shmem | 51.50 | PLE rows only (3.6 GiB touched) |
| sealed KAR memfd, sparse (product) | `leleka up/run` supervisor | `supervisor/archive.rs` `seal_archive` -> `sealed.rs` `seal_extents_report`; extents from `sealed/exec_arguments.rs` `archive_serve_extents` | shmem | 14.90 | PLE rows (`read_rows_chunk`) |
| VRAM expert tier | engine | `qwen_forward/original_serve_residency/open_tier.rs`, copies bank bytes by profile rank (11,280 slots, 1.95 MiB each, 21.5 GiB) | device | | the MMQ kernels decode a block in registers per multiply; no decoded copy is stored (S) |
| page cache of the shards | the load | `memory_governor/page_cache.rs` `drop_file_cache` (twice: after the bank, after the stack open) | file | ~2.6 (M) | nothing |

So in the product the bytes are not duplicated: the bank holds the experts, the memfd holds PLE rows (a different tensor family, KAR level 2), and the 1223 other records of the archive (never read) are holes.
The VRAM tier is already "compressed, decoded only where multiplied" in the Original's own format (GGUF quant blocks). What the owner asks beyond that, a KAR-coded bank (35.16 GiB instead of 46.84), is a different
and lossy encoding (relative L2 0.33 at level 2, 0.165 at level 3) and is section 4, step 6.

## 3. Candidates

| # | candidate | smallest change | freed (host) | quality / identity | risk | status |
|---|---|---|---:|---|---|---|
| C1 | holder seals sparse (`--sparse-ple`), supervisor refuses a `ple_only` profile on a full memfd | 1 script line + `sealed/single_copy.rs` (40 lines) + 12 lines in `supervisor/archive.rs` | **36.6 GiB** shmem (E; A6 measured 55.2 -> 18.6 GiB Shmem) | bitwise: same rows, same pages (Q12: 2057/2057 top-16 rows, 1036/1036 draft lines) | the live holder must be restarted; old jobs with profile `full` need `HOLDER_MEMFD=full` | **this commit** |
| C2 | bank built from the memfd / KAR | new decoder, GGUF-layout kernels, F32 scratch (18.75 MiB per expert) | 11.7 GiB host, +3.7k VRAM slots (E: 21.5 GiB / 1.465 MiB) | lossy (L2); needs the 245k quality gate | high; refused today with the optimized MMQ owners | step 6, experimental |
| C3 | PLE from the file, O_DIRECT, bounded row cache (`kar_source: file`) | exists (`rtx5090-32g-file`) | 14.9 -> cache size (E: ~4 GiB touched at 256k) | bitwise (per-read identity check) | decode 82.7 vs 153-154 tok/s measured with the page-cache form (A6); O_DIRECT cache never measured; model volume is unstable | step 5, owner approval |
| C4 | bank as `mapped` (B1/B2) | exists | ~0 at 256k (whole bank touched per prefill chunk) | bitwise | prefill/decode loss (job 917) | rejected |
| C5 | drop the dense host copy after upload (T12) | engine | 1.37 GiB | bitwise | low | step 3 |
| C6 | park on overwrite (T6/T7) | store | 3.2 GiB at 245k | bitwise restore | medium | step 4 |

Files of the speed session (`original_serve_residency*`, `cpu_expert_miss`, `original_verify_gpu_plan*`, `original_expert_stager*/cache*`) are not touched by C1. C2, C5 and C3's engine part would touch
`original_serve_residency/open_tier.rs` only to read the compressed form; that is for the owner of that session.

## 4. Ordered steps and what each measures

Common record (charter): server `rnr5090`, RTX 5090, driver 595.99, CUDA 13.2, binary sha256, model digests (shards `4c1eb2ce`, `316b46f3`, archive `536d612c`), cache state at start, token counts and distributions.
Series every 5 s by `scripts/e2e/sample_env.sh` + `scripts/e2e/decode/ram-inventory.sh` at READY, at each turn end and every 60 s: RssAnon, RssShmem, VmLck, Shmem, MemAvailable, Free, Cached,
`/proc/pressure/memory` (some/full total), `/proc/vmstat` `allocstall_*`, `pgscan_direct`, `compact_stall`, swap. Report deltas over the run, not boot totals (the 2026-11-09 totals are since boot).

| step | change | measurement before -> after | gate |
|---|---|---|---|
| 0 | read-only evidence on the server (no restart) | `holder3.out` allocated bytes; `ram-inventory.sh before`; PSI and vmstat counters | memfd allocated ~55.3 GB confirms section 1 |
| 1 | this commit; then restart the holder with `single-copy-holder.sh` (hex-finish owns the queue) | Shmem 58.6 -> ~20 GB; MemAvailable 7-8 -> ~44 GiB (E); RssAnon unchanged; PSI memory some and allocstall per hour -> ~0 (U, the hypothesis of the host stalls); engine log `sealed memfd` line shows 14.9 GiB | identity: replay `out_sha` of every request equal (`scripts/e2e/codex/speed/replay_hash.py`), top-16 logprob rows and draft trace equal on the replay gate; **paired A/B, n >= 10 blocks**, arms F (`HOLDER_MEMFD=full` + `LELEKA_ALLOW_FULL_MEMFD=1`) and S (sparse), interleaved by holder restart, same recorded cells (`VANL/nestng-crm-r2`, `VANL/ttt-r3`) through `spd_ab_job.sh`, `ab_report.py RUN F S --skip 3`; tok/s within run noise (A6: +0.58 %, se 0.91) and host-stall spans (prefill input) not longer |
| 2 | retire the Python holders: `run_holder2.sh` and `kar_holder2.py` (buffered 16 MiB reads leave a second 50 GB copy in the page cache) replaced by `single-copy-holder.sh` everywhere; `baseline-reboot-series.sh` and `kar-file-ab.sh` still name them | `fincore` of the KAR and shards (`ram-inventory.sh` pagecache block) after the holder is READY: ~0 | page cache of model files < 1 GiB |
| 3 | T12: free the dense host copy after upload | RssAnon -1.4 GiB | ids identical, replay `out_sha` equal |
| 4 | T6/T7: park on overwrite | anon -3 GiB at 245k; switch latency +0.4 s at most | restored state bit-equal |
| 5 | C3: PLE from file, O_DIRECT, bounded cache | Shmem -10 GiB (E) | `window.ple`, tok/s, TTFT within noise on the 245k replay, else keep step 1 |
| 6 | C2: KAR-coded expert bank and slots (experimental, never default) | host -11.7 GiB, slots +33 % (E) | the Original's own quality envelope at 245k (separate gate, charter), then paired A/B n >= 10 |

## 5. What this commit does (step 1, code)

* `crates/deploy/src/sealed/single_copy.rs`: `single_copy_verdict(form, allocated_bytes, allow_full_copy)`. A `ple_only` profile accepts an inherited memfd that allocates at most the extents (16,000,348,672 B) + 1 GiB;
  anything above is refused with the remedy. `LELEKA_ALLOW_FULL_MEMFD=1` is the explicit, logged override; `memfd_extents: full` profiles are unaffected.
* `sealed/linux.rs` `inherited_archive_allocated_bytes(fd)` (`st_blocks * 512`; a stub on non-Linux).
* `supervisor/archive.rs` `check_single_copy`, called from `open_inherited_archive` (the one path of `up --kar-fd` and `run --kar-fd`).
* `scripts/e2e/decode/single-copy-holder.sh`: `--sparse-ple` by default, `HOLDER_MEMFD=full` for the old form.
* Tests: verdict table, override, `st_blocks` of a real memfd (hole = 0, 4 MiB written = 4 MiB). U: the end-to-end run on the server with a real holder.

## 6. Not verified

The cause in section 1 is derived from the byte accounting and the scripts; it is not read from the server. The PSI/allocstall improvement is a hypothesis until step 1 is measured. The end state is
RAM = PLE 14.9 + bank 46.84 + K/V 3.09 + other ~4 = ~69 GiB of 121, not "compressed everywhere": that needs steps 5 and 6.
