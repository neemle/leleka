# Experimental Strata modes: Rust port status (2026-10-14)

Branch `claude/port-experimental` (based on `claude/port-main`). Everything here is **experimental and off by
default**: `OptIn::default()` enables nothing, every closed program refuses to open without an enabled mode, and
refuses again while its PTX pin does not match. The six PTX were compiled with nvcc 13.2.86 and pinned on 2026-10-15
(commit `53758bb69`); since the 2026-11-03 re-sync (below) four of them are older than their `.cu` and refuse to open until
the server rebuilds them.

## What exists

| Item | Rust reference (`crates/experimental-ref`) | CUDA program (`crates/cuda-driver/src/experimental_*.cu`) |
| --- | --- | --- |
| Q4_0 / K8V4 / rotated-INT8 KV, FWHT-256 | `fwht`, `q4_0`, `kv_q8`, `layout`, `cache` | `kv_q4` (FWHT, Q4_0 append step/batch, gather), `kv_q8` (INT8 append/gather, K8V4 K half, V-only) |
| Keyless V-only cache, query routing | `keyless` (artifact parser, fmaf routing, RoPE keys), `attn` | `keyless`, `qsa_attn` (modes 2/3/4 + merge) |
| Control vectors | `cvec` (GGUF parse, tables, apply twin) | `cvec` |
| KV streaming / ring | `kv_stream` (planner arithmetic, CLOCK resolver oracle) | `kv_stream` (reset, resolve, copy, ring table, u4 copy) |
| Remote experts (second GPU tier) | `remote_experts` (selection, 512 MiB admission, grouping, RemoteMeta 1608 B, scatter) | none: reuses the existing grouped expert kernels |
| Seal plan | `docs/cuda-seal-plan-additions-experimental.json` (`oracle/gen_seal_additions.py`) | flags `-ptx -O3 -arch=sm_120 -std=c++17`, precise math |

Rust driver: `cuda-driver/src/experimental.rs` (modes, opt-in, pins, entry signatures, geometry, admission; pure),
`experimental_gpu.rs` (Linux facade, a bounds-, alias- and signature-checked launch builder, one drain per sequence),
`experimental_gpu_smoke.rs` (`#[ignore]`d). Runtime: `leleka-runtime/src/experimental.rs` + `NativeBackendConfig::experimental`.

## Verification (no nvcc, no GPU)

* Golden fixtures are produced by compiling the Original's own host C++ (extracted verbatim with awk) on the dev
  machine: KV formats (Separate and Fused FMA contraction), streaming plan (480 cases) and CLOCK resolver, control
  vector loader (19 cases), remote-experts selection/grouping/meta/scatter (40 + 200 cases).
* The literal `.cu` text is executed by a thread-per-CUDA-thread CPU emulation (`oracle/emu`) and compared bit for
  bit with the Rust references (`tests/emulated_kernels.rs`); `tests/literal_port.rs` guards that every Original
  kernel-body line is still present in each port.
* `experimental.rs` cross-checks every entry's parameter kinds and `__launch_bounds__` against the `.cu` text.
* `cargo check --target x86_64-unknown-linux-gnu --all-targets -p leleka-cuda-driver --features cuda-driver -p leleka-runtime` is clean of new warnings.

## Open items (honest)

1. None of the six programs has run on a GPU (compiled with nvcc 13.2.86 on 2026-10-15; four need a reseal after the
   re-sync, see below). Root: reseal, then run
   `cargo test -p leleka-cuda-driver --features cuda-driver -- --ignored experimental_gpu`.
2. nvcc FMA contraction decides Q4_0 bytes (Separate vs Fused models are both fixtures); the Q4 smoke reports which
   model the device matches. `cvec` uses the fast `__expf` exactly as the Original: its pending-write path is not a
   bit claim.
3. Streaming host tier: the facade copies from `DeviceBuffer`s; real pinned, mapped host memory (zero-copy) is not
   bound. Miss order of the resolve kernel is nondeterministic on device; the smoke checks invariants, not order.
4. The forward pass does not consume the new cell formats, the keyless artifact, the streaming plan or the cvec hook
   (the runtime's QSA path is a different, INT8-resident layout). `experimental::ensure_consumed` therefore refuses
   any enabled mode at Load instead of letting an opt-in silently do nothing; flip `FORWARD_CONSUMER_WIRED` only
   with the consumer.
5. Remote experts: the second CUDA context, pinned zero-copy staging and the launches of the existing grouped
   expert kernels need two devices. Selection, admission, grouping, metadata and scatter are tested; `experimental_routed`
   / `experimental_experts` prefill patches are not ported.
6. Host write-through (`host_*`/`stage_*` mapped pointers of the append kernels) is passed as null.

## Re-sync to Strata pin `41cf05a0` (2026-11-03)

The ports were made against the first import (`d9ab8435`, engine 0.1.35). The 2026-10-25 upstream sync (`docs/upstream.md`, pin
`41cf05a0`, engine 0.1.50) moved the Original kernels and the ports were not re-synced, so four of the six `literal_port`
tests failed on `main` (1, 5, 20 and 197 Original kernel-body lines missing). Branch `claude/experimental-resync` closes that.
It was done on a host without nvcc and without a GPU: the `.cu` text, the guard, the pins and the reseal tooling are done here; the PTX of four
programs has to be rebuilt on the server (list below). Nothing on the shipped 5090 serve path was touched: the six programs are
experimental, opt-in and off by default, and `engine/strata` is unmodified.

### What drifted, and what was done

| Program | Original change since the first import (device code) | Guard found missing | Decision |
| --- | --- | --- | --- |
| `kv_stream` | `resolve_kernel`: `if (lookups > 0) atomicAdd(&s_lookups, lookups)` (upstream #783), same counter value | 1 line | Re-ported literally |
| `kv_q4` | `kv_append_q4_kernel` gained `step_stride` and `planes` (multi-token append: `blockIdx.z = step_idx * planes + plane`) | 5 lines | Re-ported literally; the entry keeps its ABI and passes `step_stride = 0`, `planes = 2`, which is the Original's single-step launch |
| `kv_q8` | `kv_append_q8_kernel<MULTI>` with `step_stride` / `cur_stride` (S26 multi-token append, 4 lines); `kv_gather_q8_wide_kernel` and `q8_pair_to_f16x2` (16 lines, only under `STRATA_EXPERIMENTAL_SM60`) | 20 lines | Template re-ported literally and instantiated single-token (`MULTI = false`); the SM60-only gather is excluded in the guard (sm_60/sm_70 build, compiled out of the Original's own ready-made engine, not part of an sm_120 or sm_86 program) |
| `qsa_attn` | The chunk kernel became `attn_chunk_body<KV_MODE, LANE_CELL, QUERY_SWIZZLE, REDUCE12>` with `reduce12_gfx906` / `reduce12_head_of_lane`; new alternate schedules and batch variants of the same arithmetic: `attn_chunk_kernel_pre75` (+ `shfl_x`, `warp_sum_x`, `warp_max_x`, `reduce12`, `head_of_lane`, `load_v1`), `attn_merge_v2_kernel` (+ `merge_max_block`, `merge_sum_block`), `attn_chunk_q8_v3_kernel`, the slot and row kernels | 197 lines | `attn_chunk_body` and its two helpers re-ported literally (66 lines), instantiated with the three flags off, which is the previous kernel's arithmetic; the 14 alternates are excluded in the guard, each with its reason |
| `keyless`, `cvec` | none (`cvec.cu` gained a host accessor, `cvec_tables`, not device code) | 0 | unchanged |

The 16 SM60 lines and the 131 lines of alternate schedules are named in `tests/literal_port.rs` (`KV_Q8_EXCLUDED`, `QSA_ATTN_EXCLUDED`) with the
reason. The lists are checked both ways: an entry that no longer exists in the Original fails, and so does a new, unlisted device function of the
Original. The Original itself checks the alternates bitwise against the reference schedule the port carries (`qsa_merge_daily_parity.cpp` for
`pre75` and `merge_v2`, `kv_steps_parity.cpp` for the multi-token appends); that is a statement about the Original, not something re-measured here.
The guard is now 8 tests: the six pairs, a self-test that a changed, removed or unlisted function and a stale exclusion are all caught, and one for
the function-name parser.

### Verification (no GPU, no nvcc)

* `cargo test -p leleka-experimental-ref` passes (`literal_port` 8 of 8, with the other golden and emulation tests), and Clippy `-D warnings` on the crate is clean.
  `check-local.sh --fast` no longer carries `literal_port` as debt. Results per platform: see "Test results" below.
* The `.cu` text is executed, not only compared: the thread-emulation harness (`oracle/run_emulated_kernels.sh`, g++ 13 and glibc in WSL
  Ubuntu) was run on the previous and on the re-synced sources. Every fixture value of `fwht`, `q4`, `q8` (INT8 K+V, streamed host copy, V-only, K8V4),
  `route`, `cvec` and the four attention scenarios (`m2`, `m3`, `m4`, `m4_mrope`) is bitwise identical between the two, as the entry-level reasoning above predicts
  (every new parameter is neutral at the entries). The streaming scenario's miss order and slot hashes differ from run to run, also between two runs of the same
  source (device-side atomics, item 3 of the open list); `kv_stream_resolver_copy_and_ring_match_the_model` checks invariants and passes on a fixture produced from the
  re-synced source. The committed `emulated_kernels.json` (made with another libm) is left as it was and still passes against the Rust references.
* Golden fixtures regenerated from the unmodified Original at `41cf05a0`: `kv_golden_separate.json`, `stream_plan_golden.json` and `cvec_golden.json` are byte-identical to the
  committed ones (the host code they extract did not change in a way their inputs can see). `kv_golden_fused.json` regenerates differently only because g++ contracts
  `x * id + 8.5f` differently from the clang that made the committed file; under g++ it is identical for the old and the new Original, so the committed file is kept.
  `remote_golden.json`: see open item 8.
* `cargo test -p leleka-cuda-driver --features cuda-driver experimental` passes, including `every_entry_signature_matches_its_cuda_source` (parameter kinds and
  `__launch_bounds__` of all 17 entries against the `.cu` text) and the two new pin tests below.

### Test results (2026-11-03, laptop, no GPU)

| Check | Windows | WSL Ubuntu 24.04 (g++ 13, glibc) |
| --- | --- | --- |
| `cargo test -p leleka-experimental-ref` | 63 unit + 25 integration pass (`literal_port` 8 of 8) | the same |
| `cargo clippy -p leleka-experimental-ref --all-targets --no-deps -- -D warnings` | clean | clean |
| `cargo test -p leleka-cuda-driver --features cuda-driver` | 431 passed, 0 failed, 74 ignored | 433 passed, 0 failed, 77 ignored (inside `check-local.sh --product`) |
| `cargo check --all-targets -p leleka-cuda-driver --features cuda-driver -p leleka-runtime` (compiles the Linux-gated `experimental_gpu`) | not applicable | pass |
| `scripts/check-local.sh --fast` | exit 0, only the two known-debt warnings (rustfmt of `leleka-model-format` / `leleka-experimental-ref`, Clippy of `leleka-model-format`) | not run |
| `scripts/check-local.sh --product` | not run (`cargo build --locked` of all default-members: pass) | in a private namespace: every step that touches these crates passes (fmt and Clippy hard gates, `leleka-runtime` 624 tests, cuda-driver 433); the two host-dependent deploy tests stay debt; two steps FAIL-ENV, the all-members `cargo build` and the CPU / iGPU / NPU crate tests, because the namespace has no network and `wgpu-hal` was not in the cargo registry cache |
| thread emulation of the `.cu` text (previous vs re-synced source) | not run (needs g++ and std::barrier) | bitwise identical, see above |

### Pins: the sealed PTX is older than four of the sources

The sealed PTX and `PINS[..].ptx_sha256` were left untouched. `PINS[..].source_sha256` is the digest of the `.cu` the PTX was built from; for `kv_q4`,
`kv_q8`, `kv_stream` and `qsa_attn` it now names the previous source. A stale PTX must not load, so `experimental::admit` has a third gate, `source_is_sealed`
(digest of the checked-in `.cu` equals the pin), and `PENDING_RESEAL` lists the four programs: they refuse to open with the typed `Unpinned` error (the
runtime reports "experimental PTX is not pinned") until they are resealed. The unit test `pending_reseal_lists_exactly_the_unsealed_sources` makes the list
exact in both directions, so a reseal that forgets to empty it, or a `.cu` edit without a reseal, turns the build red. No path to these programs exists
today anyway (`FORWARD_CONSUMER_WIRED` is false), so the gate costs nothing now. `docs/cuda-seal-plan-additions-experimental.json` carries the new `cu_pin` of
the four sources, so `compile_assets.py` builds exactly this text. `scripts/gpu-bringup/reseal_own.py` gained `--plan` (and refreshes the plan's `seal_sha256` /
`seal_length` when the entry has them) so that it can reseal these assets; its dry run was exercised here against the committed PTX (the four `source_sha256`
fields are patched, the PTX digests stay).

### To do on the server (nvcc 13.2.86, scripts/gpu-bringup)

PTX to reseal: `experimental_kv_q4` (`PINS[0]`), `experimental_kv_q8` (`PINS[1]`), `experimental_kv_stream` (`PINS[2]`), `experimental_qsa_attn` (`PINS[4]`).
`experimental_keyless` (`PINS[3]`) and `experimental_cvec` (`PINS[5]`) are unchanged and stay sealed. Group name `experimental`; the recipe is
`-ptx -O3 -arch=sm_120 -std=c++17`, precise math, from the plan.

1. `scripts/gpu-bringup/compile_assets.py --toolkit <pinned 13.2.86> --no-rope --group experimental --only experimental_kv_q4,experimental_kv_q8,experimental_kv_stream,experimental_qsa_attn --out DIR`
   (it verifies the `cu_pin`, every `.entry` name and the parameter counts; the entries and their ABI did not change).
2. `scripts/gpu-bringup/reseal_own.py --ptx-dir DIR --plan docs/cuda-seal-plan-additions-experimental.json experimental_kv_q4 experimental_kv_q8 experimental_kv_stream experimental_qsa_attn`
   (dry run), then again with `--write`: new PTX files, `PINS[0,1,2,4]` in `experimental.rs`, `seal_sha256` / `seal_length` in the plan.
3. Set `PENDING_RESEAL` in `crates/cuda-driver/src/experimental.rs` to `&[]`.
4. Rebuild the sm_86 companions and the generated table (`scripts/gpu-bringup/sm86_assets.py build`, `docs/sm86-assets.md`): `ptx-sm86/experimental_{kv_q4,kv_q8,kv_stream,qsa_attn}.ptx`,
   `ptx-sm86/MANIFEST.json`, `sm86_table.rs` (the table is keyed by the digest of the sealed sm_120 body, so the four old companions stop matching after step 2).
5. `cargo test -p leleka-cuda-driver --features cuda-driver experimental`, then on a GPU `-- --ignored experimental_gpu` (smoke group `new-pins`). No numerical claim
   exists for the new PTX until those run; the emulation above is of the `.cu` text.

### Open items added by the re-sync

7. The Original's multi-token appends (`kv_append_q4_steps`, `kv_append_q8_steps`, used by the verify and S26 paths) are in the ported kernel text but have no entry, no Rust
   facade and no launch test: the entries instantiate the single-token launch. Adding them means new entries in the sealed ABI, so it belongs with the next reseal and a consumer.
8. Host-side drift that `literal_port` cannot see (no `.cu`): `remote_experts.cpp` changed (the helper may be any visible ordinal except the primary `STRATA_PRIMARY_DEVICE`,
   `auto_size` slot admission against free memory, a `RemoteMeta` extension for the reduce path, Hadamard-folded experts). The Rust `remote_experts` reference and the generator
   `oracle/gen_remote_golden.sh` still describe the old selection (the generator's `awk` fragments no longer compile against the new file), so `remote_golden.json` is the old
   behaviour. K8V4 streaming (`--kv k8v4 --kv-resident`: `kKvHybrid` in the host code of `kv_stream.cu` and `layer.cpp`) exists in the Original and is still `NotStreamable` in
   `layout.rs` / `kv_stream.rs`. Neither is reachable (no consumer); both need a Rust reference change and new goldens, which is outside the kernel re-sync.
