# Experimental Strata modes: Rust port status (2026-10-14)

Branch `claude/port-experimental` (based on `claude/port-main`). Everything here is **experimental and off by
default**: `OptIn::default()` enables nothing, every closed program refuses to open without an enabled mode, and
every PTX pin is zero, so nothing reaches the driver until Root builds the PTX and freezes the digests.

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

1. None of the six `.cu` files has been compiled or run. Root: build PTX, freeze `experimental::PINS`, run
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
