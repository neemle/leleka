# Architecture tech debt (STRA-367)

Debt that a hexagonal step moved but did not remove. A line here names the file, the limit it misses, and what
removes it. The size and ratchet numbers themselves live in `architecture-baseline.json`; the overview is `hexagonal.md`.

Limits for new and changed code: function at most 30 lines, cyclomatic complexity at most 10, nesting at most 4,
line at most 120 columns, file at most 400 lines.

Crate names after S22: the sections below that say `leleka-runtime` describe code that now lives in `crates/engine-qwen35-cuda` (package
`leleka-engine-qwen35-cuda`); `leleka-runtime` is a one-line facade. The sections keep the wording they had when they were written, paths such as
`backend/` and `settings/` are relative to the new crate, and the ratchet keys read `...:leleka-engine-qwen35-cuda`. The layers, the ports and the
numbers after S22 are on `docs/architecture/hexagonal.md`; the S19 to S22 section below says what the engine recut moved and what it left.

## Debt register of the architecture rework (owner request 2026-11-13)

The three debts the rework still carried, each with the state it was left in. Numbers are from `scripts/check-architecture.py`.

### (a) Pure layer using OS crates: 2 violations -> 0 (done)

`leleka-memory` (L1) depended on `libc` and `windows-sys`. It now owns the ports and no OS crate: `lock::PageLocking`
(`mmap`/`mlock`/`mincore`/`madvise`/`munmap`/`setrlimit` over plain integer addresses, `SharedPageLocking` = `Arc<dyn PageLocking>`),
`ProcSource::trim_working_set` (Windows working-set trim, default `false`) and the pure `winproc` text formatters; `FdMapping` keeps the
bounds checks and lock bookkeeping, now safe Rust. The adapter is the new L3 crate `crates/memory-os` (`leleka-memory-os`): `LinuxPageLocking`,
`WindowsProc` (Win32 facts as `/proc` text), `heap` (glibc `mallinfo2`/`malloc_trim`, moved verbatim with its `LELEKA_MEMORY_NO_TRIM` read),
`HostProc` (the real host of this platform) and `real_governor(cfg)`, which the engine's `memory_governor::install` calls instead of
`Governor::real` (removed: it had no page-locking adapter). `Governor::with_page_locking` is the composition point; without an adapter the archive
guard reports `NotAttempted` exactly as a failed `mmap` does. `telemetry::start` takes the host as its third argument. The sparse-archive test and the
`swap_ab` example moved to `memory-os` with the code they exercise. Behaviour is unchanged: same calls, same order, same messages (the `mlock: ...`
text is built from the same `io::Error`); the page-locking calls are per archive guard and heal tick, not per token. `leleka-memory` is edge-free of `unsafe`
(`lock` no longer opts in) and runs under Miri in full. Gate: `forbidden-dep` entries gone from `architecture-baseline.json`; `leleka-memory-os` is in
`ci-coverage.json` and the product test and Clippy lists.

### (c) Files left by the mechanical splits (headers 1,111 -> 0, glob imports 1,465 -> 961)

Start of the pass (main `fc79029eb`): 1,111 `.rs` files whose header said "Moved out of the parent module by STRA-338: fn a, fn b ..." and 1,465 files
carrying the pair `#[allow(unused_imports)] use super::*;` (3,576 `#[allow(unused_imports)]` in all, the other 2,100 or so on the `pub use child::name;`
re-exports that keep the old paths). The names of the split files already say what they hold (`mechanical_names` is 0), the headers and the glob
imports were the debt.

What the pass did, by `scripts/dev/explicit_imports.py` (with `scripts/dev/rust_modtree.py`, an offline refactoring aid, Python as allowed for tooling):

* **Header.** Every "Moved out of the parent module" header is replaced by two `//!` lines generated from what the file defines (`Methods of T:
  a, b, c`, `Implements Trait for T`, `Functions: ...`, `Defines ...`, `Groups the submodules ...`), or, when a person had written a sentence under
  the generated list, by that sentence. `tests.rs` files say "Unit tests of `parent`". The lines say what the file holds and that it was split for the
  size limit; they do not say why the code is a separate responsibility, which only an author can write (see "What is left").
* **Glob import.** `#[allow(unused_imports)] use super::*;` becomes `use super::{A, B, ...};` with exactly the names the file uses: the tool reads the
  module tree (`mod x;`, `#[path]`, `pub use x::*;` chains, `extern` blocks, item-defining macro calls, traits imported for method calls and `as _`
  imports), takes the identifiers of the file (and of the glob children below it, and of the `macro_rules!` bodies above it), imports the candidates, compiles
  `cargo check --lib --bins` and `--tests` (all features where the crate has features) and removes every name the compiler reports unused. A name used
  only by `#[cfg(test)]` code gets a `#[cfg(test)] use`; a name used only with some cargo features stays under a narrow `#[allow(unused_imports)]` with a
  comment. A compile error reverts the file and every ancestor that still holds a glob, and the pass repeats until the crate compiles.
* **Safety.** No logic, signature or numeric code is touched: the diff of every file is the header and the `use` lines. The crates were checked with
  `cargo check --all-targets` and the tests of each crate ran; the two-binary identity run (2057 of 2057 logprob rows and 1036 of 1036 draft lines bitwise identical, at 1 and at 15 CPU workers) is in `docs/experiments/step-ledger.md`.

| Crate | "Moved out" headers | `#[allow(unused_imports)] use super::*;` files | What stays a glob |
|---|---|---|---|
| `cuda-driver` | 471 -> 0 | 564 -> 564 | all: the compile-and-prune loop reached a state it could not close (glob sources the tool cannot trace, `macro_rules!` and item-defining macro calls, 172 files under cfg-gated names, 17 under platform cfg); two attempts with the failing top-level modules excluded were interrupted by the laptop GPU stretch, so the crate got the doc headers only; second pass: 571 -> 3 production globs, see below |
| `engine-qwen35-cuda` | 343 -> 0 | 407 -> 236 | 127 platform cfg, 105 under cfg-gated names; `open_phase_steps.rs` (was `open_parts.rs`) stays a glob on purpose (it is at the 400-line limit and the explicit list would put it over) |
| `leleka-control-plane` | 66 -> 0 | 113 -> 22 | 5 platform cfg, 17 under cfg-gated names (the `responses` and `messages` trees) |
| `leleka-model-format` | 54 -> 0 | 77 -> 10 | platform cfg (`bulk_read`, `gguf_resident`, `kar`) |
| `leleka-native-cpu-expert` | 58 -> 0 | 62 -> 34 | 10 behind an `extern "C"` glob chain, the rest macro-defined names |
| `leleka-engine-core`, `leleka-engine-host`, `leleka-gateway-text`, `leleka-memory`, `leleka-cuda-model`, `leleka-tokenizer`, `leleka-backend-api`, `leleka-context`, `leleka-serving-policy`, `leleka-obs`, `leleka-runtime-client`, `leleka-harmony`, `leleka-gateway-domain`, `leleka-npu-service`, `leleka-experimental-ref`, `leleka-deploy`, `leleka-libc-shim` | 114 -> 0 | 158 -> 14 | `leleka-context` 1, `leleka-experimental-ref` 5, `leleka-runtime-client` 8 |
| `leleka-cpu-sys` | 4 -> 0 | 16 -> 13 | opaque glob chain, cfg-gated names |
| `gptoss`, `igpu`, `gguf`, `gptoss-npu`, `openvino`, `cpu-worker`, `cpu-kernels`, `gpu-npu-worker`, `gptoss-igpu` | none | 74 -> 74 | not touched: the CPU/iGPU/NPU runtime is another stream's code and has no "Moved out" header; the tool works on them unchanged |

Left as a glob, and why (counts above): a module under a `cfg(windows)`, `cfg(target_os = ...)` or `not(...)` platform attribute (the tool compiles on
Linux only, so it cannot prove the explicit list there: 5 to 20 files a crate); a module whose parent chain declares names under a `cfg` attribute (an
explicit import would need the same `cfg`); a glob that comes from a crate outside the module tree (`use libc::*` style, `opaque`). Next step for
each: one author-side pass per crate, adding the cfg on the import or a platform-aware compile (a Windows `cargo check` for the crates that build there:
`leleka-deploy`, `leleka-control-plane`, `leleka-model-format`); estimate one to two days for `cuda-driver` (group by top-level module, bisect the failing group), an hour for each other crate.

#### Second pass: the low-level crates (owner order 2026-11-14, branch `claude/arch-names-low`)

The owner ordered the rework finished for the crates below the engine: the files with `#[allow(unused_imports)] use super::*;`, the names left by the
mechanical splits, and the cheap ratchets. Counts are production code, from `scripts/check-architecture.py`; the other agent's crates
(`engine-*`, `leleka-runtime`, `runtime-client`, `control-plane`, `desktop-core`, `deploy`, `gateway-*`) are not in these tables.

| Ratchet, all low-level crates together | before | after |
|---|---|---|
| `glob-super-import` | 674 | 3 |
| `allow-unused-imports` | 1,097 | 552 (the rest are `pub use` re-exports and names of other cargo feature sets) |
| `env-read` | 122 | 28 (five crates now have one reader each, see below) |

| Crate | `glob-super-import` | `allow-unused-imports` |
|---|---|---|
| `cuda-driver` | 571 -> 3 | 863 -> 410 |
| `native-cpu-expert` | 15 -> 0 | 89 -> 75 |
| `model-format` | 16 -> 0 | 32 -> 22 |
| `cpu-sys` | 13 -> 0 | 48 -> 35 |
| `igpu` | 18 -> 0 | 20 -> 2 |
| `gptoss` | 17 -> 0 | 16 -> 0 |
| `gptoss-npu`, `gptoss-igpu`, `openvino`, `gguf`, `cpu-kernels`, `gpu-npu-worker` | 24 -> 0 | 36 -> 0 |
| `cpu-worker`, `tokenizer`, `leleka-memory` | 3 -> 0 | 0 |

**Imports.** `scripts/dev/explicit_imports_lowlevel.py` (with `rust_modtree_lowlevel.py`; the other branch grew `explicit_imports.py` and `rust_modtree.py` in parallel, and the two cfg models were not merged: use the `_lowlevel` pair for `cuda-driver` and the crates below it) now converges on `cuda-driver`. What it learned, each from a failure of the first pass:

* *Names behind a cfg.* A name that exists only under a `cfg` (the `cuda-driver` feature gate of the root exports) is imported without an attribute when the
  module itself sits under the same gate, and with `#[cfg(<the declaration's cfg>)] use super::..;` otherwise. It no longer treats every CamelCase or
  CONSTANT import as a possible trait: it follows the `use` path to the definition (the 172 "cfg-gated names" files were mostly this).
* *Module paths.* Children declared by `#[path]` are ordered by module depth, not directory depth; a name reached through a glob chain (`pub use x::*` in a
  `#[path]` module) resolves; a file declared by several parents is left alone; `include!`d files count as part of the includer (the four `ffi` files);
  `std::arch` intrinsics (`_mm256_*`, `_CMP_*`) come through the glob of the parent and are imported by name; `static mut NAME` in an `extern` block is a name.
* *Test builds.* The cause of the old non-convergence: `cargo check --tests` also builds the library for the integration tests and prints a warning
  that two units share only once, so a name that only the unit tests use looked unused and was removed. The prune now takes "unused" from the build without
  `cfg(test)` and keeps a name as `#[cfg(test)] use` when the test items of the file mention it (a trait is kept for the test build to judge).
* *Gates.* The tool waits while `.git/laptop-gpu-wanted.flag` or `laptop-gpu-run.lock` exist (the laptop is the GPU test machine too) and while Windows has
  less than 2.5 GB free (at most two minutes per build). `--prune` re-runs on an expanded crate; `ONLY` and `EXCLUDE` select top-level modules;
  `BASE_CONFIG="--features cuda-driver"` is the smallest feature set that builds, where names used only by other feature sets get a narrow
  `#[allow(unused_imports)]` with a comment.

Left, with the next step:

| Item | Why | Next step |
|---|---|---|
| `cuda-driver/src/root_exports.rs` (glob) | it re-exports `serving_context` (a module of `leleka-cuda-model` and a function of the same name); an explicit import clashes | re-export the function by its full path and name the module import differently in `lib.rs` |
| `cuda-driver/src/mtp_original_full_head_dispatch.rs` (glob) | declared as a module by three parents (`mtp_original_full_forward`, `mtp_original_prefill`, `mtp_original_scalar_prefill`), so its names differ per parent | one parent declares it; the others `use` it |
| `cuda-driver/src/mmq_original_group/copy_ring_layer.rs` (glob) | exactly 400 lines; the explicit list would put it at 403 | move its free functions (`format_index`, the projection handles) to a file of their own, then expand |
| 410 `allow(unused_imports)` in `cuda-driver`, 75 in `native-cpu-expert`, 35 in `cpu-sys`, 22 in `model-format` | `pub use` re-exports of the split files (the old paths), a few names of other cargo feature sets, `c_reference` | the re-exports stay while other crates and tests use the old paths; replace them one module at a time by the real path |
| `cuda-driver` in the default feature set | does not compile at the base commit either (`root_exports.rs` re-exports `original_verify::sm120::set_overrides` without the feature gate); the product builds with `--features cuda-driver`, which was checked, with `sm86` and with all features | put the missing `#[cfg]` on that line |
| the Windows-only code (9 platform-cfg files of `cuda-driver`) | the tool compiles on Linux; their unused names were kept under a narrow allow | a native Windows `cargo check -p leleka-cuda-driver --features cuda-driver` and a prune on it |
| `crates/libc-shim` | Windows only, nothing to expand | none |

**Names.** 61 modules were renamed with `git mv` (the file, its directory, the `mod` line and the `#[path]` of its parent, the paths that name it, the doc
comment), by `scripts/dev/rename_module_map.py` and a mapping written by hand from what each file holds. Examples: `leleka-memory`
`governor/governor_methods/governor_admit_and_relieve.rs` -> `governor/operations/admission.rs` (with `setup`, `status_report`, `archive_guard`,
`archive_residency_tick`); `cuda-driver` `api/enabled.rs` and five more `enabled.rs` -> `driver_backed.rs`; the `*_methods.rs` files of `cuda-driver` ->
`*_lifecycle.rs`, `*_operations.rs` (a group of files that implement one type) or `window_launches.rs`; `native_parity/state.rs` -> `parity_session.rs`;
`original_expert_stager/shared.rs` -> `stager_workers.rs`; `tokenizer/.../tokenizer_error_display_error.rs` -> `error_messages.rs`;
`model-format/.../kar_error_display_error.rs` -> `inspection.rs`; `native-cpu-expert/src/rust_ggml_extra.rs` -> `rust_ggml_iq1_ternary_fp4.rs`. Every renamed
file has a doc comment that says what it holds and why it is a file of its own. Left on purpose:

* the 55 `*_and_*.rs` names (33 in `cuda-driver`, 7 in `cpu-sys`, 7 in `igpu`, the rest elsewhere): each names the two things the file holds and its doc
  line says so; a single word would need a split, which is a design change (next step with the owner of each crate);
* `cuda-model/src/mmq_original_prefill_misc.rs`: named after the CUDA source `mmq_original_prefill_misc.cu` and its PTX, which the sm86 table and the oracle script quote;
* `cuda-driver/src/qsa_resident_transfer/enabled.rs`: its parent also declares an inline `mod enabled` for the build without the feature, so only the pair can be renamed together;
* the `*_types.rs` and `*_drop.rs` files (a file of one type's definitions, a file of one `Drop`): the name says what is in it;
* test files named by the sentence of their test.

**Cheap ratchets.** `env-read`: `cuda-driver` (67 -> 2), `native-cpu-expert` (19 -> 2), `cuda-model` (5 -> 2), `gptoss` (6 -> 1) and `model-format` (5 -> 1) read
the environment only in their new `settings.rs` (`settings::var`, `settings::var_os`: `#[inline]` pass-throughs; `scripts/dev/funnel_env_reads.py`). The reads, their
parsing and the `OnceLock` switches are where they were; the step to a parsed `Settings` value is the one listed in (b). `instant-now`, `process-global`
and `dyn-trait` did not move: the `Instant::now()` calls of these crates are stall and profile spans in the launch paths and the expert pool, which
this order said not to touch; they need a clock parameter that is designed once for the pool and the driver.

**Identity.** Renames, imports and the settings funnel do not change generated code. The checks are `cargo check --all-targets` of the touched crates (the
driver with `--features cuda-driver`, with `sm86` and with all features), their tests, and the unchanged public paths. No GPU identity job was queued (the
server is busy with the owner's service); the laptop two-binary identity gate (base `23bdbb308`, new = main after both refactor branches) is the check
for the end state.

### (b) Source ratchets: measured, classified, not moved in this pass

The numbers did not fall in this pass (the only change is the code that moved from `leleka-memory` to `leleka-memory-os`: XX
of the `heap` module, counted there now). What the census shows (production code of `src/`, counts of `architecture-baseline.json`):

| Pattern (total) | What it is made of | Next step | Estimate |
|---|---|---|---|
| `process-global` 265 | about 42 are the switch idiom `static ON: OnceLock<bool>` read from one environment variable (`cuda-driver` 25, `native-cpu-expert`, `libc-shim`, `cuda-model`, `model-format`), the rest are lazily built tables and caches (`OnceLock<Vec<f32>>`, regex, parse tables), the settings capture (`settings::process()`), and a few real singletons (`Governor::global()`, `Inventory`, the serve loop `INSTANCE`/`RECONFIGURING`, the load-time lap printer) | one `EnvSwitch` type (name, rule `fn(Option<&OsStr>) -> bool`, `OnceLock<bool>` inside, `get()`) in `leleka-cuda-model` for the switches; keep the tables (they are pure caches); the singletons need the injection of S13/S14 (a settings handle and a clock through the engine stack) | EnvSwitch: one day for about 25 sites plus an identity run, because several (`up8`, `fused_commit`, `commit_sync_forced`, `daily_mtp`) sit on the decode path that this pass must not touch; singletons: the S13/S14 follow-up, several days |
| `env-read` 200 | `cuda-driver` 67 (25 switch idiom, the rest option parsers such as `OriginalStagerOptions`), `deploy` 41 (CLI and child environment on purpose), `native-cpu-expert` 19, `leleka-control-plane` 19, `leleka-engine-host` 15 | per crate a `settings` module that is the only reader (the engine has one: `EnvSource`, `ProcessEnv`, `MapEnv`); `deploy` sets the child's environment, which stays | one day per crate; `cuda-driver` waits for the `EnvSwitch` type and for a settings crate below the driver (S13 follow-up) |
| `instant-now` 188 | `deploy` 28, `native-cpu-expert` 27 (per-window and per-miss timers of the CPU expert pool), `cuda-driver` 25 (stall and profile spans), `leleka-control-plane` 22, `engine-qwen35-cuda` 16, `gptoss-npu` 12 | `leleka_obs::time::Clock` (generic, `SystemClock` by default) for the coarse points (deploy, control, desktop-core: one reading per request or probe); the timers inside the decode loop and the pool stay on `Instant` until a clock parameter is designed, because each is one reading per kernel or miss | half a day for `deploy` + `strata-*`; the pool and driver timers are a design decision |
| `path-include` 234 | `cuda-driver` 118 and `engine-qwen35-cuda` 100 are `#[path = "dir/file.rs"] mod x;` declarations of the files the splits made, `model-format` 12 | declare the children through the directory layout (`mod x;` with the file at `parent/x.rs`) and drop the attribute; `git mv` per module; mechanical but it renames paths that the ledger and the identity scripts quote | one day with `rustsplit`'s layout rule; no behaviour change |
| `dyn-trait` 207 | `engine-qwen35-cuda` 53, `cuda-driver` 45, `engine-core` 18, `deploy` 17, `leleka-memory` 17 (the `&dyn ProcSource` of the host reads, the `SharedPageLocking`), `leleka-control-plane` 11 | request-level and start-up composition only (the policy); the `&dyn ProcSource` parameters of `leleka-memory` can become generics (two were changed in this pass: `HostFacts::probe`, `Census::take`, `HostSample::take`) | half a day for `leleka-memory`; the rest are the carve-outs listed in `hexagonal.md` |

No source ratchet was raised. `leleka-memory`: `dyn-trait` 17 -> 12 (`HostFacts::probe` and its cgroup helpers, `Census::take` and `HostSample::take` are generic over
`ProcSource` now), `env-read` 3 -> 2 and `process-global` 10 -> 8 (the trim switch and its cache moved to `leleka-memory-os`, which counts `env-read` 1 and `process-global` 2).

### (c2) Second pass over the engine, gateway and deploy side (owner order 2026-11-14, branch `claude/arch-names-high`)

**Tools** (`scripts/dev/`, offline aids, Python allowed): `explicit_imports.py` now (1) reads the crate-wide gate `cfg(all(any(target_os = "linux",
target_os = "windows"), target_arch = "x86_64"))` as always true (it made 127 engine files look platform-specific and blocked most of the 105
"cfg-gated names" files), (2) also expands the bare `use super::*;` that has no `#[allow(unused_imports)]` above it (what `deploy` and part of the
engine carry), and (3) carries the `cfg` of a name declared in the parent onto the import (`#[cfg(feature = "preview-path")] use super::{..};`), so a file
that needs a feature-gated name no longer stays a glob. `rename_module.py` renames a module file to what it holds (`git mv`, the `mod` line, the
`#[path]` string, the path uses in the parent's subtree; `--any-ident` and `--crate-wide` for a name that is imported in lists). `set_header.py` replaces
the generated doc block by the real sentence. `wsl-cargo.sh` limits `CARGO_BUILD_JOBS` (default 4).

**Numbers** (`architecture-baseline.json`, before -> after this pass): `glob-super-import` engine 328 -> 70, `leleka-deploy` 79 -> 15,
`leleka-control-plane` 37 -> 9, `leleka-engine-host` 16 -> 0 (its `leleka-inference` binary has its own crate root: `ROOT_FILE=src/bin/leleka-inference/main.rs`),
`leleka-gateway-domain` 2 -> 0; `allow-unused-imports` engine 396 -> 224, `leleka-control-plane` 63 -> 48; `env-read` `leleka-control-plane` 19 -> 14 (the run
configuration reads `STRATA_*` only in `config/process_env.rs`), `leleka-engine-host` 15 -> 13 (one `node_credential`). The two engine files that sit at the
400-line limit (`cache_profile_fill/profile_build.rs`, `original_serve_stack_methods/open_phase_steps.rs`) stay globs on purpose. Checks: `cargo check
--workspace --all-targets` clean, tests of `leleka-deploy`, `leleka-control-plane`, `leleka-engine-host`, `leleka-gateway-domain`, `leleka-engine-core`,
`leleka-context`, `leleka-experimental-ref`, `leleka-engine-qwen35-cuda`: 1759 passed, 2 failed (the two known `mtp::backing` NTFS tests, red on base too).
The tool also had two defects that this pass fixed and that explain why the first pass stopped at 236 files: a file given back its glob was not
rewritten (the explicit list stayed on disk and kept failing), and a test-only import was never pruned.

**Names.** Files that said "part of a function" (`*_parts.rs`, `*_inner.rs`, `*_support.rs`, `*_glue.rs`, `shared.rs`, `preview_common.rs`, `stream_parts.rs`,
`chunk_modules.rs`, `*_display_error.rs`, truncated test names) are renamed to the responsibility, with a doc comment that says what the file is and why it is
separate (the generated "split for the size limit" line is gone from them): `tile_parts` -> `prefill_tiles_and_windows`, `reconfigure_parts` ->
`reconfigure_command`, `open_parts` -> `slot_sizing_and_open_retry` / `open_phase_steps`, `decode_parts` -> `decode_phase_steps`, `assemble_parts` ->
`assembly_steps`, `finish_parts` / `commit_parts` / `verify_parts` -> `finish_round_steps` / `commit_round_steps` / `verify_round_steps`, `stream_parts` ->
`kar_shard_plan`, `intake/parts.rs` -> `intake_stages.rs`, `original_serve_engine_original_spec_engine` -> `spec_engine_for_serve_engine`, and the others in
`git log --follow`. Left as they are, on purpose: the `*_sdet.rs` and `tests/*_sdet.rs` names (the established name of the deterministic test targets that
CI and the docs call by name), `qwen4exp_*` (the model family name, shared with `model-format`), the `*_methods` group modules (they say what they group;
their doc comment now says by which phase), `ConversationManager` (a domain type of `engine-core`; renaming it is an API change of its own).

**Left, with the next step.**

| What | Why it stays | Next step |
|---|---|---|
| globs in the engine that the compile-guided loop gave back (about 100 files: GPU-proof and `cfg(test)` names such as `BindingIdentity::test_identity`, `super::session` of the proof modules) and 9 behind mixed cfg | the tool imports a name once; a name that exists only under an inner cfg of the file needs the cfg on that name | read the compiler's "consider importing" help instead of the module tree for these files, or move the proofs to their own `tests/` crate |
| globs in files under a platform cfg (engine 12, `deploy` 12, `leleka-control-plane` 6) | the tool compiles on Linux only | a Windows `cargo check` pass for `leleka-deploy` and `leleka-control-plane`; for the engine files (`mtp::backing`, `kar_ple`) edit by hand with the cfg on the import |
| `Governor::global()` and `serving_cells()` (engine `process-global` 59) | the S13/S14 injection: a governor handle and the context bound through the engine stack | the S13/S14 step in (d); not a cheap change |
| `Instant::now()` in `leleka-control-plane` (22), `desktop-core` (14), `deploy` (28) | the gateway `Clock` port is tokio's `Instant`, the views and the engine use `std::time::Instant`; most sites are deadlines of `tokio::time` | one `Clock` per crate with the instant type of its runtime; half a day per crate with the time-paused tests |
| env reads of `deploy` (41), `desktop-core` (evaluation and seal-exec hooks), the one-line reads of `leleka-control-plane` | the CLI and the child environment are the product; the others are test hooks | per-crate `settings` module that is the only reader |
| `path-include` (engine 100, `desktop-core` 2) | not in the owner's list for this pass | `mod x;` through the directory layout with `git mv`, one directory at a time |
| generated doc headers (`Methods of ...`, `Functions: ...`) in about 430 files of these crates | the sentence on why the file is separate needs the author's knowledge | by directory, together with the next feature that touches it |

### (c3) Stage 10 for the low-level crates (owner order 2026-11-14, branches `claude/debt-low` and `claude/debt-hot-low`)

The order: every ratchet of `architecture-baseline.json` goes to zero in the code, or to a named entry of the `exceptions` list of `architecture.json`
(crate, file, ratchet, reason; the gate reads it, an entry that excuses nothing or has no reason is an error). Numbers are production code of the
low-level crates (`cuda-driver`, `cuda-model`, `model-format`, `native-cpu-expert`, `leleka-memory`, `memory-os`, `libc-shim`, `cpu-sys`, the gpt-oss
workers and the small libraries), before -> after, from `scripts/check-architecture.py`. After the pass **no low-level crate has a number left in the
baseline**; what stays is the exceptions list (151 entries for these crates).

| Ratchet | Before | After | Exceptions | How |
|---|---|---|---|---|
| `allow-unused-imports` | 552 | 0 | 0 | `scripts/dev/prune_unused_imports.py` strips the allow, compiles with one job per feature set (`cuda-driver`, `sm86`, all features), deletes the imports the compiler reports in every compilation unit and puts `#[cfg(test)]` on the ones only the library's unit tests use. Most of the 410 `cuda-driver` allows sat on `pub use` re-exports that needed no allow at all |
| `glob-super-import` | 3 | 0 | 0 | `root_exports.rs` names its paths; `head_dispatch` was compiled twice (declared by two parents with `#[path]`, so its glob meant two things): it is the one module `native_head_dispatch.rs` now; `copy_ring_layer.rs` (400 lines) is split into `copy_ring_layer` (execution) and `copy_ring_projection` (projection launches, status words) with explicit imports |
| `path-include` | 132 | 0 | 0 | `scripts/dev/path_to_layout.py` walks the module tree (a file loaded by `#[path]` resolves its children next to itself, a default file in a directory of its name), moves each module file to `<parent>/<name>.rs` with `git mv`, drops the attribute and rewrites `include_*!` and the paths that scripts quote (`scripts/dev/update_path_refs.py`). 502 files moved (`cuda-driver` 472, `model-format` 27, `native-cpu-expert` 3); module paths did not change. The gate treats `#[cfg(test)] #[path = "../tests/x.rs"] mod x;` as test code |
| `env-read` | 30 | 0 | 19 | one reader per crate: typed `settings.rs` in `cpu-worker`, `tokenizer`, `gptoss-npu`, `gpu-npu-worker`, `igpu`, `leleka-memory`, `gptoss`, `model-format` (functions named after the variable, returning parsed values); `obs` parses `LELEKA_LOG*` in `level.rs`; `cuda-model` has `env_switch::EnvSwitch` (variable name, typed rule, answer cached on the first read), and the 26 on/off switches of `cuda-driver` are entries of its `settings.rs` catalogue. Exceptions: those readers, `cpu-kernels` (parses the ISA request), `libc-shim` and `memory-os` (platform adapters), the `npu-worker` and `native-parity-bench` roots. `cuda-driver` and `native-cpu-expert` keep a pass-through `var`/`var_os` for the option parsers (stager, stream-all, chain flags, sm120 switches, the pool's `STRATA_*`): their typed `Settings` value is the one open item of this ratchet |
| `dyn-trait` | 97 | 0 | 38 | callbacks and probes became generics (`&mut (impl FnMut(..) + ?Sized)`, `&(impl ProcSource + ?Sized)`, `&(impl ArenaMap + ?Sized)`, `&mut (impl Write + ?Sized)`); what stays is a port boundary (`MemoryPressure`, `ProcSource`, `PageLocking`, `ModelBytes`, `PageSource`, `PrefillAccelerator`, `LayerCache`, the GPU probe closure, the GEMM provider and the arena views of the verifier and the copy ring), a trait method that must be dyn-compatible, `Box<dyn Error>` of a library boundary, or the type-erased job of the worker pool |
| `instant-now` | 106 | 0 | 48 | the clock adapter (`obs/time/clock.rs`) and measurement timers (stage laps and wall times printed in the workers' timing lines, load reports, the driver's launch-path spans and the CPU expert pool's phase timers); each carries a comment that says so. `leleka-memory` reads `SystemClock`. Replacing a timer by the `Clock` port would add a field or a generic to every launch owner and pool |
| `process-global` | 173 | 0 | 46 | `cuda-driver`: 96 -> 18 files left (the switches moved to `EnvSwitch`; what stays are parsed operator settings, probe and proof memos, the VRAM ledger); immutable tables (regex, half table), the process-wide logger, the process singletons the S13/S14 injection is for (`Governor::global()`, `Inventory`, the serving context, the verify stamps) |

**Names.** 52 modules called after two things (`*_and_*`) are named after their responsibility, with the `*_and_*` names of test sentences left on purpose
(5): `cpu-sys` `avx2_and_avxvnni` -> `x86_dot_kernels`, `igpu` `error_and_kind` -> `gpu_error`, `cuda-driver` `projection_grids_and_bounds` ->
`projection_geometry`, `matrix_vector_buffers_and_shape` -> `matrix_vector_planning`, `original_expert_cache_open_and_slots` -> `original_expert_cache_slots`,
`gptoss` `state_and_cache` -> `decode_state`, `openvino` `compile_and_infer` -> `inference_runtime` (the full list is in the commit). **Docs.** The 604 generated
headers of these crates (`Methods of ...`, `Functions: ...`, `Split out of ...`) are real descriptions (what the file holds and why it is a file of its own);
the agents that wrote them reported about 80 files whose name does not match their content (for example `cuda-driver` `bringup_trace_enabled.rs` holds the
driver bring-up core, `qsa_prompt_kv_drop.rs` the `QsaPromptStage` owner): those renames are the next naming pass.

**Verification.** `cargo check --workspace --all-targets` is clean after the pass; `cuda-driver` also with `sm86`. Tests (`cargo test`, slim profile, GPU modules
skipped): `cuda-model`, `obs`, `leleka-memory`, `tokenizer`, `model-format`, `gptoss`, `cpu-worker`, `igpu`, `memory-os`, `experimental-ref`, `npu-service` green except the three known
`qwen_artifact_binding` tests of `model-format` (NTFS). **Identity.** Imports, moves, renames, doc headers, the settings readers and the exceptions do not change generated
code. The commits that touch the driver wrappers and the CPU expert pool (EnvSwitch in 26 decode and prefill switches, the `ArenaMap`/`Write` generics, the single
`head_dispatch`, the `copy_ring_layer` split, the timer comments) are on `claude/debt-hot-low`, which stays out of `main` until the two-binary identity gate has passed
on them (`scripts/laptop/identity-gate.sh`; not run: it needs the memory the containers hold).

Crates: `leleka-control-plane`, `leleka-engine-host`, `leleka-deploy`, `leleka-gateway-domain`, `leleka-gateway-text`, `leleka-backend-api`, `leleka-runtime-client`, `leleka-npu-service`. Numbers are from `scripts/check-architecture.py`; a site that must stay is a named entry of `exceptions` in `architecture.json` (crate, file, ratchet, reason), not a baseline number.

| Ratchet | before | after (outside the exceptions) |
|---|---|---|
| `glob-super-import` | `deploy` 15, `control` 9 | 0 |
| `allow-unused-imports` | `control` 48, `desktop-core` 9, 4 small crates 9 | 0 |
| `env-read` | `deploy` 41, `control` 14, `desktop-core` 13, `gateway-text` 2, `npu-service` 1 | 3 (`control`, hot files, see below); each crate has one reader module |
| `dyn-trait` | `deploy` 17, `control` 11, `gateway-domain` 2, `desktop-core` 2, `backend-api` 1 | 0 |
| `path-include` | `desktop-core` 2 | 0 (`evaluation_measurement` is a module of the library; both binaries use it) |
| `instant-now` | `deploy` 28, `control` 22, `desktop-core` 14, `npu-service` 5, `backend-api` 2 | `control` 15 and `desktop-core` 4 in hot files, see below; the rest 0 |
| `process-global` | `control` 8, `gateway-text` 4, `gateway-domain` 2 | 2 (`control`, hot files) |

**One reader per crate.** `env_settings.rs` in `leleka-control-plane`, `leleka-engine-host`, `leleka-deploy`, `leleka-gateway-text` and `leleka-npu-service` is the only file that calls `std::env::var`; the other modules ask for a typed value (`env_settings::number::<u64>("STRATA_QUEUE_TIMEOUT_S")`, `supervisor_status_file()`, `hub_token()`, `stage_trace()`, `home_dir()`, `hf_token_set()`). The reads stay live, so the order of the checks and the messages of the run configuration are as before. `leleka-deploy` passes its `LELEKA_*` lookup around as `EnvLookup = fn(&str) -> Option<String>` (a function pointer, no `dyn`), the tests pass `env_settings::nothing` or a non-capturing closure.

**Clock.** `leleka-deploy`: the supervisor owns an `AnyClock` (a manual one in tests) and the command flows read `SystemClock` of `leleka-obs`. `leleka-control-plane`: the MCP hub and servers and the hardware series hold an `AnyClock`; `model/file_download.rs` uses the gateway `SystemClock`. `leleka-engine-host`: the node's inventory cache holds an `AnyClock`, the asynchronous deadlines read `clock::RuntimeClock` (tokio's clock, which `tokio::time::pause` controls). Exceptions: the two adapters and the manual clock fixture, the node subscription's freshness stamps, the NPU profile laps and the scripted engine's pacing.

**Exceptions (reasons in `architecture.json`).** `dyn-trait`: the five `Shared*` ports of `leleka-control-plane` and `AppState`'s codec (composition), `SharedCodec`, the error source chain, the per-request token-bytes closure, the two tonic streaming types of `desktop-core`, the scripted engine's responder. `process-global`: the compiled pinned chat template, the schema validity cache, the request metrics registry, the gpt-oss prompt date set at start-up, the stage-trace table.

**Names and docs.** About 150 generated doc headers (`Methods of ...`, `Functions: ...`, `Unit tests of this module (split out ...)`) are real sentences that say what the file holds and why it is separate. 60 modules were renamed by what they hold with `scripts/dev/rename_module.py` (`worker/generation_result.rs` -> `worker_entry.rs`, `model/fetch_one.rs` -> `file_download.rs`, `mtp_fetch/mtime_ns.rs` -> `command_line.rs`, `server_api/slots.rs` -> `status_routes.rs`, `desktop-core` `gateway/secret.rs` -> `pool_gateway.rs`, ...). `*_methods` group modules and `ConversationManager` are in `engine-core`/the engine, not in these crates.

**Left, with the next step.**

| What | Why | Next step |
|---|---|---|
| hot-path sites (`env-read` 3, `instant-now` 15 + 4, `process-global` 2 in `control`/`desktop-core`) | admission, streaming and the gRPC client are held back until the two-binary identity run | branch `claude/debt-hot-control` |
| Windows-only files (`key_init/windows.rs`, `facts/windows.rs`, `winfront/*`, `winservice/*`) | edited by hand (names read from the code); no Windows `cargo check` could run because `leleka-memory` and `leleka-model-format` do not compile for Windows at this commit (`governor/operations.rs`, `qwen4exp_*`: unresolved imports under `cfg(windows)`) | a Windows `cargo check -p leleka-deploy -p leleka-control-plane` once those two crates compile there |
| deploy end-to-end tests `dry_run_*` and `reconfigure_flow::*` | need free VRAM and a quiet GPU (host checks read `nvidia-smi`); they fail on the busy laptop with "GPU memory: ... free but the engine needs ..." | run on the 5090 |

**Left.** (1) the typed `Settings` value of `cuda-driver` and the CPU expert pool (above); (2) injecting a `Clock` into the driver launch owners and the pool instead of the
measurement-timer exceptions, and the S13/S14 injection of the process singletons: both need the engine crate; (3) the file names whose content differs from their
name; (4) the Windows-only code (`libc-shim`, 9 platform-cfg files of `cuda-driver`) was edited without a native Windows `cargo check`; (5) `cargo check -p leleka-cuda-driver` without
`--features cuda-driver` has never compiled (379 errors at the base commit too); the product always builds with the feature.

### (f) Stage 9: the historical Strata names in our own code (owner decision 2026-11-14, branch `claude/debt-rename`)

| Old | New | Where |
|---|---|---|
| binary `strata-next` | `leleka-api` | `control-plane/Cargo.toml` (`[[bin]]`, `default-run`), the usage texts, the service unit names (`leleka-api.service`, `leleka-api-NAME.service`), `leleka up`/`leleka run` calls (`leleka-api model ...`, `api-key init`), the installed file list and MANIFEST, `install.sh`, the Windows scripts (`leleka-api.exe`), the release and runtime-image build scripts, the CI workflows, the e2e harness scripts, the fake runtime double (`leleka-api` symlink) and the docs | <!-- old-names -->
| crate `strata-control` | `leleka-control-plane` (identifier `leleka_control_plane`) | `Cargo.toml` of the workspace and of every dependent, `Cargo.lock`, `use` paths, `-p` arguments of scripts and CI, `architecture.json` and the baselines | <!-- old-names -->
| crate `strata-desktop-core` | `leleka-engine-host` (identifier `leleka_engine_host`) | the same; the crate hosts the engine process `leleka-inference` (and `leleka-daemon`, `leleka-cli`, `leleka-seal-exec`) with the node, pool, managed worker and gateway services around it, so the name says what it hosts; the `strata-desktop` binary keeps its name (not part of the order) | <!-- old-names -->

Done by `scripts/dev/rename_strata_names.py` (a plain text replacement over the tracked files, rerunnable, which also catches what a branch merged later adds). `STRATA_*` environment variables stay. Not touched: `engine/strata` (the Original, including its Python package `strata_control`), `docs/experiments/` and `docs/e2e-data/` (records of what was run, with the names of that day), `docs/ledger*`, `docs/upstream/` and every `*.patch` (diffs against the Original). **Compatibility:** no `leleka-api` alias is shipped, because nothing outside the repository calls the binary by that name; a prefix installed by an older `leleka` is complete in itself (its `leleka`, its MANIFEST and its `leleka-api`), and a new `leleka up` takes the binaries from the package it was built in, which carries `leleka-api`; mixing a new `leleka` with an old package directory is not supported (the MANIFEST lists different files). The owner's running service (`leleka.service` on rnr5090) runs a package built before the rename and was not touched.
### (c3) Stage 10 pass over the engine crates (owner order 2026-11-14, branch `claude/debt-engine`)

The order: the debt of the engine is brought to zero in the code, or listed as a named exception in `architecture.json`
(`exceptions`: crate, file, ratchet, reason; an entry that excuses nothing is an error). Crates: `leleka-engine-qwen35-cuda`,
`leleka-engine-core`, `leleka-engine-fake`, `leleka-runtime`.

| Ratchet (production code) | before | after, in the code | named exceptions |
|---|---|---|---|
| `glob-super-import` | 70 (193 files with the glob, tests and GPU proofs included) | 0 | none |
| `allow-unused-imports` | engine 224, engine-core 18 | 0 | none (re-exports nobody used are deleted, names only the tests need are `#[cfg(test)]`, names only another platform needs sit under their `cfg`) |
| `path-include` | 100 | 0 (420 files moved to the place their module name gives) | none; five `#[path]` remain in test-only modules: two files of the crate's `tests/` directory, the file two proofs share (`native_down_pair_io.rs`, one copy of its state each) |
| `env-read` | 1 | 0 | `settings/source.rs`: the one reader of the process environment |
| `instant-now` | 16 | 0 | 8 files of measurement timers in hot loops (round, miss, kernel; each one a log line or counter); load laps and the resident-RAM log line read `SystemClock` |
| `dyn-trait` | engine-core 18, engine-fake 1, engine 53 | engine-core 0, engine-fake 0, engine 9 (3 on the hot branch, see below) | `Box<dyn Backend>` of the five factory files, `EngineFamily::spawn` and the fake family (process boundary); two stored host callbacks (measurement sink, GPU probe). Of the 9 left, the `GdnGemm` loan (2) and the profile `Drain` (4) are generics on `claude/debt-hot-engine` (not merged), `OriginalServePool` (3) is open |
| `process-global` | 59 | 0 | 37 files, in three groups: reads of the serving context that is fixed at start-up (`serving_cells()`), `Governor::global()` (the S13/S14 injection of a governor handle is not done), and the settings capture, one tuning cache, one trace epoch, four per-instance `OnceCell` fields |

What was done, with the tools that did it (all under `scripts/dev/`, offline aids):

* **Imports.** `unglob_by_errors.py` replaced every `use super::*;` by the names the file uses. It seeds the list from the module
  tree, builds the crate, adds what rustc says is missing, removes what no build uses, and gives a name only the tests need
  `#[cfg(test)]`; it also handled the 12 files under a platform `cfg` (the names the other platform needs sit under
  `#[cfg(not(target_os = "linux"))]`) and the test modules. `drop_allow_unused.py` removed `#[allow(unused_imports)]` and what it hid
  (about 170 re-exports). The size gate caught three files that the lists pushed over 400 lines; `open_cache_steps.rs` was split off
  `open_phase_steps.rs` and the other two lost a comment line.
* **Modules without `#[path]`.** `path_to_modules.py` moved each `#[path]` module to the file its name gives and its children with it (a
  file loaded through `#[path]` owns its directory like a `mod.rs`, so the children move too); 420 files, no code changed. The GPU proofs
  now sit beside the code they prove (`backend/native_down_*`), and they compile against `leleka-gateway-text` (a dev-dependency) instead of
  including its `prompt.rs` as a module, which also stops its 33 tests from running twice. A `cfg(feature = "preview-path")` attribute had been
  read as a `#[path]` attribute by `rust_modtree.py`, which hid two modules from every earlier tool; fixed there and in the low-level copy.
  Gates that quote source paths follow: `smoke-groups.json` (directory patterns), the `docs/gpu-bringup.md` table, the oracle pin path, the
  source scan of `tests/bringup_prints_gated.rs`.
* **Names.** 50 modules renamed with `rename_module.py` for what they hold: the `*_methods` groups (`moe_cache_ops`, `stack_phases`,
  `round_steps`, ...), the `*_and_*` files (`dense_cache_teardown`, `chunk_run`, `mirror_compute`, ...), the `*_sdet` test targets
  (`reset_replay_proof`, `directory_limit_tests`, ...), the `*_types` files and `qwen4exp_input` / `qwen4exp_kar_ple` (`weight_binding`,
  `kar_ple_source`). The test ids of the renamed test modules changed with their path. Not renamed: 50 more `*_and_*` / repeated-prefix names
  that six readers proposed (the list is in the commit `claude/debt-docs`); each needs its callers read.
* **Docs.** 449 generated headers (`Methods of ...`, `Functions: ...`, `Split out of ... to keep its files under the line limit`) are real
  descriptions of what the file is and why it is separate; six readers wrote them from the code, the diff is comment lines only.
* **`dyn`.** `&mut dyn StateMemory` / `dyn SessionEngine` of `engine-core` are generics; the `cancel` / `emit` callbacks of the request
  layer (`RequestOwners`, the stack's prefill and decode entry points) are `impl FnMut`; the prompt composer is generic over its callback and
  hooks.

Left, with the reason:

| What | Why | Next step |
|---|---|---|
| `Governor::global()` (22 sites in 12 files) | the handle has to travel through `StackConfig`, the request environment and `PrefixServe`; each site is cold, but the plumbing touches the load path | one `MemoryHandle` built from what `memory_governor::startup` returns and carried in `StackConfig`; then `memory_governor`'s free functions become its methods |
| `serving_cells()` (33 sites in 27 files) | the bound is an immutable process constant after start-up; the call sites are position and prompt-length checks on the decode and prefill paths | a `ServingBound` handle on the session and the request, with the identity gate |
| 9 `dyn` of the hot path: `GdnGemm` (prefill batch, 2) and `Drain` (prefill profile, 4) are generic on the branch `claude/debt-hot-engine`, awaiting the laptop identity run; `OriginalServePool` (host and decode steps, 3) | per-layer and per-round calls; the two pool adapters (CPU pool, GPU tier) need an enum that carries four lifetimes through the host | merge the branch after the identity run; the pool enum with the host refactor |
| `settings::process()` | leaf code that cannot take a parameter | S13/S14 |
| binary `leleka-api` | `leleka-api` | `control-plane/Cargo.toml` (`[[bin]]`, `default-run`), the usage texts, the service unit names (`leleka-api.service`, `leleka-api-NAME.service`), `leleka up`/`leleka run` calls (`leleka-api model ...`, `api-key init`), the installed file list and MANIFEST, `install.sh`, the Windows scripts (`leleka-api.exe`), the release and runtime-image build scripts, the CI workflows, the e2e harness scripts, the fake runtime double (`leleka-api` symlink) and the docs |
| crate `leleka-control-plane` | `leleka-control-plane` (identifier `leleka_control_plane`) | `Cargo.toml` of the workspace and of every dependent, `Cargo.lock`, `use` paths, `-p` arguments of scripts and CI, `architecture.json` and the baselines |
| crate `leleka-engine-host` | `leleka-engine-host` (identifier `leleka_engine_host`) | the same; the crate hosts the engine process `leleka-inference` (and `leleka-daemon`, `leleka-cli`, `leleka-seal-exec`) with the node, pool, managed worker and gateway services around it, so the name says what it hosts; the `strata-desktop` binary keeps its name (not part of the order) |

Done by `scripts/dev/rename_strata_names.py` (a plain text replacement over the tracked files, rerunnable, which also catches what a branch merged later adds). `STRATA_*` environment variables stay. Not touched: `engine/strata` (the Original, including its Python package `strata_control`), `docs/experiments/` and `docs/e2e-data/` (records of what was run, with the names of that day), `docs/ledger*`, `docs/upstream/` and every `*.patch` (diffs against the Original). **Compatibility:** no `leleka-api` alias is shipped, because nothing outside the repository calls the binary by that name; a prefix installed by an older `leleka` is complete in itself (its `leleka`, its MANIFEST and its `leleka-api`), and a new `leleka up` takes the binaries from the package it was built in, which carries `leleka-api`; mixing a new `leleka` with an old package directory is not supported (the MANIFEST lists different files). The owner's running service (`leleka.service` on rnr5090) runs a package built before the rename and was not touched.

### (d) Other open items of this file (unchanged by the pass; the owner's order for them)

1. S13/S14 injection: `settings::process()`, `Governor::global()`, `INSTANCE`/`RECONFIGURING` and the clock into the engine stack (sections S13, S14, S19 below). Blocks most of the `process-global` and `instant-now` numbers of (b).
2. The decode-phase glue and the MTP window loop: `generate_mtp_resume` (250 lines, complexity 44), `generate`, `OriginalServeStack::open` (section `backend/`); needs the GPU identity and A/B gates, so it is a step of its own.
3. `WeightSource` follow-ups: shard open and bind, KAR verification, the governor's mappings (section S18).
4. Gateway: `create` (391 lines), `render_request_with` (385) and the other entries of the limits table at the end of this file.
5. Done in the second pass of (c): the `leleka-memory` governor is `governor/operations/{admission, setup, status_report, archive_guard, archive_residency_tick}.rs`.

## crates/engine-qwen35-cuda `backend/` (formerly leleka-runtime; STRA-338 S5a, S5b)

`backend.rs` (3797 lines) is a parent of 258 lines plus responsibility-named children. `serve_load` is decomposed
into `load.rs` (the order of the phases) and `load_admit`, `load_sources`, `load_identity`, `load_bind`, `load_cuda`,
`load_weights`, `load_moe`, `load_moe_gates`, `serve_loop`, `serve_generate`, `serve_run`, `serve_report`,
`serve_close`; all of them are inside the
limits except the one line named first. What was moved verbatim in S5a and is still outside the limits:

| Where | Misses | Removed by |
| --- | --- | --- |
| `load_moe_gates.rs`, the `learned_main_lru` constructor call | one line of 127 columns: the method name of `MoeWeightCache` is 119 characters | renaming the constructor in `qwen_forward/moe_weight_cache` (its own step) |
| `generate_mtp.rs` `generate_mtp_resume` | 250 lines, complexity 44 | splitting the MTP window loop into phases (still open after S19: the loop holds CUDA owners and stayed in the adapter; GPU identity and A/B gates apply) |
| `generate.rs` `prefill_chunk`, `generate`, `step`, `target_step` | 90, 60, 55, 34 lines; complexity 14 and 10 | same step as above |
| `spawn.rs` `spawn_backend_configured` | 100 lines; recomputes the policy flags that `PolicyFlags::of` now owns | use `PolicyFlags::of`, split the owner hand-over |
| `spawn_optimized.rs` | seven factories of 32 to 39 lines repeating one precondition block | one `OptimizedSelection` check shared by the factories |
| `sources.rs` `verify_sources_parallel` | 42 lines | splitting the scoped verification (the profile read moved to the WeightSource port in S18 and is within the limits) |
| `proxy.rs` `start_generation`, `validate.rs` `validate_handle` | 44 lines; 46 lines and complexity 14 | splitting the checks into predicates |
| `config.rs` | the `*_EXECUTION` identity strings are single lines of 120 to 200 columns | string continuation, with the golden digest test as the guard |

Process-wide state and reads that the policy file `architecture.json` counts and that this directory still holds:
`RECONFIGURING` and `INSTANCE` (process atomics that `config.rs` still owns, see S14 below), and the
`Box<dyn Backend>` returned by the factories (startup composition only). The `Instant::now()` sites of `generate*.rs`,
`utf8.rs`, `sources.rs` and `GPU_ORDINAL` moved in S14. The environment reads that were here (`LELEKA_ORIGINAL_SERVE_GGUF_PLE`, `LELEKA_PUBLIC_EVALUATION`) now read `Settings`
(S13, below).

`qwen_forward/moe_weight_cache.rs` gained three `pub(crate) use` lines (`AdaptiveWitness`, `LearnedMainWitness`,
`SharedPermanentWitness`) so the witness gates in `load_moe_gates.rs` can name the types; no code changed there.

## crates/engine-qwen35-cuda `settings/` (formerly leleka-runtime; STRA-338 S13)

Production code in leleka-runtime no longer calls `std::env`. `settings.rs` holds the port (`EnvSource`, with the
`ProcessEnv` adapter and the `MapEnv` fixture) and `Settings`: the operator namespace (`LELEKA_*`, `STRATA_*`) is
captured once, the plain switches and numbers are typed fields of five topic structs (`serve`, `decode`, `memory`,
`kv`, `diagnostics`), and the parsers that report errors (conversation cache, PLE reader, expert tier, memory
governor, the speculative engine, adaptive config, NaN guard, sampler path) read the capture through
`Settings::env()`. Each topic has golden tests with a `MapEnv` (`settings/*_tests.rs`, `tier_env_tests.rs`,
`original_serve_engine/env_tests.rs`). The `env-read:leleka-engine-qwen35-cuda` ratchet (`env-read:leleka-runtime` when this was written) is 1: `ProcessEnv::get_os` is the only
`std::env::var_os` left (`vars_os` in `entries_with_prefix` does not match the pattern). The ratchets now count
production code only: a file declared under a test cfg, and everything it declares, is skipped.

What is still outside the port, and why:

| Where | What | Removed by |
| --- | --- | --- |
| `settings::process()` | one `OnceLock<Settings>`: leaf code (the nine `driver_error` functions, the GDN/prefill switches, the serve loop traces) cannot take a parameter without threading it through hundreds of `map_err(driver_error)` calls; `LoadEnv::settings` carries it on the load path, the rest asks `process()` | injecting the settings (and the clock, S14) into the executors and the stack. S19 extracted the pure policy only and `engine-core` takes no `Settings`, so this is still open |
| `leleka-cuda-driver` (76 reads, 96 keys) | the driver parses its own options (`OriginalStagerOptions`, `OriginalResidentOptions`, the draft vocabulary, `logpos_topk_from_environment` and others); runtime never calls them, the driver does | a settings crate below the driver (L1) that both crates use, then the same capture-and-topic move |
| `leleka-native-cpu-expert` (19), `leleka-gptoss` (6), `leleka-model-format` (5), `leleka-libc-shim` (4), `leleka-memory` (3), `leleka-deploy` (41), `leleka-control-plane` (19), `leleka-engine-host` (15) and the other CPU/iGPU/NPU crates | same pattern in their own crates; deploy sets the child's environment on purpose | follow-up steps per crate, after the settings crate exists |
| `memory_governor`, `ResidentPolicy::from_environment` | public or crate-wide entry points keep their signature and read `settings::process().env()` | callers pass the capture once the load path owns a `Settings` reference everywhere |
| replay and GPU proof modules (`backend_original_serve_replay.rs`, `gpu_proofs/`) | read their operator inputs from `std::env` | test-only, not counted |

Keys whose spellings differ on purpose (kept as they were, not unified):

- `LELEKA_SPEC` is read twice: as a number (trimmed, malformed ignored) and as set-ness (decides whether the adaptive
  window is the default, so a malformed value still switches it off).
- On-by-default switches use three families: off only for exactly `0` (prefill group, per-layer sizing), off for `off`
  or `0` (overlap, adapt defer, span cache, swap wait, eager admission), packed unless `0` or `off` (dense slab).
  Opt-in switches use exact words: `1`, `on` (loan tiers, refill defer, locked-only), `1|on|yes` (embed alias),
  trimmed `1|on|yes|true` (legacy footprint), `on|1` (draft after commit), `serial`, `full`, `lag`.
- Trimming differs per number: trimmed for `LELEKA_SPEC*`, tail skip, prefix retention, `STRATA_PREFILL_STREAM_MIN`;
  untrimmed for the CPU worker count, the GiB budgets, the cache-fail count, the logprob depth and the adaptive tuning.
- Set-ness switches (`LELEKA_BRINGUP_TRACE`, the trace group, `STRATA_CKPT_REREAD`) are on for any value, `0` and the
  empty string included; `LELEKA_SPEC_TRACE`, `_STATS` and `LELEKA_SERVE_PROFILE` are off for `0` and empty.
- `LELEKA_PCIE_AUTO` selects two modes by two words (`lag`, `on`); `LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED` accepts NaN;
  `LELEKA_ORIGINAL_SERVE_RESIDENT_BUDGET_GIB` only counts over a file-mapped bank (the check stays at the call site).
- A malformed value is refused (conversation cache, PLE reader, expert tier, memory governor), logged and replaced by
  the default (NaN guard, adapt decay), or ignored (everything else), exactly where it was before.

No key is re-read at run time through the port. Reads that used to happen per request, per chunk or per error and are
now fields of the capture: `LELEKA_CAPTURE_DIR`, `STRATA_OLD_SAMPLER` and `STRATA_SAMPLER_ONE_BLOCK` (per request),
`LELEKA_PREFILL_STREAM`, `STRATA_PREFILL_STREAM_MIN`, `LELEKA_ORIGINAL_SERVE_PER_LAYER_SIZED`,
`LELEKA_TRACE_PREFILL_R`, `LELEKA_PLE_AHEAD_VERIFY` (per prefill chunk or batch), `LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED`
(per decode phase), `LELEKA_TRACE_DRIVER_ERRORS` (per error). Nothing in the process sets an environment variable
after start, so the values are the same. The one live toggle is the file named by `LELEKA_CPU_PREFETCH_OFF_FILE`: the
path is a setting, its existence is still asked of the file system on every call. The replay harness overrides
(`set_span_cache_override`, `set_pool_override`, `set_sized_override`, `set_tail_skip_arm`, `PREFILL_STREAM_OVERRIDE`)
keep their atomics; with no override they follow the settings.

Functions this step touched that were already over the limits (a few lines changed inside each, not made worse):
`memory_governor::startup` (63 lines), `backend_original_serve::{generate, run}`, `OriginalServeStack::open`
(259 lines), `OriginalPromptExecutor::forward`, `KarPleCache::stage_batch`, `DirectTier::with_path`,
`ExpertTierConfig::from_source` (67 lines, 16 branches: it was `from_environment`), `seed_residency`,
`spawn_backend_observed_experimental_optimized_windowed256_adaptive_slots`, and three lines of 144 to 173 columns that
were already there (`impl_default_for_ttftmarks.rs` header, `impl_originalservestack_2.rs` arm lines,
`backend_original_serve.rs` capture call).

## Clock and MemoryPressure (STRA-338 S14)

**Clock** (`leleka_obs::time`, `time/clock.rs`): `trait Clock { fn now(&self) -> Instant; fn since(&self, earlier: Instant) -> Duration }`
with `SystemClock` (zero-sized, the only production `Instant::now()` of the port), `ManualClock` (shared timeline,
`advance`, and `ticking(step)` which moves after every reading so a polling loop with a deadline ends in a known number
of rounds), `AnyClock` (an enum of the two, for the owner that cannot be generic) and `Stopwatch<C>` (a clock plus its
start: "milliseconds since"). The reading stays a plain `Instant`, so values from either clock are stored and compared
as before. Rule: a clock is read at coarse points (a request, a tile, a decision, a sampling tick); hot loops compare
against the reading taken at their start (`run.clock.since(start)` is a statically dispatched call on a generic `C`
that is `SystemClock` in production).

Where it is injected:

| Place | How |
| --- | --- |
| `Generation<C = SystemClock>` (`generate.rs`, `generate_mtp.rs`) | the request start and the per-step deadline checks; `LoadEnv::clock` hands `SystemClock` to `build_run` |
| `emit_terminal`, `emit_event` (`utf8.rs`; the second one replaces two identical copies in `generate.rs` and the Original serve loop) | the 30 s backpressure limit |
| `verify_sources_parallel` | one reading per phase, passed to `load_clock::span` |
| `measurement::Recorder<C = SystemClock>` | prefill and decode durations of an observed request |
| Original serve loop (`backend_original_serve.rs`, `Run::clock`) | request deadline, telemetry instants, reconfigure duration, `idle_sweep::IdleSweep` (the 15 s housekeeping cadence, its own tested type) |
| `StackConfig::clock: AnyClock` | TTFT marks, the seed plan timers, the prefix device phase timers, and the clock of `PrefixServe` |
| `PrefixServe::with_clock` (a `Stopwatch<AnyClock>`) | the retention scale (`wall_ms`, now milliseconds since the cache was built instead of a process `OnceLock<Instant>`: only differences are used) and the lookup, import and park timers |
| leleka-memory: `Governor::with_parts`, `Ledger::with_clock`, `telemetry::start_with_clock`, `request_started_at`/`tokens_delivered_at`, `smi::probe_with_clock` | uptime and shed cadence, stage timing, the sampler tick, the in-flight request clocks (the old entry points call the same code with `SystemClock`) |

Still on `std::time::Instant` on purpose: the per-window and per-miss timers of the CPU expert pool, lookahead,
residency lag and the verify engine, the prefill/GDN profile spans, `owner_wall_profile` (diagnostics inside the
decode loop, one reading per kernel or per miss: a clock parameter there is a later step: S19 extracted the pure policy only and `engine-core` has no clock); `load_clock.rs`
(a process-wide lap printer behind a `Mutex`); `DBG_T0` (debug trace epoch); `open_tier_fn` (one startup log line);
`smi::query` (a subprocess wait loop, real I/O). The gateway and control-plane crates keep their own sites for the
gateway track.

**MemoryPressure** (`leleka_memory::pressure_port`): `trait MemoryPressure: ProcSource + Send + Sync { fn facts(&self) -> HostFacts }`.
`ProcPressure<S: ProcSource>` is the production adapter (`/proc` and `/sys` on Linux, the Win32 text renderings of
`winproc.rs` on Windows, parsed by `HostFacts::probe` exactly as before); `ScriptedPressure` hands out one scripted
reading per probe, the last one repeating (`available_mib(&[..])`). The governor reads the host only through it
(`probe`, `available_now`, the sample, the lock allowance and the heal check); it is also a `ProcSource` because the
residency guard and the census still read single files (`smaps`). `Governor::new(cfg, Arc<dyn ProcSource>)` keeps its
signature; `with_pressure` and `with_parts(cfg, pressure, AnyClock)` are the composition points. Tests drive rising,
falling and flapping pressure, the once-a-second shed step, the stale-sampler fallback and the admission decisions
without a sleep (`governor/pressure_tests.rs`).

Process globals: `GPU_ORDINAL` is gone (the ordinal travels in `Run`, the value it always had), and the retention
`OnceLock<Instant>` with it. Left, and why: `RECONFIGURING` (one flag for every backend of the process; moving it into
`Shared` would make concurrent backends independent, which is a behaviour change for a process that hosts two),
`INSTANCE` (the owner id counter that `spawn_backend_configured` draws from; it needs a spawner object that the callers
do not have), `Governor::global()` (about twenty calls in the runtime; they need a memory handle on the stack, the
conversation manager and the prefix cache, the same open move as `settings::process()`, which S19 did not make), `serving_cells()` (30 reads of
one validated constant), the two `std::cell::OnceCell` fields (per-instance lazy cells that the pattern also matches),
`NO_TRIM_FILE`, `heap::OFF` and `TUNING` (environment caches that belong to the Settings follow-up).

Ratchets (totals over the workspace): `instant-now` 242 -> 209 (leleka-runtime 42 -> 17, leleka-memory 12 -> 1,
leleka-obs 0 -> 3 for the three adapters), `process-global` 267 -> 265, `dyn-trait` 215 -> 215. Functions this step
touched that were already over the limits and are not made worse: `Governor::with_parts` (35 lines, the old `new` had
34), `seed_residency` (34, as before), `guard_archive_extents`,
`residency_tick`, `telemetry::render`, the Original serve `generate` and `run`, `decode_phase`, `OriginalServeStack::open`.
Follow-ups: thread one clock and one memory handle through the engine stack (S19 extracted the pure policy only, so this is still open), after which
`StackConfig::clock` and `LoadEnv::clock` become the generic parameter of the stack; a settings crate for the
environment caches above; `RECONFIGURING` and `INSTANCE` with a spawner object.

## Request lifecycle seams and the FakeDevice (STRA-338 S15)

**What was found.** The engine already has a device seam at every granularity the lifecycle needs, each a trait that
the real CUDA path implements and that production code is generic over (no `dyn` per round, chunk or token):

| Granularity | Trait (file) | Real implementer | Driven by (production code) |
| --- | --- | --- | --- |
| request | `RequestOwners` (`original_serve_request.rs`): `is_fresh`, `reset`, `resume`, `prefill`, `decode`, `finish` | `OriginalServeStack` | `run_request`: admission, cancel, resume or reset, finish |
| request layer | `ServeDevice` (same file, new in S15): `serve`, `reused_tokens`, `last_timing`, `expert_tier_stats` | `OriginalServeStack` (delegates to its inherent methods) | `generate` of the Original serve loop: events, usage, deadline, telemetry |
| prefix cache | `PrefixDevice` (`original_serve_prefix.rs`): `position`, `park_*`, `import`, `restore_draft` | `OriginalServeStack` | `PrefixServe`, `PromptPlan` |
| verify round | `OriginalServePort` (`original_serve_engine.rs`): `run_window`, `commit_window`, `draft_committed`, checkpoints | `NativeServePort` | `OriginalServeEngine`, `OriginalSpecController`, `serve_request` |

S15 added only `ServeDevice`: `generate` took `&mut OriginalServeStack` and now takes `&mut impl ServeDevice`; the four
calls it makes (one per request) go through the trait, the stack's methods are the same functions called by the same
code. `serve` is generic over the two closures (no `dyn` was added). The runner module is `pub(super)` so the tests can
call `generate`. Nothing in the hot decode loop, the kernels, the launch order, the log text or the environment reads
changed, so the production path is the same code as before (checked: the lib test ids and the warning count are
unchanged, see below; no GPU run was possible).

**Decision: the CUDA path was not moved onto a new trait.** It is already on the four above. What stays concrete is the
glue between them, `prefill_actions` and `decode_phase` of `OriginalServeStack`, because both hold CUDA owners
(`executor`, `session`, the verifier assembly with its fallback, the expert tier lend/refill/seed). Making that glue
generic touches the decode phase (engine construction, `settle_state`, tail checkpoint) and the prefill phase (tier
hooks), which is the S19 step and needs the GPU identity and A/B gates. So the test device mirrors the glue instead
of sharing it (see "What the fake mirrors").

**FakeDevice** (`qwen_forward/original_serve_stack/lifecycle_fake*.rs`, `cfg(test)`):

- `FakeDevice` implements `OriginalServePort` and `PrefixDevice` over one scripted state: a positional buffer of one
  token per cell, a digest of the tokens read in order (the recurrent state), the committed branch, an asynchronous
  commit published by `wait_commit`, and a log of what the lifecycle asked of it.
- The model is a fixed permutation of the printable ASCII range (`model`), so the text of any request is known whatever
  the acceptance pattern. `Script` says how long a chunk and a round take on a `ManualClock`, how many drafted tokens
  each draft call gets accepted (`accept`, the last entry repeats), and where one chunk or one round fails or the client
  cancels (`fail_chunk`, `fail_round`, `cancel_in_round`; each fires once).
- `FakeStack` implements `RequestOwners` and `ServeDevice` over it, with the prefix cache on a 256-token grid when asked.
- Tests (`backend/lifecycle_tests.rs`, `lifecycle_tests/ends.rs`, `lifecycle_tests/prefix.rs`) drive the real
  `generate` and `run_request`, `PromptPlan`, `PrefixServe`, `OriginalServeEngine`, `OriginalSpecController` and
  `serve_request`: normal completion and the order of resume, prefill, rounds and finish; the length limit at exactly
  `max_new` for three acceptance patterns; an EOS inside a round (counted, no text); partial acceptance (the committed
  rows per round `1, 3, 1, 2, 4` for the script `2, 0, 1, 3`, windows of 1 then 4 rows, text unchanged); client cancel
  in a decode round, then the next request after a reset; the 24 h deadline expiring between rounds and between
  prompt chunks (a `ManualClock`, no sleep); a device error mid-prefill and mid-round (both checkpoints restored, the
  next request served); a request refused by admission and one cancelled before the first owner call (no owner touched);
  `prefill_ms` and `decode_ms` and the number of rounds against the clock; a prefix hit (deepest grid point, reuse of
  512 tokens, the cells written back after another session, the resumed read ending in the full read's digest); a
  cancelled request keeping the checkpoints and a failed one dropping them.

**What the fake mirrors, and what it does not cover** (the list S19 and S20 work from):

| Gap | Where | Removed by |
| --- | --- | --- |
| `FakeStack::read_prompt`/`serve_rounds` repeat the plan, cancel, chunk and prefix bookkeeping of `prefill_actions` and the engine/controller/serve-loop part of `decode_phase` | `lifecycle_fake/stack.rs` (about 100 lines) | S19, below |
| text stop sequences | the gateway, not the engine: the engine stops on the EOS ids, `max_new` and the context | gateway track |
| `TailMode::Reply` (`after_decode`), the conversation cache (`ResumeDevice`), the lend/refill/seed hooks of the expert tier | fake has no decoded cells, no `ServeConversation`, no tier | S19 hooks below |
| NaN guard retry, adaptive window, the `broken` poison of the stack | `Script` has no non-finite output, `FakeStack` has no `mark_broken` | `Script::nonfinite_round`, then the stack's `broken` once the owners are behind a trait |
| telemetry and the `PREVIOUS_TIER` static written by `generate` | process-wide, tests assert nothing on them | S19: pass a request sink to `generate` |
| `generate` (about 140 lines), `OriginalServeStack::open` | unchanged | S19 |

**Status after S19e, S20 and S22.** The design below was not carried out as drawn. S19e moved the sequencing of one request into
`leleka-engine-core::request` (`Lifecycle`, `run_request`, generic); the adapter's `RequestOwners` reach it through the wrapper struct `Owners`
(`original_serve_request.rs`). `PromptDevice`, `DecodeDevice`, `read_prompt` and `decode_request` do not exist in the code, `prefill_actions` and
`decode_phase` are still methods of `OriginalServeStack`, and `FakeStack` still mirrors them (`lifecycle_fake/stack.rs`), so the gaps in the table
above are open. The design text is kept as the plan for that step.

**S19 design: one generic lifecycle for the stack and the fake.** Move the glue out of `OriginalServeStack` into
`qwen_forward/original_serve_lifecycle.rs`, generic over the device (monomorphised, called once per request or per
chunk, never per token):

```rust
/// Condition prompt[resume..n-1] into the session, one chunk per action (prefill_actions without the CUDA setup).
pub(crate) trait PromptDevice: PrefixDevice {
    fn position(&self) -> Result<u64>;                 // session.target_origin()?.next_position()
    fn read_chunk(&mut self, prompt: &[i32], first: usize, count: usize, cancel: &mut impl FnMut() -> bool) -> Result<()>;
    fn after_action(&mut self, prompt: &[i32], action: &PromptAction);   // conversation cache hook
}
pub(crate) fn read_prompt<D: PromptDevice>(
    dev: &mut D, prefix: Option<&mut PrefixServe<D::State, D::Block>>, plan: PromptPlan<'_>, prompt: &[i32],
    cancel: &mut impl FnMut() -> bool,
) -> Result<(), SpecError>;

/// Open the decode side for one request and close it again (decode_phase: assemble ... settle_state/disassemble).
pub(crate) trait DecodeDevice {
    type Port: OriginalServePort;
    fn open(&mut self, request: &ServeRequest) -> Result<Self::Port, SpecError>;
    fn close(&mut self, port: Self::Port, result: &Result<ServeOutcome, SpecError>, want_tail: bool);
}
pub(crate) fn decode_request<D: DecodeDevice>(
    dev: &mut D, controller: &mut OriginalSpecController, settings: &OriginalServeSettings, request: &ServeRequest,
    emit: &mut impl FnMut(&[i32]) -> Result<()>, cancel: &mut impl FnMut() -> bool, clock_ms: impl FnMut() -> f64,
) -> Result<ServeOutcome, SpecError>;   // OriginalServeEngine::new(port, ..), set_min_p, serve_request, close
```

`OriginalServeStack::prefill_actions` and `decode_phase` become thin wrappers that build the plan options, call the two
functions and keep the tier lend/refill/seed, the verifier assembly and `settle_state` in `open`/`close`; `FakeStack`
calls the same two functions with the `FakeDevice` and the 100 mirrored lines go. The serve loop itself
(`serve_request`) and `OriginalServePort` are untouched, so the per-round path keeps its shape. Gates for that step:
GPU identity (greedy output and tensor values against the baseline) and a paired A/B on the 5090 before it is merged.

Checked for S15 (WSL, no GPU): `leleka-runtime` lib test ids 767 -> 781 (14 added, none missing; the two known failures
`failed_cleanup_or_replaced_inode_never_deletes_unowned_file` and `frozen_same_fd_hash_owner_and_source_independence`
fail on both sides); `cargo check --all-targets -p leleka-runtime -p leleka-deploy` warnings unchanged (243 lines
starting with `warning`); clippy on `leleka-runtime --all-targets` gives the same warning set as the S14 tip and none in
the new files; the architecture gate reports 0 errors and no ratchet moved (`dyn-trait` stays at 68: `ServeDevice::serve`
is generic over the closures). Functions touched and already over the limits, not made worse: `generate` (about 140 lines).

## WeightSource (STRA-338 S18)

**The port** (`leleka_model_format::weight_source`, layer L3 next to the code that owns the files; no new crate edge):

```rust
pub trait WeightSource {
    fn identity(&self) -> WeightIdentity;                      // sha256, bytes, Verification, BackingKind
    fn region(&self, range: Range<u64>) -> Result<Region<'_>, WeightError>;
    fn len(&self) -> u64;  fn live_len(&self) -> Result<u64, WeightError>;   // live_len: did the store grow or shrink?
}
pub enum Region<'a> {
    Resident(&'a [u8]),                                        // addressable store: the slice, the same address every call
    Positional { file: &'a File, offset: u64, len: u64 },      // file / sealed memfd: read_at(..) fills the CALLER's buffer
}
pub fn sha256_of<S: WeightSource + ?Sized>(source: &S, scratch: &mut [u8]) -> Result<[u8; 32], WeightError>;
```

`BackingKind` is `Memory | HugePages | MappedFile | File | SealedMemfd`; `Verification` is `Unverified | FullPass | Stamp |
AttestedMemfd | SparseExtents` (`From<KarTrust>`). The trait has no `Send`/`Sync` bound (a mapped tensor owns a raw
mapping). It is generic, not `dyn`: callers write `S: WeightSource + ?Sized`, so `&dyn WeightSource` also works, and the
`dyn-trait` ratchet did not move. A source is opened once per load and read at load time; nothing is on the decode path.

**No second copy by accident.** A source lends borrowed views of its single backing store and has no method that returns
an owner of the bytes. The only owned buffers are the caller's: the scratch of `sha256_of` / `for_each_chunk`, the
staging packet of `stage_window`, the profile buffer of `read_ranked_expert_profile`, each created and sized by the
caller. Tests: `memory_source_...`, `mapped_tensor_source_...` and `retained_tensor_source_returns_the_same_address_for_every_call`
(the same pointer on every call, and sub-ranges are offsets into the first), `positional_sources_expose_no_address_...`
(a file or memfd region has no slice, only `read_at` into the caller's buffer), `every_adapter_reports_the_same_digest_for_the_same_bytes`
(mem double, file, verified shard, all against `Sha256::digest`, with scratch sizes 1, 7, 33 and 4096), and
`the_production_port_has_no_owning_copy_method`, which scans the production files of the port for `to_vec`, `to_owned`,
`into_boxed_slice`, `Vec<u8>`, `Box<[u8]>`, `Arc<[u8]>`, `Rc<[u8]>` and `Cow<` (only the double in `mem.rs` owns bytes).

**Adapters (all wrap existing code; none changes what a load maps, copies or reads):**

| Adapter | Over | Backing, verification |
| --- | --- | --- |
| `FileWeightSource<F: Borrow<File>>` | any open file or sealed memfd, owned or borrowed (`&File`) | `File` or `SealedMemfd`; the identity the caller gives, `unverified(..)` or `hashed(..)` |
| `impl WeightSource for VerifiedGgufFile` (`gguf/impl_verifiedgguffile/port.rs`) | the retained verified descriptor of a shard, positional | `File`, `FullPass` (matched at open, by hash or by a current stamp: the stamp case is not recorded, see below) |
| `ResidentWeightSource` (`VerifiedGgufFile::{mapped,retained}_tensor_source`) | the `ResidentTensor` the bank already owns | `MappedFile`, `Memory` or `HugePages`; digest of the artifact, `bytes` of the tensor |
| `impl WeightSource for KarInspection` | the archive descriptor of the KAR reader | `File`, `Unverified` with a zero digest (inspection checks structure and CRCs, the pin lives with the verifier) |
| `InheritedKarArchive::weight_source()` (runtime) | the admitted sealed memfd or read-only file, borrowed | `SealedMemfd` or `File`, `Unverified`, the pinned archive digest (the digest of the extents when sparse) |
| `MemWeightSource` | an owned `Vec` or `&'static [u8]` | `Memory`, `FullPass`; the test double |
| `WeightRange<'a, S>` | any source as a `kar_levels::RangeSource` | the refusals of `KarInspection::read_exact_at` (range, overflow, changed length) |

**Migrated:** `read_ranked_expert_profile` (load phase `read_profile`, once per load) opens the pinned profile through
`FileWeightSource` and reads it with `read_pinned_profile<S: WeightSource + ?Sized>`; same refusal texts in the same
order (`unrecognized`, `unavailable`, `extent mismatch`, `exhausted`, `read failed`, `digest mismatch`, `domain mismatch`),
same buffer (`try_reserve_exact(len + 1)`, one `Vec` of `len`), same digest; a file that ended early or grew after the
length check is the digest refusal, as when the profile was read to its end (`live_len`). Tests in `backend/profile_tests.rs`.
`stage_window` (the KAR expert staging) accepts any source through `WeightRange`; `KarExpertSource` still passes its two
`KarInspection`s, which keep their own `RangeSource` impl, so its behaviour did not move.

**Deferred, and why (each is a step with its own gates; none is half-done):**

1. Shard open and bind. `VerifiedGgufFile::open(path, digest)` hashes and indexes by path, and `Qwen4ExpArtifact::bind`
   takes the concrete files; `stream_tensor` / `read_tensor_into` read through the retained descriptor with a seek
   and a 16 MiB stream buffer. Moving them onto `Region::read_at` changes syscalls (seek+read to pread) and on Windows the
   shared file cursor (`seek_read` moves it; `read_exact_at` of the port documents that), and `bind` reads the metadata
   with the cursor. Plan: (a) give `VerifiedGgufFile` a `StreamSource` seam in the same file that the port impl uses, keep
   the stream buffer; (b) switch `stream_tensor` to the port with an strace/read-count comparison on the laptop file;
   (c) let `ExpertFileOwner` and the bank keep a `ResidentWeightSource` instead of a `ResidentTensor` (same value, the type
   rename); (d) record stamp-vs-hash in `VerifiedGgufFile` so `identity().verification` can say `Stamp`.
2. KAR verification and row reads. `load_pinned_inherited_archive` re-opens the admitted descriptor into an owned `File`
   that `KarInspection::inspect` consumes, and `verify*` hashes with `bulk_read` (O_DIRECT, many threads: it needs the
   `File`, not slices); `KarPleRowReader` duplicates 16 handles. Plan: `Region::file()` for the bulk strategy, `verify*`
   taking `&impl WeightSource`, the row reader taking the port; the 55 GB hash time and the `leleka-kar-startup` line are
   the A/B guard. `sparse` archives need an `extents()` accessor on the identity (a hole reads as zeros through the port).
3. CPU expert tier (`leleka-native-cpu-expert`, `ExpertFileOwner`): the bank is C++-owned memory filled from the GGUF by
   native code, so the port would have to lend raw pointers across FFI. Needs its own review of lifetimes; left alone.
4. The memory governor's mappings (`archive_handle()`, `guard_archive*`) still take the `File`; they map, they do not read.

Checked for S18 (WSL, no GPU): `leleka-runtime` lib test ids 781 -> 787 (6 added, none missing; the two known failures
`failed_cleanup_or_replaced_inode_never_deletes_unowned_file` and `frozen_same_fd_hash_owner_and_source_independence`
fail on both sides); `leleka-model-format` lib 155 -> 166 passed (11 added; the three `qwen4exp` tests that replace
files under `/mnt/c` fail with "size changed after verification" on the S15 tip and on this one alike);
`cargo check --all-targets -p leleka-runtime -p leleka-deploy` warnings unchanged (243 lines starting with `warning`);
clippy on both crates reports nothing in the new or changed files; the architecture gate reports 0 errors and no ratchet
moved (`dyn-trait` unchanged: the port is generic); no `unsafe` was added (the only mapping owner stays `FileSpan`).
Functions touched and already over the limits, not made worse: `verify_sources_parallel` (42 lines, not edited).

## Engine core, family seam and adapter crate (STRA-338 S19 to S22)

Layer picture, ports and numbers: `docs/architecture/hexagonal.md`. This section records what each step moved, what it left, and why.

**What moved to `leleka-engine-core` (L2; depends on `leleka-backend-api` and `serde` only).** Each step is one commit; the old paths
are re-exported by the adapter (`pub use leleka_engine_core::...` in `crates/engine-qwen35-cuda/src/lib.rs` and `crates/engine-qwen35-cuda/src/conversation/mod.rs`).

| Step | Commit | Module in `engine-core` | Left in the adapter |
|---|---|---|---|
| S19a | `38eb771a4` | `prefix_cache` (hash chain, budget, store, summary), `memory` (pure admission, `memory_admit`) | `PrefixServe` and `PrefixDevice` (`qwen_forward/original_serve_prefix`): they drive the CUDA state |
| S19b | `d717c6977` | `prompt` (`PromptPlan`, `PromptOptions`) | the serving-context cell bound is a separate constructor the adapter calls (it needs `leleka-context`) |
| S19c | `93afb07bf` | `conversation` (cache, manager, snapshot, kv, state, model, binding, retention) | the CUDA-owner bindings (`conversation/original.rs`, `conversation/resident`) |
| S19d | `8987e9ab0` | `spec` (draft policy, adaptive window policy) | `LELEKA_SPEC_*` parsing (a free function reading `Settings`), the controller and the device round |
| S19e | `58e3d864e` | `request` (`admit`, the stop set, `ServeError<E>`, `Lifecycle`, `run_request`) | `RequestOwners` and the `Owners` wrapper that implements `Lifecycle` over them |
| S20 | `e049e24fe` | `family` (`EngineFamily`, `spawn::<F>`) | `Qwen35Cuda` (`backend/family.rs`) wraps `spawn_backend` and `spawn_backend_original_serve` |

**Why the rest stayed in `leleka-engine-qwen35-cuda`.** It holds CUDA owners and the owner thread (`backend/`, `qwen_forward/`), reads the process
environment through `Settings`, uses `Instant::now()` (17 sites) and process globals (59), includes files with `#[path]` (100), and calls the
driver, the model-format reader and the native CPU expert. None of that can be in a crate that is built and tested without a GPU. The fake lifecycle
device (`lifecycle_fake`, S15) keeps mirroring the glue `prefill_actions` and `decode_phase`.

**What S19 did not do.** `settings::process()` (a `OnceLock<Settings>` read by leaf code), `Governor::global()`, `RECONFIGURING`, `INSTANCE`,
`StackConfig::clock` and `LoadEnv::clock` are all still in the adapter, and `engine-core` takes no `Settings`, clock or memory handle. The S13 and S14
follow-ups that said "when the engine core is extracted (S19)" are therefore open. `generate_mtp_resume` (250 lines, complexity 44) and `generate`
did not move either.

**The `dyn-trait` increase of S20 (+4).** The commit message of `e049e24fe` says the ratchets were raised by the `Box<dyn Backend>` signatures of the
seam; the baseline diff of that commit shows `dyn-trait:leleka-engine-core` 17 to 19, `dyn-trait:leleka-engine-fake` 0 to 1 and
`dyn-trait:leleka-runtime` 51 to 52. The four lines are `EngineFamily::spawn` and the free function `spawn<F>` in `crates/engine-core/src/family.rs`,
`EngineFake::spawn`, and `Qwen35Cuda::spawn`. The same commit raised the size baseline of `desktop-core/tests/api_over_runtime.rs` from 644 to 646
lines (the "2 test lines": the full-chain test starts its engine through `spawn::<EngineFake>`); that is a size entry, not a `dyn` count. `Backend`
is the trait object the process already had at its boundary: `RuntimeServer` holds `Box<dyn api::Backend>` (`desktop-core/src/runtime_rpc.rs`) and the
existing `spawn_backend*` factories return it. Its methods are request-level and the tokens travel in the returned stream, so the seam adds no
dynamic dispatch per round or per token; the four lines are signatures. S22 renamed the five ratchet keys of `leleka-runtime` to `leleka-engine-qwen35-cuda` with the
same values (`dyn-trait` 52, `env-read` 1, `instant-now` 17, `path-include` 100, `process-global` 59).

**Found after S22 and fixed in S26 (docs and scripts only).** `scripts/ci-coverage.json` named neither the three engine crates nor
`leleka-gateway-domain`, so `scripts/check-ci-coverage.py` failed on the S22 tip; `scripts/chain/build_rt.sh`, `scripts/decode-sm120/build_rt.sh` and
`scripts/profile/build_rt.sh` still looked for a test binary called `leleka_runtime-<hash>`; the bring-up scripts (`remote_sync.sh`, `regress_3080.sh`,
`run_gpu_smokes.sh`, `linux-tests/run.sh`) and the smoke inventory (`smoke_inventory.py`, `smoke-groups.json`) named `leleka-runtime`, whose lib target
has no tests since S22. Several documented commands did too (`docs/memory-safety.md`, `docs/original-serve.md`, `docs/windows.md`,
`docs/prefix-cache.md`, `docs/gpu-bringup.md`). Left on purpose: dated measurement records (`docs/ci-audit.md`, `docs/experiments/`,
`docs/prefill-throughput.md`, `docs/rope-and-memory-plan.md`, `docs/sampler-reference.md`, `docs/memory-safety-unsafe.md`, `docs/port-remaining.md` section 8)
and the doc comments in `crates/` (`crates/engine-core/src/family.rs` names `leleka_runtime::backend::Qwen35Cuda`; the `#[ignore]` text of
`crates/engine-core/src/prefix_cache/store/tests.rs` gives `-p leleka-runtime`). Those are code and stay for a code step.

## leleka-gateway-domain `responses/` (STRA-338 S21, wider scope)

The pure Responses protocol moved from `leleka-control-plane` to `crates/gateway-domain/src/responses/` with the code text
unchanged; only what the compiler or the gate forced was edited. The functions below keep the shape they had and miss the
limits (function 30 lines, complexity 10, nesting 4, 120 columns). A line count is the function as measured by
`scripts/dev` style counting (signature to closing brace).

| File | Function | Lines | Complexity | Removes it |
|---|---|---|---|---|
| `responses/render.rs` | `render_request_with` | 385 | 58 | one function per input item kind (`message`, `reasoning`, `function_call`, `*_output`) and a small state struct for `calls`, `outputs`, `custom_calls`, `reasoning`; the file is also over 400 lines (baseline entry 405) |
| `responses/trace.rs` | `ResponseTrace::build_with_terminal` | 246 | 40 | split the checks, the item loop (one function per `OutputItem` variant) and the usage block |
| `responses/validate.rs` | `CreateRequest::validate` | 159 | 46 | one function per field group (`text.format`, tools, tool_choice, limits) |
| `responses/tool_calls.rs` | `decode_generation_noted` | 72 | 8 | the two token-count loops into one helper; nesting 5 |
| `responses/tool_calls.rs` | `parse_output_items_with` | 35 | 3 | segment to item mapping into a function |
| `responses/effort.rs` | `reasoning_effort` | 39 | 5 | field checks and the effort table as two functions |
| `messages/request.rs` | `Request::into_responses` | 156 | 28 | turn merging, block flushing, tool and choice mapping as separate functions; nesting 6 |
| `messages/reply.rs` | `message` | 22 | 10 | content blocks of an output item as a function; nesting 6 |
| `responses/harmony_conversation.rs` | `conversation` | 142 | 22 | one function per input item kind; nesting 7 |
| `responses/harmony_render.rs` | `instruction_texts`, `render_dated` | 43, 51 | 13, 5 | the constraint sentences and the tool list as separate functions (the sentences repeat `render.rs`; keep the two in step) |

Lines wider than 120 columns remain in the `json!` bodies of `trace.rs`, in `render.rs` (string literals and a `json!`),
and in the doc comment of `tool_schema_accepted`; they are moved text.

What changed in the move, apart from `pub(super)` becoming `pub`:

* `render_request` -> `render_request_with(request, marks, template_span)`: the `render_template` stage span is created
  by the closure the caller passes (`leleka-control-plane` keeps `render_request` with the old signature and passes
  `stage_trace::span`), so the domain does not read the stage trace global.
* `parse_output_items_after` -> `parse_output_items_with(.., options) -> (items, notes)` and `decode_generation_with` ->
  `decode_generation_noted(.., natural_options, on_call_in_reasoning)`: the recovery flag is the caller's
  (`TOOL_CALL_RECOVERY` stays in `leleka-control-plane`) and so are the log lines (`elog!`). `leleka-control-plane` keeps both old
  names as wrappers. The log line for a call written inside the reasoning is now emitted by a closure at the same point.
* `CreateRequest::apply_defaults(&Settings)` -> `apply_defaults(&MergedDefaults, &SharedDefaults)`; the one caller passes
  `settings.merged()` and `settings.shared()` in that order, as the method did.
* `codec::decode_all` is generic over `C: TextCodec + ?Sized` (it took `&dyn TextCodec`), so the `dyn-trait` count of the
  domain crate did not rise.
* `tool_schema_accepted` keeps its process-wide memo (a coding agent sends the same tool schemas on every request and the
  schema is validated three times per request). It moved with the function, so `process-global:leleka-gateway-domain` is
  3 and `process-global:leleka-control-plane` fell from 14 to 11 (`--allow-increase` was used for the new key only; the sum is
  unchanged). Removing it needs the memo owned by the gateway state and passed to `validate`, which changes every caller.

## OutputEvent and the output decoders (STRA-338 S23)

`crates/gateway-domain/src/output/` is new (pure, L2): `event.rs` (`OutputEvent`, `OutputError`), `token_bytes.rs` (the family's bytes),
`live.rs` (`LiveDecoder`) and `at_end.rs` (`AtEndDecoder`) with `cut.rs` (the cut of a finished generation), `harmony.rs` (the
gpt-oss decoder, moved from `control-plane/src/harmony_family.rs`), `reasoning_preview.rs`, `utf8.rs`, `fold.rs` (`output_items`); the
`</think>` marker is `think_marker.rs`; the sampler limit of a worker is `sampler_limit.rs`. The four consumers in `leleka-control-plane` read events; `docs/architecture/output-event.md` has
the flow analysis, the table of the sites that asked for the family, the identity proof, the behaviour changes and the list of what
was kept on purpose. What it did not do:

| Left | Why | Removes it |
|---|---|---|
| `HarmonyDecoder` writes Qwen-style markup that the shared cut and parse read | reading the channels directly changes a `</think>` inside the analysis text and the calls-without-tools quirk; both are pinned by the golden | an owner decision, then one `Bytes` arm that emits events |
| `intake/intake_stages.rs` `render_prompt` still matches `Family`; `qwen()` for pictures, the reasoning budget and the runtime backend | input side of the codec | a prompt-rendering port |
| `GptOssCodec` lives in `leleka-control-plane` | it holds the BPE loaded from a GGUF file (`std::fs`), which the pure domain may not read | none needed; the decoder it hands out is in the domain |

## leleka-control-plane `responses/` (STRA-338 S6, rest)

`responses.rs` is 97 lines (module list and re-exports); its children are named for what they do: `route`, `create`,
`intake`, `render`, `reasoning`, `tool_recovery`, `stream/`, `history`, `history_adapter`, `resources`, `errors`,
`harmony_prompt`. The text of every function is unchanged (moved only); the fields and constants that siblings read
became `pub(super)`. Functions that still miss the limits (30 lines, complexity 10, nesting 4):

| File | Function | Lines | Complexity | Removes it |
|---|---|---|---|---|
| `responses/create.rs` | `create` | 391 | 29 | admission, history lookup, prompt preparation, command build, buffered answer and stream start as separate functions |
| `responses/intake.rs` | `prepare_input_tokens` | 99 | 7 | text prompt, picture expansion and context check as three functions |
| `responses/intake.rs` | `expand_images`, `parse_request`, `count_input_tokens` | 62, 53, 34 | 2..5 | one step per function |
| `responses/history.rs` | `StoredResponse::input_page` | 76 | 18 | cursor parsing, order and limit as helpers (nesting 6) |
| `responses/history.rs` | `ResponseHistory::open`, `insert_with_limit` | 63, 55 | 19, 9 | snapshot decode and entry check as functions |

## Limits gate and the legacy sites listed here (STRA-367)

The limits of this page are enforced by `scripts/check-limits.py` (rules, measures, allowlist and census:
`limits-gate.md`). The sites listed in the sections above and below are legacy that was moved verbatim: none of them
is in `limits-allowlist.json` today, because the allowlist is empty on the default base (the tip of the integration
branch) and the census total in `limits-baseline.json` already counts them. They become allowlist entries the moment a
change touches or relocates them (`scripts/check-limits.py --allowlist-add --reason ... --owner STRA-338`), with the
numbers below as the starting point. Measures are the gate's own (`?` and the boolean operators count, so complexity is
higher than the hand counts above):

| Gate key (path, name) | Lines | Complexity | Nesting | Wide lines | Listed in |
| --- | --- | --- | --- | --- | --- |
| `crates/leleka-runtime/src/backend/generate_mtp.rs` `generate_mtp_resume` | 250 | 70 | 4 | 0 | S5a |
| `crates/leleka-runtime/src/backend/generate.rs` `Generation::prefill_chunk` | 91 | 24 | 3 | 0 | S5a |
| `crates/leleka-runtime/src/backend/generate.rs` `generate` | 60 | 19 | 2 | 0 | S5a |
| `crates/leleka-runtime/src/backend/generate.rs` `Generation::step` | 55 | 10 | 2 | 0 | S5a |
| `crates/leleka-runtime/src/backend/generate.rs` `Generation::target_step` | 34 | 7 | 1 | 0 | S5a |
| `crates/leleka-runtime/src/backend/spawn.rs` `spawn_backend_configured` | 100 | 11 | 1 | 0 | S5a |
| `crates/leleka-runtime/src/backend/sources.rs` `verify_sources_parallel` | 42 | 1 | 3 | 0 | S5a |
| `crates/leleka-runtime/src/backend/proxy.rs` `Backend for Proxy::start_generation` | 44 | 10 | 1 | 0 | S5a |
| `crates/leleka-runtime/src/backend/validate.rs` `validate_handle` | 46 | 17 | 2 | 0 | S5a |
| `control-plane/src/responses/create.rs` `create` | 391 | 35 | 2 | 5 | S21 |
| `control-plane/src/responses/intake.rs` `prepare_input_tokens` | 99 | 9 | 2 | 0 | S21 |
| `control-plane/src/responses/intake.rs` `expand_images` | 62 | 7 | 2 | 1 | S21 |
| `control-plane/src/responses/intake.rs` `parse_request` | 53 | 6 | 1 | 0 | S21 |
| `control-plane/src/responses/intake.rs` `count_input_tokens` | 34 | 4 | 2 | 0 | S21 |
| `control-plane/src/responses/history.rs` `StoredResponse::input_page` | 76 | 21 | 6 | 0 | S21 |
| `control-plane/src/responses/history.rs` `ResponseHistory::open` | 63 | 25 | 3 | 0 | S21 |
| `control-plane/src/responses/history.rs` `ResponseHistory::insert_with_limit` | 55 | 12 | 2 | 0 | S21 |
| `crates/gateway-domain/src/responses/render.rs` `render_request_with` | 385 | 93 | 6 | 4 | S21 |
| `crates/gateway-domain/src/responses/trace.rs` `ResponseTrace::build_with_terminal` | 246 | 51 | 4 | 15 | S21 |
| `crates/gateway-domain/src/responses/validate.rs` `CreateRequest::validate` | 159 | 51 | 3 | 0 | S21 |
| `crates/gateway-domain/src/responses/harmony_conversation.rs` `conversation` | 142 | 42 | 5 | 0 | S21 |
| `crates/gateway-domain/src/responses/tool_calls.rs` `decode_generation_noted` | 72 | 11 | 5 | 1 | S21 |
| `crates/gateway-domain/src/responses/tool_calls.rs` `parse_output_items_with` | 35 | 6 | 1 | 0 | S21 |
| `crates/gateway-domain/src/responses/effort.rs` `reasoning_effort` | 39 | 13 | 2 | 0 | S21 |
| `crates/gateway-domain/src/messages/request.rs` `Request::into_responses` | 156 | 41 | 5 | 2 | S21 |
| `crates/gateway-domain/src/messages/reply.rs` `message` | 22 | 11 | 6 | 1 | S21 |

The wide lines the sections list (the `learned_main_lru` call of `load_moe_gates.rs`, the `*_EXECUTION` strings of
`config.rs`) are covered, when a change touches them, by the `width` number of the entry of their function, or by the
`<file>` entry when they are in a constant outside any function. `scripts/check-limits.py --report` prints the same
measures for the worst functions of the whole tree.