# Architecture tech debt (STRA-367)

Debt that a hexagonal step moved but did not remove. A line here names the file, the limit it misses, and what
removes it. The size and ratchet numbers themselves live in `architecture-baseline.json`.

Limits for new and changed code: function at most 30 lines, cyclomatic complexity at most 10, nesting at most 4,
line at most 120 columns, file at most 400 lines.

## crates/leleka-runtime `backend/` (STRA-338 S5a, S5b)

`backend.rs` (3797 lines) is a parent of 258 lines plus responsibility-named children. `serve_load` is decomposed
into `load.rs` (the order of the phases) and `load_admit`, `load_sources`, `load_identity`, `load_bind`, `load_cuda`,
`load_weights`, `load_moe`, `load_moe_gates`, `serve_loop`, `serve_generate`, `serve_run`, `serve_report`,
`serve_close`; all of them are inside the
limits except the one line named first. What was moved verbatim in S5a and is still outside the limits:

| Where | Misses | Removed by |
| --- | --- | --- |
| `load_moe_gates.rs`, the `learned_main_lru` constructor call | one line of 127 columns: the method name of `MoeWeightCache` is 119 characters | renaming the constructor in `qwen_forward/moe_weight_cache` (its own step) |
| `generate_mtp.rs` `generate_mtp_resume` | 250 lines, complexity 44 | splitting the MTP window loop into phases (engine-core step; GPU identity and A/B gates apply) |
| `generate.rs` `prefill_chunk`, `generate`, `step`, `target_step` | 90, 60, 55, 34 lines; complexity 14 and 10 | same step as above |
| `spawn.rs` `spawn_backend_configured` | 100 lines; recomputes the policy flags that `PolicyFlags::of` now owns | use `PolicyFlags::of`, split the owner hand-over |
| `spawn_optimized.rs` | seven factories of 32 to 39 lines repeating one precondition block | one `OptimizedSelection` check shared by the factories |
| `sources.rs` `verify_sources_parallel`, `read_ranked_expert_profile` | 42 and 51 lines | splitting the scoped verification and the profile read |
| `proxy.rs` `start_generation`, `validate.rs` `validate_handle` | 44 lines; 46 lines and complexity 14 | splitting the checks into predicates |
| `config.rs` | the `*_EXECUTION` identity strings are single lines of 120 to 200 columns | string continuation, with the golden digest test as the guard |

Process-wide state and reads that the policy file `architecture.json` counts and that this directory still holds:
`RECONFIGURING` and `INSTANCE` (process atomics that `config.rs` still owns, see S14 below), and the
`Box<dyn Backend>` returned by the factories (startup composition only). The `Instant::now()` sites of `generate*.rs`,
`utf8.rs`, `sources.rs` and `GPU_ORDINAL` moved in S14. The environment reads that were here (`LELEKA_ORIGINAL_SERVE_GGUF_PLE`, `LELEKA_PUBLIC_EVALUATION`) now read `Settings`
(S13, below).

`qwen_forward/moe_weight_cache.rs` gained three `pub(crate) use` lines (`AdaptiveWitness`, `LearnedMainWitness`,
`SharedPermanentWitness`) so the witness gates in `load_moe_gates.rs` can name the types; no code changed there.

## crates/leleka-runtime `settings/` (STRA-338 S13)

Production code in leleka-runtime no longer calls `std::env`. `settings.rs` holds the port (`EnvSource`, with the
`ProcessEnv` adapter and the `MapEnv` fixture) and `Settings`: the operator namespace (`LELEKA_*`, `STRATA_*`) is
captured once, the plain switches and numbers are typed fields of five topic structs (`serve`, `decode`, `memory`,
`kv`, `diagnostics`), and the parsers that report errors (conversation cache, PLE reader, expert tier, memory
governor, the speculative engine, adaptive config, NaN guard, sampler path) read the capture through
`Settings::env()`. Each topic has golden tests with a `MapEnv` (`settings/*_tests.rs`, `tier_env_tests.rs`,
`original_serve_engine/env_tests.rs`). The `env-read:leleka-runtime` ratchet is 1: `ProcessEnv::get_os` is the only
`std::env::var_os` left (`vars_os` in `entries_with_prefix` does not match the pattern). The ratchets now count
production code only: a file declared under a test cfg, and everything it declares, is skipped.

What is still outside the port, and why:

| Where | What | Removed by |
| --- | --- | --- |
| `settings::process()` | one `OnceLock<Settings>`: leaf code (the nine `driver_error` functions, the GDN/prefill switches, the serve loop traces) cannot take a parameter without threading it through hundreds of `map_err(driver_error)` calls; `LoadEnv::settings` carries it on the load path, the rest asks `process()` | injecting the settings (and the clock, S14) into the executors and the stack when the engine core is extracted (S19) |
| `leleka-cuda-driver` (76 reads, 96 keys) | the driver parses its own options (`OriginalStagerOptions`, `OriginalResidentOptions`, the draft vocabulary, `logpos_topk_from_environment` and others); runtime never calls them, the driver does | a settings crate below the driver (L1) that both crates use, then the same capture-and-topic move |
| `leleka-native-cpu-expert` (19), `leleka-gptoss` (6), `leleka-model-format` (5), `leleka-libc-shim` (4), `leleka-memory` (3), `leleka-deploy` (41), `strata-control` (19), `strata-desktop-core` (15) and the other CPU/iGPU/NPU crates | same pattern in their own crates; deploy sets the child's environment on purpose | follow-up steps per crate, after the settings crate exists |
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
decode loop, one reading per kernel or per miss: a clock parameter there is the engine-core step, S19); `load_clock.rs`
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
conversation manager and the prefix cache, the same S19 move as `settings::process()`), `serving_cells()` (30 reads of
one validated constant), the two `std::cell::OnceCell` fields (per-instance lazy cells that the pattern also matches),
`NO_TRIM_FILE`, `heap::OFF` and `TUNING` (environment caches that belong to the Settings follow-up).

Ratchets (totals over the workspace): `instant-now` 242 -> 209 (leleka-runtime 42 -> 17, leleka-memory 12 -> 1,
leleka-obs 0 -> 3 for the three adapters), `process-global` 267 -> 265, `dyn-trait` 215 -> 215. Functions this step
touched that were already over the limits and are not made worse: `Governor::with_parts` (35 lines, the old `new` had
34), `seed_residency` (34, as before), `guard_archive_extents`,
`residency_tick`, `telemetry::render`, the Original serve `generate` and `run`, `decode_phase`, `OriginalServeStack::open`.
Follow-ups: thread one clock and one memory handle through the engine core when it is extracted (S19), after which
`StackConfig::clock` and `LoadEnv::clock` become the generic parameter of the stack; a settings crate for the
environment caches above; `RECONFIGURING` and `INSTANCE` with a spawner object.
