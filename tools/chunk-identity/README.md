# STRA-435: is the shipped prefill chunk bit-identical to 2048?

One console tool, the same procedure on Windows (the 3080 laptop, native) and on Linux (the 5090). It replaces the shell
driver and the three python helpers of the first attempt, which could not run on the Windows laptop at all. Process
starting, paths, environment variables, line endings and temporary files all go through the .NET libraries: no shell.

    dotnet build tools/chunk-identity
    dotnet run --project tools/chunk-identity -- --self-test

No PackageReference: the SDK alone builds and runs it, with no network.

## The runs

Four runs of the SAME capture, binary and configuration, two arms per process (a second stack in one process can fail to
open, and one model load then serves both arms). The chunk is set per ARM (`mode@CAP/BLOCK!tail0` in `LELEKA_REPLAY_ARMS`),
so nothing is reconfigured between the runs:

    p1: R1a = <shape>@<base>/<base>!tail0      R1b = <shape>@<shipped>/<shipped>!tail0     the shipped chunk against the baseline
    p2: R2a = <shape>@<shipped>/<shipped>!tail0  R2b = <shape>@<base>/<base>!tail0         the order reversed

which is the shipped chunk against 2048 twice, 2048 against itself once and the shipped chunk against itself once: the two
run-to-run floors. Every arm: `LELEKA_REPLAY_FORCE=1` (teacher forcing), `LELEKA_TRACE_LOGPROBS=16`,
`LELEKA_TRACE_PREFILL_R=1` (one residual hash per prefill chunk, already in the engine, off by default),
`LELEKA_BRINGUP_TRACE=1`, `LELEKA_PREFIX_TRACE=1`, `LELEKA_REPLAY_PREFIX_MIB` from the profile, `LELEKA_SPEC_ARMS` unset
(with spec arms the harness adds a warm-up pass, which doubles the prefill and moves the chunk boundaries of the measured
pass) and `!tail0` (the LOSSY route tail skip of the shipped 5090 profile forced off in every arm; the profile's
`LELEKA_ROUTE_TAIL_SKIP*` keys are also left out of the environment and reported as `# left off (lossy):`).

The shipped chunk comes from `prefill_capacity` of `--profile` (8192 on rtx5090-32g, 6144 on rtx3080-16g), the prefix cache
from its memory block, the GPU budget from `gpu_budget_bytes`. `--dry-run` prints the arms, the command line and the whole
environment without starting anything.

## 5090 (Linux, chunk 8192)

Run inside a holder job, so the sealed KAR memfd is inherited (`LELEKA_STRA169_KAR_FD`): the replay refuses to load the
model any other way.

    CARGO_BUILD_JOBS=4 cargo test --release --locked -p leleka-engine-qwen35-cuda --lib --no-run
    # the executable is the "executable" field of: cargo test --release --locked -p leleka-engine-qwen35-cuda --lib --no-run --message-format=json

    QC_BIN=<that executable> QC_CAP=/data/leleka-e2e/chunk-identity-stra435 QC_CAPTURE=night5-long-256k \
    QC_EXPERT_PROFILE=<the ranked profile the profile names> dotnet run --project tools/chunk-identity -- --steps smoke
    ... dotnet run --project tools/chunk-identity -- --steps run        # p1 then p2, each taking /data/leleka-e2e/gpu.lock
    ... dotnet run --project tools/chunk-identity -- --steps compare   # no GPU

One call with `--steps smoke,run,compare` does all of it. It refuses to start under 60 GiB available RAM
(`--min-ram-gib`), and waits up to 36 minutes for the GPU lock (`--lock-wait-seconds`, 0 waits as long as it takes).

## 3080 laptop (Windows native, chunk 6144)

Short runs: one request, a short forced tail, one step per sitting.

    set CARGO_BUILD_JOBS=4
    cargo test --release --locked -p leleka-engine-qwen35-cuda --features sm86 --lib --no-run --message-format=json
    # take the "executable" field; it is under target\release\deps\

    dotnet run --project tools/chunk-identity -- --laptop --gguf-ple --profile deploy/rust-runtime/profiles/rtx3080-16g.json ^
      --cap C:\leleka-e2e\chunk-identity-stra435 --capture night5-long-256k --count 1 --max-new 96 --bin <that executable> --steps smoke
    ... --steps run
    ... --steps compare

`--laptop` is the owner's safety protocol of 2026-11-13, read and written natively: the fairness flag
`.git\laptop-gpu-wanted.flag`, the lock `.git\laptop-gpu-run.lock` (the shared git directory, so every worktree sees the
same one), waiting while a cargo/rustc/link/lld-link build runs or Windows has less than 8 GB available, and a preflight
that refuses at a power limit below 100 W, at an active SW Power Cap or SW Thermal Slowdown, at performance state P5, at a
`BAD` turbo-watchdog status file or under 8 GB available. `--gguf-ple` sets `LELEKA_REPLAY_GGUF_PLE=1`: there is no sealed
memfd on Windows, so the PLE rows are read from the GGUF shard by the native reader.

## What is read afterwards (offline, on either machine)

* the four arms become passes 0..3 of one log (`merged.full`) for `scripts/quality/q_tail_gate.py --ref 0` and `--ref 1`,
  and one file per arm with its markers at pass 0 (`arms/<label>.full`) for `scripts/quality/q_pair.py`;
* the per-chunk residual table (`prefill-r.table.txt`) and the comparisons (`prefill-r.txt`): two runs of the same chunk
  must be equal chunk for chunk; two runs of different chunk sizes share no chunk, so only the shared chunk-edge rows are
  counted and no verdict is given for them;
* `q_tail_gate.py` and `q_pair.py` are called only when a python is found (`--python`, `QC_PYTHON`, else python3/python/py
  on PATH). Without one the tool says so and prints everything else; those two tools are not ported;
* the floors gate: the tool exits non-zero unless both run-to-run floors are identical, by every yardstick that was
  available (the residual hashes natively, the top-16 rows bit for bit through q_pair.py). A floor that is not identical,
  or a floor that could not be measured at all, means the machine cannot judge the chunk change and nothing is declared.

## What it cannot show

1. It is teacher-forced: the rows are the top-16 log-probabilities of forced rows, so the end-to-end task effect of a flip
   is not measured and tool-call integrity is not checked (no model session output).
2. The Original is not in it: it compares the shipped chunk with 2048, not either with vanilla Strata.
3. The shipped 5090 profile's LOSSY route tail skip is forced off in every arm, so the answer is the chunk effect at the
   non-lossy baseline, not the profile exactly as shipped.
4. The replay harness is not the daemon: it opens its own stack from the environment and takes the expert tier from
   `LELEKA_ORIGINAL_SERVE_EXPERT_*`. On Windows it loads through `LELEKA_REPLAY_GGUF_PLE=1` (no KAR archive at all), and the
   shipped 3080 profile's `kar_source: "file"` cannot be read by it at all, so every laptop number carries that deviation.
5. Chunk and prefix grid move together (grid = chunk, as shipped) unless `--grid` says otherwise. Chunk alone at a fixed
   grid is not covered.
6. One capture, one model, one repetition per pair. The Original's envelope (p99 0.22, max 0.43, flips 2.8 %) was measured
   on ~100-token prompts, and one flip in ~240 rows is 0.4 percentage points: a result near the line cannot be resolved
   without more rows or another capture.
7. It cannot separate a chunk-rounding difference from a machine fault. STRA-429's laptop evidence (3 of 40 at 2048, 2 of 30
   at the pin) means a laptop run can differ for a reason that is not the chunk; the two floors are what tell them apart.
8. PREFILL-R is the prefill path only, and per chunk it gives the aggregate plus the first and last row: two runs of
   different chunk sizes share no chunk, so cross-size residual identity is readable only at chunk-edge rows.
9. Decode-side repeatability, the other prefix-cache tail modes, expert placement and adaptation, and speed are not covered.
10. The third branch of the acceptance criterion (change the profile default, `leleka reconfigure --prefill-capacity 2048`)
    is a live-service action, not a measurement, and is not run here.