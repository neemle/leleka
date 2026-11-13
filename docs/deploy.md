# One-command deployment: `leleka up`

**Windows 11:** `leleka.exe` (WSL2 bridge and native engine) is described in [`windows.md`](windows.md).

Written 2026-10-17 on branch `claude/deploy`; sections 1 and 4 re-checked for release 0.1 on 2026-11-03 (the acceptance run on the 5090 is in `docs/release/5090-v0.1-checklist.md` section 7). This page describes the deployment
tool `leleka` (crate `crates/deploy`, no Python at run time), what it does, every flag, and what was and was not run to
check it. Results are in [section 10](#10-what-was-run-and-what-was-not); nothing here is a performance or model-quality
claim. Background: [`rust-runtime-run.md`](rust-runtime-run.md) (the processes), [`model-assets.md`](model-assets.md) (the model
commands `leleka` drives), [`laptop-profile.md`](laptop-profile.md), [`sm86-assets.md`](sm86-assets.md),
[`delivery-gap-audit.md`](delivery-gap-audit.md) section 5 (the packaging gaps this closes in part).

## 1. Quickstart

Server (Linux x86_64, NVIDIA driver >= 595, systemd), as root, from the unpacked release:

```sh
tar -xJf leleka-VERSION-COMMIT12-5090-linux-x86_64.tar.xz && cd leleka-VERSION-COMMIT12-5090-linux-x86_64
sudo ./install.sh --assets /data/leleka        # preflight, fetch+verify, KAR archive, install, start, wait for ready
```

WSL2 laptop (RTX 3080 16 GB), as your user, in a terminal (WSL2 usually has no systemd):

```sh
./install.sh --assets ~/leleka --foreground    # keep the terminal open; Ctrl-C drains and stops
```

Both do the same thing, idempotently, and print the endpoint, model digest, GPU, the VRAM/RAM budget that was chosen, and the
log directory when the service answers `/ready`. Look first with `--dry-run`: it prints the preflight and the plan and changes nothing.

```sh
./bin/leleka up --dry-run --assets /data/leleka
```

This is charter goal G2 (`PROJECT_CHARTER.md` section 6): one command, GPU and memory plan chosen automatically, external model volume, readiness only after the model is loaded, orderly stop and restart of the worker, no Python at run time.
Its acceptance test (a clean Linux GPU node, driver installed, one command, no re-download after a restart) has **not** been run; section 10 lists what was.

Container: [section 7](#7-container-image). Build your own release: [section 8](#8-build-a-release-tarball).

## 2. What `up` does

| # | step | what happens | idempotency |
| --- | --- | --- | --- |
| 1 | preflight | driver >= 595, GPU architecture, VRAM free vs budget, RAM total/available, disk on each volume, WSL2 mounts, `libcublas.so.12`, `memfd_create`, ports, systemd, the six binaries | read-only; any FAIL stops before anything is changed |
| 2 | layout | state (0700), logs, run, stamps, assets | `mkdir -p` |
| 3 | binaries | copy `bin/*` to `PREFIX/bin`, SHA-256 checked against `MANIFEST.json` | skipped when identical; replaced by rename (safe for a running binary) |
| 3b | expert profile | the ranked VRAM expert tier's table `ASSETS/data/expert-profile.bin` (192 KiB, upstream Strata at the pinned commit): the upstream bytes are embedded in the `leleka` binary (`crates/deploy/data/expert-profile.bin`, MIT notice beside it) and written there on first start, so no network is needed; `--expert-profile-file PATH` installs your copy instead, and an https download from the pinned commit is only the fallback; SHA-256 `8f59b4aa...388975baf` is checked, the file is installed by rename, any other digest fails closed (a wrong file already there is moved aside, never deleted); `--no-expert-tier` is the explicit opt-out. Planned before the large downloads. `status`, `verify`, the ready summary and the supervisor log say `expert tier ON (sha256 ...)` or `WARNING expert tier OFF: reason` | skipped when the file has the pinned digest |
| 4 | cuBLAS 12 | uses what the host has; otherwise downloads the pinned NVIDIA 12.9.1.4 redistributable (SHA-256 pinned, resumable) into `PREFIX/lib/cublas` | skipped when `libcublas.so.12` and `libcublasLt.so.12` are found |
| 5 | secrets | two service tokens into `STATE/runtime.env` (0600), API key through `strata-next api-key init` | never rotated; only missing/invalid ones are created |
| 6 | model | `strata-next model fetch qwen-iq3-s` then `model verify` (resumable `.part` files, SHA-256) | stamped with size+mtime: skipped on re-runs unless `--reverify` |
| 7 | KAR archive | `strata-next model ensure-sharded-streamed qwen-iq3-s --levels 2` (level 2, the pinned 55,295,529,472-byte archive + provenance) | stamped; also checks the length the engine admits |
| 8 | MTP pack | `ASSETS/data/mtp-rt` must exist; `--mtp-pack` imports it from a directory or tarball | skipped when present |
| 9 | tokenizer | `model extract-tokenizer` from shard 1 | skipped when present |
| 10 | config | `leleka.json`, `daemon.json`, `strata.json`, `profile.json`, `runtime.env` | rewritten only when the content changes |
| 11 | service | systemd unit (system or user), `daemon-reload`, `enable`; none in foreground mode | rewritten only when the content changes; a changed unit restarts a running service |
| 12 | start / ready | start the unit (or run the supervisor in this terminal), poll `/ready` with the key, print the summary | an already ready service is left alone |

The archive step runs `ensure-sharded-streamed`, which fetches and verifies the shards itself, so on a first run step 6 is folded into
step 7 (the plan says so). The strict verification of an *existing* archive re-derives the 708 GB virtual F32 stream and is slow; a
machine that already holds the archive can pass `--trust-archive`: the archive is accepted when it has the pinned length and a
provenance file, and the engine checks its SHA-256 and every CRC against the pinned digest at each load anyway.

A failed run is resumable: fix the cause and run the same command; finished steps are skipped (downloads continue from `.part`).

## 3. The processes and files

```text
leleka run (supervisor, the systemd ExecStart or your terminal)
  |- seals the KAR archive into a memfd ONCE (memfd profile) -- or hands the engine a read-only file (file profile)
  |- leleka-daemon      gateway for the typed lifecycle, 127.0.0.1:18080
  |- leleka-inference   engine, gRPC 127.0.0.1:18766   (started through `leleka exec-inherit`, which passes the sealed fd)
  |- leleka-cli load-mtp qwen-iq3 qwen4exp-kar-ple-mtp-v1  -> wait for model_ready (the engine verifies shards + archive here)
  `- strata-next serve  public API (Responses, Chat, Messages, tools, ...), 127.0.0.1:8081, bearer key
```

```text
PREFIX/bin/{leleka,strata-next,leleka-inference,leleka-daemon,leleka-cli,leleka-seal-exec}   PREFIX/lib/cublas/
STATE/{leleka.json,daemon.json,strata.json,profile.json,runtime.env,api-key}   STATE/{logs,run/status.json,stamps,mtp-staging}
ASSETS/model/*.gguf  ASSETS/qwen-iq3-s-l2-v4.kar(.provenance.json)  ASSETS/data/mtp-rt/  ASSETS/tokenizer-assets/
```

Defaults: root gets `/opt/leleka`, `/var/lib/leleka/state`, `/var/lib/leleka/assets`; a user gets `~/.local/share/leleka`,
`~/.local/state/leleka`, `~/.local/share/leleka/assets`. Environment: `LELEKA_PREFIX`, `LELEKA_STATE`, `LELEKA_ASSETS`.
**Put `--assets` on the big volume**: about 140 GB (shards 83.6 GB + archive 55.3 GB); the first run needs that plus slack.

### The sealed KAR archive is made by the service

The engine accepts the archive only as a sealed memfd (regular, unlinked, pinned length, `WRITE|GROW|SHRINK|SEAL`). Until now an operator
tool (`kar_holder.py` / `seal_exec.py`, outside the repository) did that. `leleka run` now does it natively: it copies the archive into a
sealed memfd once (the whole 55 GB, or for `rtx5090-32g` only the 16.0 GB extents the serve path reads; large O_DIRECT blocks on many threads, so the copy leaves nothing in the page cache), keeps the descriptor close-on-exec in the supervisor, and hands a duplicate
to each engine start through `leleka exec-inherit` (standard input in, a descriptor number >= 3 out). An engine restart therefore does
**not** copy 55 GB again, and the API, the gateway and the CLI never see the descriptor. `leleka-seal-exec` still ships for manual runs.
`--kar-fd N` (on `up` and `run`) reuses a descriptor inherited from a parent that already holds one (a holder, a test harness): no second copy, and its RAM is not demanded.

The **file profile** (laptop) cannot afford 55 GB of shmem. `leleka-inference` gained `--kar-archive-file PATH --kar-provenance PATH`
(`InheritedKarArchive::open_read_only_file`, the form `docs/laptop-profile.md` measured in a bench): the archive stays an ordinary file;
it must be regular, single-link, owned by the service user and without write bits (`up` sets mode 0400). It is weaker than the seal (immutability rests on
the file system) and is selected only by that profile. The full SHA-256 and all CRCs are still checked at load.

## 4. Memory profiles

`--profile auto` (default) picks by the GPU `nvidia-smi` reports; `--profile NAME` or `--profile FILE.json` overrides it, and
`--gpu-budget-gib` / `--context-tokens` override single values. `leleka profiles` lists them, `leleka profiles show NAME` prints one to copy and edit.
The files live in [`deploy/rust-runtime/profiles/`](../deploy/rust-runtime/profiles/) and are embedded in the binary.

| profile | selected for | GPU budget | context | KAR archive | routed experts | RAM floor (total / available at start) | other |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `rtx5090-32g` | sm_12x, >= 30 GB VRAM | 32,819,404,800 B = 31,299 MiB (needs that much free at start: 31,299 of the 32,110 MiB an idle card reports; was 30 GiB, see [vram-footprint-5090](experiments/vram-footprint-5090.md)) | 262,144 | sealed **sparse** memfd (`memfd_extents: ple_only`): only the 16.0 GB of the archive the serve path reads (the PLE rows, 2 extents), holes elsewhere; read O_DIRECT, so no page-cache copy | `resident`: page-locked RAM copy (50.3 GB) | 100 GiB / 74 GB (113 GB for `memfd_extents: full`; 58 GB when `--kar-fd` supplies the archive) | one resident copy of every model byte in host RAM (`kar-sparse-memfd.md`) |
| `rtx3080-16g` | sm_80..119, 14-24 GB VRAM | 15 GiB (needs 14,500 MiB free; the `workstation` preset the owner runs lowers it to 13 GiB) | 262,144 (chunk and prefix-cache grid 6144, tail `prompt`) | read-only file | `mapped`: read-only mappings of shard 0 | 22 GiB / 10 GiB; advice `.wslconfig memory=40GB swap=8GB` | VRAM expert tier: `up` fetches `ASSETS/data/expert-profile.bin` (pinned SHA-256 `8f59b4aa...388975baf`; `--no-expert-tier` to run without); one `engine_env` pin (`LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no`); see the laptop paragraph below |
| `rtx5090-32g-file` (experimental, never auto-selected: `--profile rtx5090-32g-file`) | none (explicit name only) | as `rtx5090-32g` | 262,144 | read-only file (`kar_source: file`; no memfd, no holder; start reads about 1 MB of it when its verification stamp is current) | `resident` | 64 GiB / 62 GB (the 55 GB archive is page cache, not a charge) | as `rtx5090-32g` except an explicit `prefix_cache_mib` 6144; [`kar-file-source.md`](kar-file-source.md): what the file form reads, its integrity guarantees, the A/B (`scripts/e2e/decode/kar-file-ab.sh`, not run) |
| `rtx5090-32g-gguf-ple` (experimental A/B arm, never auto-selected: `--profile rtx5090-32g-gguf-ple`) | none (explicit name only) | as `rtx5090-32g` | 262,144 | **no KAR archive** (`kar_source: none`): not required, checked, sealed or passed; the engine loads `qwen4exp-native-mtp-v1` and reads the PLE rows from GGUF shard 1 (page cache, `LELEKA_PLE_DIRECT=0`) | `resident` | 64 GiB / 62 GB (the 28.8 GB PLE table is page cache) | as `rtx5090-32g` except an explicit `prefix_cache_mib` 6144, no memfd lock/heal; `--kar-fd` is refused; [`experiments/kar-off-ab-5090.md`](experiments/kar-off-ab-5090.md): the paired speed and quality A/B against `rtx5090-32g` (no claim before that page says so) |

**Expert tier layout (owner decision 2026-11-12).** The three 5090 profiles (`rtx5090-32g`, `-file`, `-gguf-ple`) set `LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no` (the VRAM tier is filled in global rank order, not with the same quota per layer) and `LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.65` (share of the misses that go over PCIe) as `engine_env` keys; both appear in the `engine environment` line of `leleka up` and in `leleka-serve meta: config` (`expert_per_layer=0`, `pcie_frac=0.65`). Paired 5-pair group A/B on release 02c784249a7e at the 256k configuration: decode +8.2 % (95% CI +6.5..+9.9), ms/round -7.2 %, minimum free VRAM 478 MiB, 0 OOM; it is a placement-class change (the CPU and the GPU round an expert differently), see `docs/experiments/step-ledger.md` H4. `rtx5090-32g-gguf-ple` differs from `rtx5090-32g` only in the PLE source (GGUF shard 1, 28.8 GB, page cache, instead of the KAR table of 16.0 GB): the routed experts (GGUF shard 0, IQ3_S, 2.047 MB each) and the PCIe traffic per round (at most 144 MB on this layout) are the same. The laptop profile `rtx3080-16g` is unchanged. To get the previous layout set `LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes` and `LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.45` in a copy of the profile (`--profile FILE.json`).

**Route tail skip, LOSSY, on by default in the 5090 profiles (owner decision 2026-11-13).** The three 5090 profiles (`rtx5090-32g`, `-file`, `-gguf-ple`) set `LELEKA_ROUTE_TAIL_SKIP=7` and `LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED=100` as `engine_env` keys (the only two `LELEKA_ROUTE_` keys the profile allow-list lets through, `crates/deploy/src/profile/profile_limits.rs`). Semantics: a missed expert (not in the VRAM tier) that every token of the verify window routes at rank 7 or lower is neither copied over PCIe nor computed on the CPU, and its weight is not renormalised, so THE OUTPUT CHANGES (the same shipped default as vanilla Strata 0.2.x, rank 7). The skip applies while less than `MAX_CACHED` percent of all experts are in VRAM (100: always, on this card the tier holds about 50 %). The engine says so in `engine.log`: `leleka-serve: EXPERIMENTAL route tail skip is ON (LELEKA_ROUTE_TAIL_SKIP=7, ...% of the experts in VRAM)`, and both keys are in the `engine environment` line of `leleka up`. Gate evidence (release 83bdd85bb482, real Codex CLI, 3 repetitions per arm, `docs/experiments/codex-compare-speed-gap.md` "Lever 7 gate"): CRM decode 211.0 tok/s against 184.2 (+14.5 %), CRM wall -15 %, CRM rounds -11 %, ttt decode 202.6 against 181.7 (+11.5 %), ttt rounds +39 % (one 49-round session, the median equals the baseline), relaxed CRM acceptance 56/56, 56/56, 55/56, ttt 14/14 x 3; logit gate 3.6 % argmax flips against the Original's own envelope of 2.8 %. The gate was assessed and its open points (the logit envelope 3.6 % against 2.8 %, the ttt round growth, n = 3) were overridden explicitly by the owner on 2026-11-13; this is the one recorded exception to the rule "no lossy default before its quality gate passes" (`AGENTS.md`), logged as row H9 of `docs/experiments/step-ledger.md` and in plan stage 6f. Confirmation on the package built from main 945fc44f32fb with the default profile and no shell exports (3 CRM + 3 ttt): CRM decode 214.2 tok/s, wall 406.8 s, accepted 56/56 x3 under the relaxed and 55/56 x3 under the strict checker; ttt decode 211.2 tok/s, 14/14 x3 (`docs/experiments/codex-compare-speed-gap.md`, "Lever 7 as the 5090 default"). The laptop profile `rtx3080-16g` is unchanged (tail skip off). To turn it off set `LELEKA_ROUTE_TAIL_SKIP=0` (in a copy of the profile, `--profile FILE.json`, or as an operator `engine_env` value) or remove the key.

**Tier swap bursts, on by default in the 5090 profiles (owner decision 2026-11-13, placement class).** The three 5090 profiles (`rtx5090-32g`, `-file`, `-gguf-ple`) set `LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2` and `LELEKA_ORIGINAL_SERVE_ADAPT_SWAPS=48` as `engine_env` keys (both under the allowed `LELEKA_ORIGINAL_SERVE_` prefix); both appear in the `engine environment` line of `leleka up`. What it does: the adaptive expert tier swaps up to 48 experts every 2 rounds instead of up to 96 every 4 rounds (the engine's own defaults, `ADAPT_EVERY` 4 and `ADAPT_SWAPS` 96 when the keys are absent): the same swap throughput per round in bursts of about 1.65 ms that fit under the draft chain, so the host waits less for the copies. Evidence (stage 6c, release 83bdd85bb482, 67k replay, `docs/experiments/host-round.md` sections 5 and 6): swap wait (`round.apply_pending`) 0.351 -> 0.098 ms per round, paired decode +1.53 % (95% CI +0.26..+2.79, 3 blocks). Quality gate: it is a placement-class change (which experts sit in VRAM), judged by the control-relative rule of H4 on the teacher-forced 256k session. Against the worst of three ordinary controls (PCIe share 0.35 / 0.55 / 0.75) it passes: limits p99 0.2745, max 1.027, flips 2.31 %; variant 0.1915 / 0.796 / 1.73 %. It did NOT pass against the single 0.55 control alone (max 0.796 against 0.497); the owner accepted this explicitly (judged against the worst ordinary control, as for the PCIe 0.65 default). The tier cadence allocates no VRAM, so the 256k free-VRAM floor of H4 does not apply. The laptop profile `rtx3080-16g` is unchanged. To turn it off set `LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=4` and `LELEKA_ORIGINAL_SERVE_ADAPT_SWAPS=96` (the previous defaults, in a copy of the profile with `--profile FILE.json`, or as operator `engine_env` values) or remove both keys. Row H4 and the 6c paragraph of `docs/experiments/step-ledger.md` record the decision.

**The laptop profile `rtx3080-16g` and the 5090 defaults (audit 2026-11-13, `docs/laptop-profile.md` "Update 2026-11-13").** None of the 5090 `engine_env` defaults is copied to the 3080 laptop except a pin of the expert tier layout, `LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no` (the engine's own default, global rank fill). Not applied: `PCIE_FRAC=0.65` (a pageable mapped bank pays more for PCIe copies than the CPU pool does: measured 25-29 % slower on this laptop with a share set), the swap bursts and `PLE_ON_CHAIN` (their gain is 0.1-0.25 ms of a 18 ms 5090 round; the laptop round is 130-240 ms), and every `LELEKA_SM120_*` / `LELEKA_DRAFT_FUSED_COMMIT` switch (inert below compute capability 12: `Sm120Switches::resolve`). `LELEKA_DRAFT_CHECK_MERGE` and `LELEKA_SM120_ATTN_DAILY_MTP` are not gated by the card and have no sm_86 companion PTX, so `Profile::validate` refuses them in a profile whose card window ends below sm_120. The LOSSY route tail skip is an opt-in for the laptop (copy the profile, add `LELEKA_ROUTE_TAIL_SKIP=7` and `LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED=100`, pass `--profile FILE`); there is no quality gate for the laptop's small tier and it is not in the shipped profile. Under WSL2 the planner now caps the CPU expert workers at the physical cores minus one (7 on the i9-11900H, as on native Windows; it was 12 under `workstation`).

Both profiles also carry a `memory` section (prefix cache `auto`, soft/hard floors 4096/2048 MiB, reserve, lock and heal of the sealed memfd): the engine sizes its caches from the memory left after the fixed footprint, sheds and refuses under pressure, and refuses to start with numbers when the footprint does not fit ([`memory-safety.md`](memory-safety.md)). The unit sets `LimitMEMLOCK=infinity`, which is what lets the lock keep the 55 GB memfd out of swap.

Both profiles run `--backend-mode original` and the level-2 archive; the routed-expert bank must be admitted before the Original stack opens, which `leleka-inference` now does from `--expert-source resident|mapped` (see section 10, finding 1). They select documented switches only (budget, context, archive form, the
`LELEKA_ORIGINAL_SERVE_*` environment); they are **not** tuned, not quality-gated and carry no speed claim. A GPU that fits neither
(a 24 GB 4090, say) gets an error that names the way out: write a profile file. Fields: see `crates/deploy/src/profile.rs`
(`gpu_budget_bytes`, `context_tokens`, `prefill_capacity`, `kv`, `kv_resident`, `prompt_cache`, `kar_source`, `min_*`, `engine_env`
restricted to `LELEKA_ORIGINAL_SERVE_*`, `LELEKA_SM120_*` and `LELEKA_CHAIN`, plus the two exact keys `LELEKA_ROUTE_TAIL_SKIP` and `LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED`); unknown fields are refused.

One binary serves both architectures: the sealed sm_120 PTX is used as is on Blackwell, and the build with `--features sm86`
(every release) swaps in the sm_86 companion PTX on 8.6 <= cc < 12.0 cards ([`sm86-assets.md`](sm86-assets.md)). Preflight reads `MANIFEST.json` and refuses a
binary built without `sm86` on such a card. All PTX is embedded in the binaries (the release also ships the files and a `SHA256SUMS` for audit).

## 4b. Resource presets

`leleka up` computes what the runtime takes of the host (`crates/deploy/src/resources.rs`, a pure function of the probed host facts and the profile), prints it, and bakes it into `leleka.json` (the profile's budget and floors, and `LELEKA_ORIGINAL_SERVE_CPU_WORKERS`). Two presets:

| | `dedicated` (default) | `workstation` |
| --- | --- | --- |
| purpose | the host belongs to the runtime | Docker, agents and the IDE share the machine |
| CPU expert workers | `min(cores - 2, 15)` | `min(cores - leave, 15)`, leave 4 cores (8 above 16 cores) |
| host RAM kept free | the profile's governor floors (server: soft 4 GiB, hard 2 GiB) | soft floor 8 / 12 / 16 GiB (hosts under 32 / under 64 / from 64 GiB RAM), hard floor half of it; the profile's floors are only raised. The governor sheds the prefix cache first, then refuses new requests with 503 `memory_pressure` |
| VRAM | the profile budget | `min(profile, free - 2 GiB)` rounded down to GiB; the expert tier is sized from what remains |

The native expert pool takes at most 15 workers. **Measured cost of the preset on the 5090** (job 9p0, tic-tac-toe replay, 16 requests, 2 repeats, fixed window): default (30 GiB, 15 workers) 139.8 tok/s; 8 workers alone 136.4 (-2.4 %); 8 workers and a 27 GiB budget 119.6 (-14.5 %). **Host RAM of the server profile (live check plat-reconf-live):** the 121 GiB server holds the 51.5 GiB sealed archive and an engine with a fixed footprint of 53.5 GiB (the page-locked copy of the routed experts and the pools), which leaves 12-13 GiB available while it runs. The `workstation` preset asks the governor for 16 GiB plus its 2 GiB reserve, so on that host it is not reachable in the resident form: the planner now says so (and `leleka up` falls back to the mapped form, `leleka reconfigure --preset workstation` refuses and points to `leleka up`). A host with 192 GiB or more has room for it. The VRAM taken from the expert tier is what costs (about 4 % per GiB), so the workstation margin is 2 GiB, not more, and the workers are capped at 15 rather than 8. If the workstation target cannot be met (less than half of the profile's VRAM budget would remain) the preflight fails with the numbers; a RAM shortfall does not fail: when the pinned form (sealed archive plus engine, about 58 GiB on the server) would leave less than the free target, `up` switches the profile to the mapped form of the laptop profile: the archive stays a read-only file and the experts are memory-mapped from SSD/HDD, with `available - target - 8 GiB` of experts page-locked (`resident_budget_gib`, 0 on a small host). It prints a warning, because decode is slower than with everything in RAM. The same fallback applies to `dedicated` when the host cannot hold the pinned form at all. `--gpu-budget-gib` and explicit profile fields win over the preset.

## 4c. What the runtime reports (`leleka status`)

The engine samples itself once a second and records every request (`crates/leleka-memory/src/telemetry.rs`). The document travels
gRPC `Snapshot.telemetry_json` -> the gateway -> `GET /v1/status` `machine` -> `leleka status` (also `--json`):

| block | figures |
| --- | --- |
| `gpu` | utilisation %, memory-bus %, VRAM used/total, power, SM clock, temperature, board name (NVML, loaded with `dlopen`; where `libnvidia-ml` cannot be loaded, WSL2 and containers, the engine polls `nvidia-smi` instead, at most every 2 s; absent when neither exists) |
| `ram` | host total/available, engine resident and pinned, swap in use |
| `cpu` | engine CPU in busy cores (of the cores this process may use), whole-system busy % |
| `throughput` | prefill tok/s (last request, running average, lifetime) and decode tok/s (same, plus the live rate of the request in flight) |
| `cache` | requests and how many reused a checkpoint, prompt tokens reused of all, the last request's reused/prompt tokens |
| `context` | tokens live in the session, the configured maximum, percent used; `phase` idle/prefill/decode; `request` (prompt and generated tokens, seconds) while one runs |

Prefill rate counts the tokens actually prefilled (prompt minus reused). Rates are `null` until a request has been measured.

## 4d. Changing the runtime settings (`leleka reconfigure`)

The engine can be re-initialised while it runs: it closes its serve stack and opens a new one with other settings, **without reloading the
weights, the CUDA context or the sealed archive** (**7 s** on the 5090 instead of the 3-5 minute start, live job 9r1). The call waits for the request in flight; requests that arrive meanwhile wait in the
gateway queue. If the new stack cannot open (for example the VRAM
does not hold a larger context) the previous settings are reopened and the call answers `reconfigure refused: ...; the previous settings are back`.

```sh
leleka reconfigure --context-tokens 131072 --prefix-cache-mib 20480 --prefix-cache-tail reply --cpu-workers 8
leleka status            # prints "settings in force" with the engine telemetry
```

| setting | meaning | note |
| --- | --- | --- |
| `--context-tokens N` | context length (prompt plus output of one request) | 1..262144; bounded by the VRAM left for the K/V window |
| `--prefill-capacity N` | prefill chunk (256 ... 8192) | 8192 prefills a cold 100k prompt about twice as fast as 2048; takes VRAM from the expert cache. The `rtx5090-32g` profile ships 8192 (with `--prefix-cache-block 8192`): 256k session TTFT sum 131 s at 2048 against 55-60 s |
| `--kv-resident N` | K/V cells per layer kept in VRAM | fixed for the life of the process: only the value in force is accepted (a different one needs a restart; 9r1 showed the engine refuses it) |
| `--prefix-cache-mib auto\|off\|N` | host-RAM budget of the cross-session prefix cache | `off` drops the cache |
| `--prefix-cache-tail off\|prompt\|reply` | request-end checkpoints | `docs/prefix-cache.md` |
| `--prefix-cache-block N`, `--prefix-retention-min N` | block / grid size, minutes an idle session is kept | |
| `--cpu-workers N` | CPU expert workers (1..=15, the native pool's limit; the engine default is 15) | the resources the engine takes on the host |
| `--spec-min-p P` | draft-probability floor | |

The same call is `POST /v1/reconfigure` with the JSON document (`{"context_tokens": 131072, ...}`; same bearer key; the answer carries the
effective settings) and gRPC `Runtime.Reconfigure`. The prefix cache is rebuilt empty (its host images belong to the old stack), so the
next request of every session reads its prompt again once.

**Keeping a change (`--persist`).** Without it a change lasts until the service restarts. With `--persist` the supervisor also writes the
result into `STATE/leleka.json` (profile fields: `context_tokens`, `prefill_capacity`, `kv_resident`, `spec_min_p`,
`memory.prefix_cache_{mib,tail,block}`, `memory.prefix_retention_min`, and `engine_env.LELEKA_ORIGINAL_SERVE_CPU_WORKERS` for the workers) and
regenerates `strata.json`, so a restart of the service, and a restart of a crashed engine, start with the new numbers. The file written is the
configuration in force, so a change made earlier without `--persist` in the same service life is written with it. With no supervisor running
the file is edited directly.

**Budget and preset: restart in place.** The VRAM budget and the resource preset are fixed when the CUDA context is created, so the running
engine cannot reopen them. `leleka reconfigure --gpu-budget-gib 24 --preset workstation` (either alone, plus any runtime settings and
`--persist`) hands the request to the supervisor (a small file in `STATE/run/`, answered in `reconfigure-result.json`), which

1. checks it with the resource planner (`resources.rs`) without disturbing the service, and refuses what cannot work even with the engine gone
   (a budget above the card, the workstation preset on a card that is mostly taken, an explicit budget the preset cannot give, an invalid
   runtime setting, a host too small to keep the sealed archive and the preset's free memory at once);
2. stops the engine process (SIGINT, then SIGKILL after the grace period) and checks again against what the host really has free;
3. starts the engine again with the new numbers (`--gpu-budget`, the preset's CPU workers and RAM floors, the runtime settings), handing it the
   sealed archive descriptor the supervisor still holds (no second 55 GB copy, no second hash: the first engine already verified this memfd),
   and loads the model (minutes);
4. keeps the gateway and the API in their processes and on their ports; requests that arrive during the restart see `/ready` 503. With
   `--persist` and a new context the API process is restarted too (seconds), because `strata.json` carries the context it advertises.

If the planner refuses after the stop, or the new engine does not come up, the previous settings are started again and the call answers
`... ; the previous settings are back` with a non-zero exit. A request that equals what is in force is answered at once. A planned restart does
not count against the crash-restart limit. The planner needs the supervisor to hold the archive (`kar_source: memfd`) and refuses a plan that
would switch the installation to the file-backed form: `leleka up` decides that. Going back from `workstation` to `dedicated` restores the
profile as `up` resolved it (`base_profile` in `leleka.json`, written since this feature; an older file can leave `workstation` only through
`leleka up --preset dedicated`).

## 5. Flags

`leleka up [OPTIONS]` (also accepted by `preflight`, `status`, `down`):

| flag | meaning |
| --- | --- |
| `--dry-run` | print preflight and plan (and the exact engine command); change nothing; exit 1 if a check fails or a step is blocked |
| `--json` | machine-readable plan / summary on stdout (logs stay on stderr) |
| `--profile auto\|NAME\|FILE` | memory profile |
| `--gpu N` | CUDA device ordinal (default 0) |
| `--assets DIR` `--state-dir DIR` `--prefix DIR` | the three roots (section 3) |
| `--bin-src DIR` | where the six binaries come from (default: the directory of `leleka`, i.e. the release `bin/`) |
| `--mode auto\|system\|user\|foreground\|none`, `--foreground` | `auto`: root with systemd -> system unit; a user with a systemd user session -> user unit; otherwise foreground. `none` prepares and starts nothing |
| `--service-user NAME` | system unit only: the account the service runs as (default `leleka`, created with `useradd --system`; state and assets are chowned to it) |
| `--api-port` `--engine-port` `--daemon-port` | ports (defaults 8081, 18766, 18080) |
| `--api-bind IP` | API listen address, default `127.0.0.1`; `0.0.0.0` only inside a container whose port is published to the host's loopback or tunnelled (the bearer key is the only protection, no TLS). The engine and gateway are always loopback |
| `--preset dedicated\|workstation` | how much of the host the engine takes (env `LELEKA_PRESET`, section 4b; recorded in `leleka.json`) |
| `--gpu-budget-gib N` `--context-tokens N` | override one profile value |
| `--no-fetch` | never download or build; require verified files to exist |
| `--reverify` | ignore the stamps and hash everything again |
| `--trust-archive` | accept an existing pinned-length archive + provenance without the strict re-derivation (section 2) |
| `--mtp-pack PATH` | import the MTP pack (directory or `.tar/.tar.gz/.tgz/.tar.xz`, sub-directories searched) |
| `--expert-profile-file PATH` / `--no-expert-tier` | install the ranked expert table from this copy of the upstream `data/expert-profile.bin` instead of the embedded one (the pinned digest is still required) / run without the VRAM expert tier (much slower; reported as OFF) |
| `--cublas-dir DIR` / `--no-install-cublas` | use this CUDA 12 cuBLAS / fail instead of downloading it |
| `--kar-fd N` | an already sealed archive descriptor inherited from the parent (foreground or `--mode none` only) |
| `--timeout-s N` | wait this long for `/ready` (default 3600) |

Other commands: `leleka verify` (full parallel hash of shards and archive, renews the stamps; section 6b), `leleka preflight` (checks only, exit 1 on FAIL), `leleka status` (cheap: no GPU probe; exit 0 only when ready; this is the container health check),
`leleka down` (stop the systemd unit), `leleka run --config STATE/leleka.json [--kar-fd N]` (the supervisor), `leleka profiles [show NAME]`.
`HF_TOKEN` in the environment is used only by `model fetch`, is sent only to `https://huggingface.co`, is removed from every child the supervisor starts, and is never printed or written.

## 6. Operating it

* systemd: `systemctl status leleka`, `journalctl -u leleka -f` (user unit: add `--user`; run `loginctl enable-linger USER` to start without a login). The unit has
  `Restart=on-failure` with `RestartSec=30` growing to 10 minutes (`RestartSteps`), no start limit, and no restart after exit code 2 (configuration). The unattended
  server setup (hardened unit, install script, lab mode) is in [`unattended.md`](unattended.md).
* The supervisor restarts a dead engine with the same sealed descriptor and loads the model again, waiting 5 s, 10 s, 20 s ... (at most 300 s) between attempts;
  a start that fails counts as an attempt; after 6 in a row (the counter resets after 10 ready minutes) it exits 1 and systemd starts everything afresh. A hung engine is
  found by the health check (`GET /metrics` every 10 s) and killed; see `unattended.md` section 5. The API process stays up and answers not-ready meanwhile.
  A dead gateway (3) or API (5) is restarted too.
* `SIGTERM`/`SIGINT` drain: the API first (`shutdown_grace_s` 10), then the gateway and the engine (both handle SIGINT only, so the supervisor sends SIGINT), then SIGKILL after the grace.
* Logs: `STATE/logs/{leleka,engine,gateway,api,install}.log`; the supervisor copy-truncates any log past 16 MiB every 10 s and keeps 3 generations (`logs` in `leleka.json`).
  Status: `STATE/run/status.json` (`phase`: sealing, starting_engine, loading, starting_api, ready, engine_restarting, draining, stopped, failed; also uptime, restarts and
  their reason, the health judgement, log volume; rewritten every 30 s). `leleka status` renders it, `leleka verify --quick` checks the installation without reading the model.
* Use it: `curl -H "Authorization: Bearer $(cat STATE/api-key)" -H 'content-type: application/json' -d '{"model":"qwen-iq3","input":"hello","max_output_tokens":32}' http://127.0.0.1:8081/v1/responses`.
  Remote clients: an SSH tunnel. Known limits of this API-over-engine path (4096 output tokens, 256 generations per engine epoch, no image input) are in [`api-over-rust-engine.md`](api-over-rust-engine.md).

## 6b. Fast restarts: where a cold start went and what was changed

A start used to hash 83.6 GB of shards and the 55 GB archive one after the other, each in a single thread that alternated
`read` and `update` (laptop, cold: shard 0 115-134 s, shard 1 64-96 s, archive 95-181 s; 265-400 s in all, 100-215 s of it system time in
`read`). Every engine now prints `leleka-load-time phase=... seconds=... total=...` lines on stderr (`STATE/logs/engine.log`), and
`leleka-inference --verify-only` runs just the source verification (no CUDA) so that phase can be measured anywhere.

| change | where | effect |
| --- | --- | --- |
| shard 0, shard 1 and the archive are verified at the same time | `backend.rs` `verify_sources_parallel`; refusals consumed in the old order (shard 0, shard 1, binding) | wall = the slowest file, not the sum |
| a reader thread keeps 6 x 8 MiB chunks ahead of the hasher (`pread`, `FADV_SEQUENTIAL`, recycled buffers) | `model-format/src/readahead.rs`, used by `VerifiedGgufFile::open` and the archive scan | I/O and hashing overlap |
| archive scan: SHA-256 on one thread, per-section CRC-32 on another | `kar.rs` `verify_integrity_pipelined`; same verdicts and precedence (SHA mismatch before CRC failure), tested against the stream scan | the 55 GB pass costs the slower of the two |
| **verification stamps**: a file that matched its pinned digest and is unchanged (device, inode, size, mtime, **ctime**) is not hashed again | `model-format/src/verify_stamp.rs`, `leleka-inference --verify-stamps DIR` (the supervisor passes `STATE/stamps/engine`) | a restart hashes nothing that did not change |
| the supervisor copies the archive into the memfd with 32 threads reading 8 MiB `O_DIRECT` blocks (`model-format/src/bulk_read.rs`) and checks that the source did not change while it was copied | `sealed.rs` `seal_file_report` | 55 GB cold in 153 s on the 5090 server instead of 6-33 min (`unattended.md` section 4) |
| a sealed memfd that this supervisor already had verified (an earlier engine) or that was copied from a file whose `kar-source` stamp matched is not hashed again: `--kar-attested-by-stamp` | `supervisor.rs`, `verify_stamp::set_attested_archive` | engine restarts and service restarts skip the 55 GB hash |
| on the first start, a CPU-only `--verify-only` hashes the shards while the supervisor fills the memfd | `supervisor.rs` `spawn_shard_preverify` | the two big reads overlap |
| `leleka verify` | `app.rs` | hashes shards and archive in full, in parallel, renews every stamp |

Stamp rules (fail closed). A stamp is one line per (kind, pinned digest) in a directory that must be owned by the service account and closed to
group and others; any difference in any field, an unreadable, malformed or extra-long stamp, a symlink, or a stamp directory that is not private means
"hash in full". `ctime` changes on every write, truncate, chmod, chown and rename and cannot be set from user space, so a rewritten file does not match even
when its `mtime` is restored (unit-tested). A stamp is recorded only if the file's identity is the same before and after the full hash, and it is keyed by the pinned
digest, so it never replaces the pin. A changed file is hashed in full and refused if it no longer matches. What a stamp cannot defend against is someone who can write both the stamp
directory and the model file as the service account; that account also owns the archive the engine maps. `--verify-rehash` / `leleka verify` ignore existing stamps; `"verify_stamps": false` in
`STATE/leleka.json` turns the whole mechanism off (every start hashes everything, in parallel).

Measured so far (CPU-only `--verify-only`, laptop i9-11900H, WSL2 ext4, shards and archive evicted from the guest page cache first; the host may still cache the virtual disk):

| run | shard 0 | shard 1 | archive | wall |
| --- | --- | --- | --- | --- |
| before: sequential, `read` + `update` in one thread | 115 s | 64 s | 95 s | 265 s (a first run with a colder host cache: 400 s) |
| after: parallel + read-ahead, no stamps | 74 s | 57 s | 74 s | 72 s |
| after: parallel, second sample (warmer host cache) | 47 s | 28 s | 47 s | 45-51 s |
| after: stamps current | 0.02 s | 0.01 s | 0.00 s | 0.02 s |

The laptop reads at about 1 GB/s at best; the 5090 server numbers are in the holder jobs `9g1`-`9g6` (section 10).

## 7. Container image

[`deploy/Containerfile.rust-runtime`](../deploy/Containerfile.rust-runtime): Ubuntu 24.04 (glibc 2.39, the floor of the binaries) + the six binaries + cuBLAS 12.9.1.4
(downloaded by BuildKit with `ADD --checksum`, only `libcublas.so.12*` and `libcublasLt.so.12*` kept) + the manifest/provenance. The sealed PTX is inside the binaries; `ldd` shows only libc, libm
and libgcc_s, and the engine `dlopen`s `libcuda.so.1` (injected by the NVIDIA Container Toolkit) and `libcublas.so.12`. Not in the image, by design: the model, the driver, any secret. Non-root (uid 10001), volumes `/models` and `/state`,
`HEALTHCHECK` = `leleka status`.

```sh
tar -xJf leleka-VERSION-linux-x86_64.tar.xz && cd leleka-VERSION-linux-x86_64
docker build -f /path/to/repo/deploy/Containerfile.rust-runtime --build-arg VERSION=VERSION -t leleka-runtime:VERSION .
# pin the base for a release:  docker buildx imagetools inspect ubuntu:24.04   then   --build-arg BASE=ubuntu:24.04@sha256:...

docker run -d --name leleka --gpus all --restart unless-stopped \
  -v /data/leleka-models:/models -v leleka-state:/state -p 127.0.0.1:8081:8081 \
  leleka-runtime:VERSION            # default command: up --foreground --no-install-cublas --api-bind 0.0.0.0
docker logs -f leleka               # first start: hours (download, verification, archive build); later starts: minutes
docker exec leleka cat /state/api-key
```

The memfd profile needs the host to give the container ~60 GB of RAM (no `--memory` below that; memfd is shmem charged to the container, not limited by `--shm-size`). Docker's default seccomp
profile allows `memfd_create`. Build is not run in CI; see section 10 for what was checked.

## 8. Build a release tarball

On Linux/WSL, from a tree with the toolchain pinned by `rust-toolchain.toml` (no CUDA toolkit is needed; the PTX is checked in):

```sh
cargo build --release --locked -p strata-desktop-core --features sm86 \
  --bin leleka-inference --bin leleka-daemon --bin leleka-cli --bin leleka-seal-exec
cargo build --release --locked -p strata-control --bin strata-next
cargo build --release --locked -p leleka-deploy --bin leleka

# provenance is made where git exists (an exported tree has no .git); the tree must be clean or --allow-dirty marks it
python3 scripts/package-release.py provenance --repo . --out provenance.json
python3 scripts/package-release.py package --repo . --target-dir target --provenance provenance.json --out dist
```

`dist/leleka-VERSION-COMMIT12-linux-x86_64.tar.xz` (+ `.sha256`) contains `bin/` (six binaries), `share/leleka/ptx/{sm_120,sm_86}` (the sealed PTX and `SHA256SUMS`), `share/leleka/{profiles,templates,docs}`,
`MANIFEST.json` (version, commit, `features`, SHA-256 of every binary, rustc/glibc of the builder), `PROVENANCE.json`, `SHA256SUMS` for every file, and `install.sh`. `--no-ptx` omits the PTX files (they are embedded anyway);
`--with-cublas DIR` bundles cuBLAS (NVIDIA's redistribution terms apply).
`PROVENANCE.json` records the git commit, whether the tree was dirty (and a digest of the diff), the `Cargo.lock` digest, and for `engine/strata`: the upstream URL and commit from [`upstream.md`](upstream.md),
the subtree tree id, the import commit, every later commit touching the subtree, and the diff since import (shortstat + digest). The diff against the upstream tree itself is computed only when the upstream commit is present
in the repository (`git fetch strata-upstream`); otherwise the record says so. `engine/strata` is not modified by this work.

## 9. Troubleshooting

| message (preflight / run) | cause and fix |
| --- | --- |
| `NVIDIA GPU: nvidia-smi was not found` | no driver. Linux: install the NVIDIA driver >= 595. WSL2: install the Windows driver (never a Linux driver inside WSL), `wsl --shutdown`, retry |
| `driver version: 580.x is older than 595` | the sealed PTX needs ISA 9.2 (CUDA 13.2): update the driver |
| `GPU memory: N MiB free but the engine needs M MiB` | another process holds VRAM (`nvidia-smi`); stop it or lower `--gpu-budget-gib` |
| `architecture: ... built WITHOUT the sm86 feature` | an RTX 30-series card needs a release made with `--features sm86` |
| `memory: ... available is below ...` | the sealed archive copy needs the whole 55 GB in RAM. Free memory, or use the file profile if the GPU fits it. On WSL2 put `[wsl2] memory=32GB swap=8GB` in `%UserProfile%\.wslconfig` and `wsl --shutdown` |
| `WSL2 file system: ... is on a Windows/network mount` | `/mnt/c` is 9p: far too slow for mapped reads. Use a path on the WSL ext4 disk |
| `cuBLAS 12: libcublas.so.12 ... not found` | let `up` download the pinned 12.9.1.4 (needs curl or wget, tar, xz), or `--cublas-dir DIR`, or `apt install libcublas12` |
| `disk space: assets ...: N GiB free, M needed` | nothing was downloaded yet; point `--assets` at a larger volume |
| `loopback ports: already in use` | another listener; `--api-port` / `--engine-port` / `--daemon-port` |
| `permission denied` on `/dev/nvidia*` in the system unit | the device nodes are not world-accessible: add the service user to the `video` (or `render`) group and restart the unit |
| `systemd: not running` | WSL2 without systemd or a container: `--foreground`, or enable systemd in `/etc/wsl.conf` |
| `step mtp-pack is blocked` | the MTP pack has no automated producer yet; copy `data/mtp-rt` from a machine that has it (`--mtp-pack` takes a directory or tarball) |
| `... has N bytes but the engine only admits the pinned 55295529472-byte level-2 archive` | the archive was built with another level or policy; the engine would refuse it. Rebuild with `--levels 2` |
| `step model failed: ... 401/403` | the repository needs a token: `export HF_TOKEN=...` (sent only to huggingface.co) |
| `load-mtp was refused` | read `STATE/logs/engine.log` (the engine prints a fixed code, never a path or a secret) |
| `the model was not ready within 1800 s` | the engine verifies 84 GB of shards and 55 GB of archive at load; a cold disk can need longer: raise `load_timeout_s` in `STATE/leleka.json` |
| a stale `Another supervisor is running for ...` | `leleka down` (systemd) or stop the other process; `STATE/run/status.json` names its pid |

## 10. What was run and what was not

All of this is bring-up evidence, not a performance or quality result: no paired A/B, one request, no token statistics beyond what is quoted.

### Findings that the real run produced

1. **The production `Load` of the Original path could not succeed.** `leleka-inference ... --backend-mode original` never admitted a routed-expert bank
   (the serve smokes call `load_resident_expert_source()` themselves; `backend.rs` did that only for the `--experimental-optimized-*` modes), so the first real `load-mtp`
   through the daemon failed in `OriginalServeStack::open` with `MoeWeightCache::new_original_prompt_arena: InputRead` (`leleka-load phase=OriginalStack class=BackendUnavailable` in
   `engine.log`) and the engine process stayed up. Fixed here: `OriginalServeOptions.expert_source` and `--expert-source resident|mapped` (default `resident`, the smoke form);
   `backend.rs` admits the chosen bank before the driver, as it does for the optimized modes. The profile files select `resident` (server) and `mapped` (laptop).
2. **The supervisor waited out the load timeout for a refused load.** The engine does not exit on a failed load; `leleka` now reads the operation record
   (`leleka-cli operation`, state FAILED/INDETERMINATE) and stops with the last lines of `engine.log`.
3. `leleka-inference` had no way to take the archive as a read-only file (only the 55 GB sealed memfd); `--kar-archive-file` is new and was exercised on the laptop.

### Real runs

| where | what | result |
| --- | --- | --- |
| WSL2 laptop, RTX 3080 Laptop 16 GB, driver 617.42, Ubuntu 24.04 with systemd, RAM 40 GB (`.wslconfig`) | `leleka up` from the unpacked release (commit `e03d97d`, 30.7 MB tarball, sm86 build), user unit, real shards and archive (copied to the WSL ext4 disk), profile `rtx3080-16g` chosen by `auto` | preflight 13 ok / 1 warning (cuBLAS missing); cuBLAS 12.9.1.4 unpacked from the pinned archive (SHA-256 checked; **the download itself was not exercised**: the archive was placed in `PREFIX/lib` beforehand); fetch + verify of the real shards about 3 min (hash reuse, no download); tokens, configs, tokenizer, `systemctl --user enable/start`; **model loaded in 198 s, `/ready` 200**; one `POST /v1/responses` (59 input tokens, 16 output tokens, 21.4 s wall, stopped by `max_output_tokens`, text is the model's reasoning preamble) |
| same | peak during that request | VRAM 13,971 MiB; engine RSS 26.4 GB (anon 2.6, file-backed 19.9, shmem 4.0); the engine log shows 3,133 VRAM expert slots (the expert tier was on because `expert-profile.bin` had the pinned digest) |
| same | idempotence | a second `up` against the running service: 0.27 s, same systemd `MainPID`, every step `done`; `leleka down`: 1.9 s, no process left, VRAM back to 0 |
| same | engine killed with `kill -9` | phase `engine_restarting`, `/ready` false, the engine restarted and reloaded: ready again 293 s after the kill (load 286 s), restart counter 1, gateway and API processes unchanged, one request served afterwards |
| RTX 5090 server (Ubuntu 26.04, driver 595.99.02, 121 GB RAM) | `leleka up --dry-run` with the real assets and the real preflight | 12 checks ok; the plan names the exact engine command; nothing created. The real-model jobs `930-deploy-prepare.sh` and `931-deploy-serve.sh` are in the holder queue (they inherit the holder's sealed descriptor with `--kar-fd`); see "Server job" below for their state |

### Tests (no GPU, no model)

* `cargo test -p leleka-deploy --features test-fakes` (71 unit, 11 end-to-end, 4 recipe tests, all passing in WSL): unit tests (profiles, facts parsers, preflight on synthetic hosts - server, laptop under default WSL2 memory, old driver, busy GPU,
  no cuBLAS, full disk, `/mnt/c`, no systemd -, plan, units, CLI, sealed memfd, stamps, HTTP), `tests/e2e.rs` against a test double of the five programs
  (supervisor lifecycle with an inherited sealed descriptor and with a read-only file: ready, SIGKILL of the engine -> restart with API/gateway unchanged -> SIGTERM drain with every child gone;
  an engine that cannot start; a refused load fails fast; weak tokens are exit code 2; `up` is idempotent, resumable after a deleted archive, never rotates secrets, `--trust-archive`, wrong-size archive refused;
  `--dry-run` creates nothing; a failing preflight changes nothing), `tests/recipe.rs` (the Containerfile is non-root, has a health check, copies no model or secret; the cuBLAS pin agrees in three places; `install.sh` verifies before it runs).
  `cargo clippy --all-targets -- -D warnings` and `cargo fmt --check` are clean.
* `cargo test -p strata-desktop-core --bin leleka-inference` (14 argument-parsing tests, including `--kar-archive-file` and `--expert-source`).
* Linux only for the process tests; the portable parts also run on Windows (`cargo test -p leleka-deploy`), where the POSIX-path tests are not meaningful.

### Not done / open

* **No container image was built.** Docker Desktop on this laptop does not start: its backend aborts on stale `AF_UNIX` socket files (`%LOCALAPPDATA%\Docker
un\dockerInference`,
  `userAnalyticsOtlpHttp.sock`, dated 2025-06) that Windows refuses to delete without elevation (`Error 1920`). The recipe is checked statically (`tests/recipe.rs`) and by simulation: the `COPY` layout
  rebuilt under `/opt/leleka` in WSL, `env -i`, the container's environment variables: `ldd` resolves every library from the base alone (libc, libm, libgcc_s), `libcublas.so.12` is found in
  `PREFIX/lib/cublas`, `leleka status` answers in 2 ms; the content is 167 MB of binaries + 815 MB of cuBLAS = 982 MB before the Ubuntu base layer (no image digest exists).
  Build it on a machine with a working engine (section 7) and record the digest and size.
* The **system-scope** unit (`useradd`, chown of state and assets, `/etc/systemd/system`) and the `curl` branch of the cuBLAS download have unit tests / renders but were not run for real.
* No clean Ubuntu 24.04 / 26.04 VM was installed from nothing; the first-ever archive build (`ensure-sharded-streamed` creating 55 GB) was not repeated.
* The MTP pack has no producer in the repository (`mtp_pack`); `up` needs it in `ASSETS/data/mtp-rt` or via `--mtp-pack`.
* Not measured: the load time of the server profile under the supervisor, the RAM peak of 55 GB memfd + 50 GB bank, anything about throughput.
* Native Windows is not a target. TLS and remote access are not part of this: use an SSH tunnel.

### Server job (RTX 5090)

Two holder jobs are queued on `rnr5090` (`~/work/gpu-runs/holder2/jobs/`), written to run after each other and to inherit the holder's sealed descriptor, so nothing is copied or downloaded:

* `930-deploy-prepare.sh`: `up --dry-run`, then `up --mode none --kar-fd $LELEKA_STRA169_KAR_FD --trust-archive` against `/home/para/work/leleka/models/leleka-gates/assets` (real `model fetch`/`verify` of the existing shards by hash reuse,
  tokens, configs, tokenizer extraction into `assets/tokenizer-assets`), then a second dry-run and a second `up` to show that nothing is redone.
* `931-deploy-serve.sh`: `up --foreground --kar-fd ...` with the real model (typed load, `/ready`), one request through the API, an unauthenticated request (must be refused), SIGTERM, the logs and a check that no process is left.

The release is unpacked at `~/work/deploy-run/rel`, state is `~/work/deploy-run/state`. At the time of writing the holder was busy with earlier queue entries (the holder takes a snapshot of the job list per pass, so entries added later run in the next pass), so
**these two jobs had not run**; read `930-deploy-prepare.log` and `931-deploy-serve.log` next to the scripts. The strict re-verification of the existing archive (`ensure-sharded-streamed` without `--trust-archive`) was deliberately not queued:
it re-derives the 708 GB virtual F32 stream (the analysis tool was stopped after 13 minutes at the same step, `build-validation.md`).

### Startup profile jobs (RTX 5090, queued)

`~/work/gpu-runs/holder2/jobs/9g1`-`9g6` (templates in `scripts/startup-profile/`) measure the phases of a
supervised start on the real assets with the holder's sealed descriptor: `9g1` verification only, baseline binaries (warm, cold shards, warm); `9g2`/`9g3` a full start with the baseline binaries
(warm / shards evicted); `9g4` verification only, new binaries (without stamps, with stamps first and second run, `--verify-rehash`); `9g5`/`9g6` two consecutive starts with the new binaries
(the second one is the restart that uses the stamps), warm / cold. Each prints the `leleka-load-time` lines, the governor's load ledger of the stack opening, the supervisor's
`start_to_ready` seconds and two requests (the second shows the warm-up cost of the first). They are FIFO behind the other queue entries; at the time of writing none had run.
The baseline binaries are the commit `cceb4b4` build (phase lines and `--verify-only`, sequential verification); the new ones the final build of this branch.

