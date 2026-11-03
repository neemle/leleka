# Leleka 0.1 for the RTX 5090: release notes

Release `leleka-5090-v0.1`. Short on purpose: the details are in `README.md` and in the pages named below. Every number names its source.

## What it is

A Rust/CUDA port of the Original mode17 serve path of Strata (reference `engine/strata/`, pinned at upstream `41cf05a0`, **not moved**: upstream is at 0.2.8) for Qwen3.8-Flash-Next IQ3_S + KAR level-2 PLE +
MTP, on one RTX 5090, one stream at 262,144 tokens, over Responses / Chat Completions / Messages. No Python and no CUDA toolkit on the serving host. **Not a formally quality-gated profile.**
Licence: MIT (`LICENSE`); a commercial licence is available on request. The model is not shipped; using it under its own licence is the user's responsibility.

## Supported

RTX 5090 (sm_120, 32,607 MiB), Ryzen 9 9950X3D class host with >= 100 GiB RAM (measured: 121 GB), Ubuntu 26.04.1 (kernel 7.0.0-38), NVIDIA driver >= 595 (measured 595.99.02), glibc >= 2.39,
about 140 GB model volume on a local NVMe. Built with Rust 1.99.0, `--locked`, sm_120 only. **Not supported, not run for this release:** RTX 3080 laptop / WSL2 serving, Windows native, other GPUs, containers (no image was built).

## Package

`leleka-0.1.0-COMMIT12-5090-linux-x86_64.tar.xz` + `.sha256`: six binaries, the `rtx5090-32g` profile, service templates and the owner-run service scripts (`scripts/ops`, nothing installs itself), `install.sh`,
sealed sm_120 PTX with SHA-256, documents, licence texts, `MANIFEST.json`, `PROVENANCE.json`, `SHA256SUMS`. No weights, captures, credentials, logs or Python. `leleka version` prints the version, the commit (`clean`) and the Strata pin.
The ranked expert table is embedded in the binary; `leleka up` writes it to the model volume after checking its SHA-256 (`8f59b4aa...`).
Release commit: the one the local tag `leleka-5090-v0.1` points to (`leleka version` prints it, `clean`); package SHA-256: the `.sha256` file beside the tarball and `SHA256SUMS` inside it.

## Numbers

Decode tok/s, frozen 245k corpus, 5 turns x 300 tokens, greedy, ours against vanilla Strata 0.2.6 / engine 0.1.50, fresh boots, vanilla in its good huge-page state (`docs/experiments/baseline-pair-5090.md` section 10, 3 balanced blocks):

| arm | tok/s (sd) | block-paired, ours minus arm |
| --- | ---: | --- |
| ours | **155.4** (2.4) | |
| vanilla v1 (its shipped lossy defaults) | 137.0 (5.6) | +18.4 tok/s (+13.5 %), ahead in **3 of 3** blocks |
| vanilla v2 (lossless-comparable) | 144.7 (23.0) | +10.7 tok/s (+9.2 %), ahead in **2 of 3** blocks; v2 is bimodal, 171.2 once (ours 10.8 % behind in that block) |

n = 3 blocks, wide intervals; pooled over 34 vanilla runs in its good state the lead is about 6 %. These are benchmark decode speeds, not agent-task times.
Later changes, each measured paired on the same workload:

* faster MTP draft attention (now default): bitwise identical, round -0.366 ms (-2.7 %, 12 of 12 blocks), tok/s +0.5 % +- 0.6 % (not significant) (`docs/experiments/draft-round-5090.md`);
* window policy, ceiling 0.60 (now default, `LELEKA_SPEC_POLICY=legacy` restores 0.9): tok/s +1.09 % +- 1.2 % (se 1.86, **not resolved: no speedup is claimed**) (`docs/experiments/window-policy-5090.md`);
* single-copy memory layout, sparse memfd (now default): output identical (2057/2057 logprob rows, 1036/1036 draft traces, 0 argmax flips), tok/s +0.58 % (n.s.), 6 blocks.

Host RAM at the end of turn 5 of the 245k run (`docs/kar-sparse-memfd.md`, `runs/single-copy-ab`):

| KAR source | MemAvailable | Shmem | tok/s |
| --- | ---: | ---: | ---: |
| full memfd (before) | 8.5 GiB | 55.2 GiB | 153.43 (sd 0.50) |
| **sparse memfd (default)** | **45.1 GiB (+36.6)** | 18.6 GiB | 154.33 (sd 2.14) |
| file source (experimental profile `rtx5090-32g-file`) | 59.9 GiB | 3.7 GiB | 82.73 (-46 %) |

Seal of the archive into RAM: sparse 28.4-29.3 s (14.9 GiB held), full 78.9-97.2 s (O_DIRECT, no page cache left).

Release acceptance on the RTX 5090 server (checklist section 7; Ubuntu 26.04.1, driver 595.99.02; run on the package built from commit `98f725f9c5e2`, which differs from the release commit only in these pages, the acceptance script and two stale test assertions):

| step | result |
| --- | --- |
| first `leleka up` from a model volume **without** the expert table | the table embedded in the binary was written and checked (SHA-256 `8f59b4aa...`), plan `rtx5090-32g`, sealed sparse memfd, resident experts; 333 s |
| `leleka verify` (full hash of both shards and the 55 GB archive against the pins) | pass, 107 s |
| cold start, model files evicted per file with `posix_fadvise(DONTNEED)` (no `drop_caches`) | seal of the 14.9 GiB sparse copy by the packaged `leleka seal-exec`: **15.0 s**; `leleka up --foreground` to `/ready`: **78 s** (expert bank 43.7 s, stack open 20.7 s); about 93 s in all. The archive descriptor of that run came from the lab holder (a second seal of the same bytes would not fit next to it in RAM), so the two parts were timed separately |
| `leleka status` / `verify --quick` | ready, expert tier **ON** (table SHA-256 `8f59b4aa...`), health OK, 0 restarts; unauthenticated request: 401 |
| real Codex CLI 0.163.0 through the gateway | two tasks of the frozen set, both accepted: `smoke-mini` 40 s, `fixbug-ledger` 99 s; 29 requests, 0 failed, 0 error lines in `engine.log` / `api.log`; TTFT p50 944 ms; decode p50 179 tok/s on these short contexts (**not** comparable with the 245k figures above) |
| shutdown | clean SIGTERM, no leftover process, VRAM back to 2 MiB |

Tests on the build host (Linux, Rust 1.99.0): `cargo test -p leleka-deploy --features test-fakes` 180 unit + 26 end-to-end tests pass against the CI stand-in `nvidia-smi` (two host-class tests are skipped as in `scripts/check-local.sh --product`), `clippy -D warnings` clean on `leleka-deploy`. The cold start of a full **standalone** `leleka up` (no holder, the supervisor sealing the archive itself) was not timed as one run.

## Quality

Lossy modes are **off**. Route tail skip gave +15.2 % decode but **failed its gate** (d_top1 p99 1.005 against a rounding-noise control of 0.3995, flips 2.77 % against 1.45 %), so no profile may set it; keyless KV failed too.
Against the Original (`docs/quality-gate.md`, 612 teacher-forced rows): pooled d_top1 p99 0.210 against the Original's own 0.197, flips 2.15 % against 2.22 %, one row outside the envelope (a `<think>` position),
needle retrieval at 100k and 180k equal. **There is no 245k port-versus-Original equality gate yet** (STRA-337); chain kernels, prefill chunk 8192, request-end checkpoints, the adaptive tier and KAR level-2 PLE are tested
only at short or 30-70k contexts (`docs/experiments/2026-10-28-s6-1-lossy-audit.md`). All evidence is greedy.

## Known limits

* Tool-call quality is the model's: malformed calls are refused, not repaired (4 of 98 generations in the first full run, 1 of 72 in a Codex session).
* One generation at a time (queue of 16, then 429); images, `reasoning_budget_tokens`, `strata_tune` are refused; output cap 32,768 tokens.
* Little RAM headroom: do not run anything big next to it. Cold start is dominated by the disk: the server's NVMe is a DRAM-less consumer drive (sustained writes stalled it three times; the server is on Wi-Fi only).
* No multi-hour soak on the release commit: the 1.5 h soak of the unattended work did not finish; post-release feedback after a week of real use replaces it. Not ported on purpose: the KAR routed-expert arm and the multi-GPU split (`docs/port-remaining.md`).
* Laptop RTX 3080: experimental, not run.

## Install, upgrade, rollback

`README.md` has the commands: `leleka up --dry-run`, `sudo ./install.sh --assets DIR`, `leleka status`, `leleka verify --quick`, `leleka logs`, `leleka report`. Upgrade: stop, copy `STATE/*.json`, unpack the new release, run its
`install.sh` with the same flags (binaries replaced by rename, config rewritten only on change, secrets never rotated, model volume untouched). Rollback: restore the copies, run the previous release's `install.sh`.
There is no state migration in 0.1.
