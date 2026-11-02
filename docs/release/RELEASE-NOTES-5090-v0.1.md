# Leleka 0.1 for the RTX 5090: release notes (DRAFT, Phase A)

Release `leleka-5090-v0.1`. Draft written on main `f9003b7ce` (2026-11-02). Cells marked `TBD` are filled from the release commit in Phase B; the packager refuses to
package while any `TBD` remains. Nothing here is a claim that was not measured: every number names the page it comes from.

## 1. What this is

Leleka is a Rust/CUDA port of the **Original mode17 serve path** of Strata (the C++ engine under `engine/strata/`, pinned at upstream `41cf05a0`, engine 0.1.50) for one
model, **Qwen3.8-Flash-Next IQ3_S** with the KAR level-2 PLE archive and the MTP draft head, on **one RTX 5090 (32 GB)**, serving **one stream at 262,144 tokens of
context** to coding agents (Codex CLI) over the Responses, Chat Completions and Messages APIs. The serving path (engine process, gateway, API, supervisor) is Rust; **no Python
is needed to serve**. `engine/strata` is the reference and is not modified by this release.

It is a first release: it is fast on the workload it was measured on, it completes real Codex sessions, and its limits are listed in section 6. It is **not** a formally
quality-gated profile (the shipped `rtx5090-32g` profile says so in its own description), and the RTX 3080 laptop is **not part of this release**.

## 2. Supported hardware and software (exact)

| | measured and supported | notes |
| --- | --- | --- |
| GPU | RTX 5090, 32,607 MiB, compute capability 12.0 (sm_120), PCIe 5 x16, power limit 600 W | the profile selects on `sm 120..130` and >= 30,000 MiB VRAM; needs 31,299 MiB free at start |
| CPU / RAM | Ryzen 9 9950X3D (16 cores), 121 GB RAM | profile floors: 100 GiB total, 113 GB available at start. While serving, the sealed 52 GB KAR memfd plus the 54-60 GB engine leave 7-13 GB available (`docs/e2e-run.md`) |
| OS | Ubuntu 26.04.1 LTS, kernel 7.0.0-38-generic | glibc >= 2.39 is the floor of the binaries (built on Ubuntu 24.04); other distributions are untested |
| driver | NVIDIA 595.99.02 (minimum 595: the sealed PTX needs ISA 9.2) | no CUDA toolkit is needed on the host; `libcuda.so.1` from the driver and `libcublas.so.12` + `libcublasLt.so.12` (CUDA 12) are loaded at run time |
| build | Rust 1.99.0 (`rust-toolchain.toml`), `cargo build --release --locked`, no sm86 feature; PTX sealed with nvcc 13.2.86 and checked in | |
| disk | about 140 GB for the model volume (shards 83.6 GB + archive 55.3 GB) plus logs and state | a fast local NVMe; see the cold-start note in section 6 |
| model | Qwen3.8-Flash-Next IQ3_S shards `4c1eb2ce...f7d2aca3` and `316b46f3...c161e113`, KAR level-2 archive `536d612c...1385afa5` (55,295,529,472 B), MTP pack digest-checked by its binding; the ranked expert table `data/expert-profile.bin` (196,632 B, sha256 `8f59b4aa...388975baf`) is pinned in the deploy crate but is **not in Git and not fetched by `leleka up`** (see section 6) | `leleka verify` re-hashes all of it against the pins |

**Not supported and not run for this release:** the RTX 3080 laptop and WSL2 serving (experimental, `docs/laptop-profile.md`), native Windows, any other GPU, containers
(no image was ever built), multi-GPU, images in requests (refused), `reasoning_budget_tokens`, `strata_tune` and control vectors (refused, fail closed), TLS (use an SSH tunnel).

## 3. What is in the package

`leleka-0.1.0-COMMIT12-5090-linux-x86_64.tar.xz` (+ `.sha256`): six binaries (`leleka`, `strata-next`, `leleka-inference`, `leleka-daemon`, `leleka-cli`, `leleka-seal-exec`),
the `rtx5090-32g` profile, the service templates, `install.sh`, the sealed sm_120 PTX with SHA-256 (also embedded in the binaries), the documents this page cites, the licence texts of
the third-party material, the unattended-operation files when the release was built with them (**the owner installs the service; nothing in this release changes a system
setting on its own accord**), `MANIFEST.json`, `PROVENANCE.json` (git commit, `Cargo.lock` digest, Strata upstream commit and subtree id) and `SHA256SUMS`. It contains no
model weights, no KAR archive, no captures, no credentials, no logs and no Python. `leleka version` prints the version, the commit (`clean`) and the Strata pin.

Release commit `TBD`, package SHA-256 `TBD`, size `TBD`. Reproducibility of the six binaries at the same build path: `TBD` (the tarball itself is deterministic).

## 4. Numbers (honest ones)

All speed numbers are **decode tok/s** on the frozen 245k corpus: 5 turns, 300 output tokens each, greedy, final-turn input about 247k tokens, PCIe share 0.45 (the product default), prefix
cache auto, one request at a time, RTX 5090 + Ryzen 9 9950X3D, driver 595.99, ours built from main `ffd9322c7` (the code of `d29e3dba2`). The comparison arm is **vanilla Strata 0.2.6 /
engine 0.1.50** (`v1` = its shipped defaults, route tail skip ON and prefill CPU share ON, both lossy; `v2` = the same with both OFF, the lossless-comparable arm). Source:
`docs/experiments/baseline-pair-5090.md`. These are single-workload, 5-turn series, **not** agent-task wall times; real Codex sessions are in the last paragraph of this section.

**The cleanest pairing (part e: one arm per fresh boot, page cache evicted so that vanilla gets its good huge-page state; 3 balanced blocks):**

| arm | n | tok/s mean (sd) | range | tokens/round | ms/round |
| --- | ---: | ---: | --- | ---: | ---: |
| **ours (shipped defaults)** | 3 | **155.4 (2.4)** | 152.6 .. 157.0 | 2.11 | 13.57 |
| vanilla v1 (shipped lossy defaults) | 3 | 137.0 (5.6) | 130.6 .. 140.6 | 1.95 | 14.30 |
| vanilla v2 (lossless-comparable) | 3 | 144.7 (23.0) | 129.9 .. 171.2 | 1.94 | 13.61 |

Block-paired: ours - v1 **+18.4 tok/s (+13.5 %)**, ahead in 3 of 3 blocks. Ours - v2 **+10.7 tok/s (+9.2 %)**, ahead in **2 of 3 blocks**: in block 2 vanilla v2 ran 171.2 tok/s and ours 152.6, **ours was 10.8 % behind**. Vanilla has a
fast mode that nothing recorded explains (5 of 34 earlier vanilla runs were above 160 tok/s); ours does not (sd 1.6-2.5 in every series). With n = 3 blocks the intervals are wide.

On a 42 h-old machine (part d, 6 blocks) ours (155.6, sd 1.6) was ahead of vanilla v2 (132.9, sd 5.5) in 6 of 6 blocks (+17 %), but 5 of the 6 vanilla runs were in a partial huge-page state that
follows an ours run; pooled over all 34 vanilla runs the full-coverage vanilla mean is 146.9 (sd 12.5, best runs 160-174), so against vanilla's good state the lead is about 6 %, and ours is behind
vanilla's best single runs. Read "+9 to +13 % over vanilla in vanilla's good state, with high vanilla variance" and not "+17 %".

**Draft-round change (`LELEKA_SM120_ATTN_DAILY_MTP=1`, now in the profile; `docs/experiments/draft-round-5090.md`):** bitwise identical (2057 of 2057 logprob rows and 1036 of 1036 draft traces, 0 argmax
flips; a model-free probe is byte-identical). Whole decode round **-0.366 ms (-2.7 %) in 12 of 12 paired blocks**. tok/s: **+0.5 % +- 0.6 %, not significant** with the shipped adaptive window, because the window
narrows when rounds get shorter; **+3.0 % in 5 of 5 blocks with the window held fixed** (not the shipped configuration). So the tok/s effect of this change depends on the window policy. `TBD`: the
adaptive-window default of `claude/window-policy` and its paired A/B on the release commit.

**Real agent sessions (Codex CLI 0.163.0), reported separately and older:** on the 2026-10-17 code and the reference-equivalent configuration, tic-tac-toe 203 s and CRM 871 s, weighted decode
128.8 and 130.0 tok/s at 37k and 121k tokens of context (`docs/e2e-run.md` 7d); a 256k-class scripted session decoded about 105-109 tok/s at 100-220k tokens with TTFT 27-39 s (`docs/ledger.md`, job 9w2).
These predate most of the speed work and are not comparable with the table above (different workload, different code). Release-commit smoke result: `TBD`. Prefill: about 1.8k tok/s flat from 28k to 250k
tokens on the 2026-10-26 build (`docs/ledger.md`); the cross-session prefix cache re-reads only what changed (23,324 of 23,377 tokens reused on a 24k follow-up turn).

**Cold start:** the first `/ready` after a boot is dominated by reading the 55 GB KAR archive; on this server buffered reads ran at 8-35 MB/s (a full fresh-boot cycle took 23-55 min, 10-39 min of it the
holder load). Release-commit cold start from boot to `/ready`: `TBD`.

## 5. Quality: what is gated and what is not

* **Lossy modes are OFF and are not in the package's profile.** Route tail skip (`LELEKA_ROUTE_TAIL_SKIP`) gave +15.2 % decode on a replay but **failed its quality gate on all three limits** (d_top1 p99 1.005 against the
  rounding-noise control's 0.3995, max 5.81, argmax flips 2.77 % against 1.45 %; `docs/upstream-port-plan.md` row 3.1), so it stays an experimental flag that no profile may set. Vanilla ships it ON by default; ours
  does not. Keyless/value-only KV failed its gate and is not shipped. `tool_call_recovery` (a regeneration on invalid output) is off.
* **Against the Original (`docs/quality-gate.md`, teacher-forced, 612 rows per arm, RTX 5090):** the port's deviation distribution equals the Original's own self-deviation (pooled d_top1 p99 0.210 against 0.197, argmax
  flips 2.15 % against 2.22 %). One row of 612 per arm lies outside the Original's envelope (a `<think>` position, d_top1 up to 1.36); it was localised to a high-gain row and not explained at the logit level. The
  needle in a 100k and a 180k prompt is retrieved by both engines, with the same stop behaviour after a fix found by this gate.
* **The shipped profile as a whole is not bit-identical to the Original and has no 256k q_pair.** `LELEKA_CHAIN=all` (30-70k: flips 1.08 % against a rounding-noise control of 1.45 %), request-end prefix
  checkpoints (`prefix_cache_tail=reply`, gated at about 70k), prefill chunk 8192 (one 16,000-token prompt answers differently from chunks 2048-6144; rounding or defect left open), the adaptive expert tier and the
  window policy are each inside the rounding-noise envelope where they were tested and untested at 256k (`docs/experiments/2026-10-28-s6-1-lossy-audit.md`: 8 of 27 profile keys are "unknown until q_pair").
  The one bitwise item is the draft attention switch above.
* **KAR level-2 PLE** is a small numerical perturbation (about 1.6x the Original's other envelope arms on 6 prompts of at most 128 tokens; no perplexity, tool-call or long-context test): its quality status is
  "pending" in `docs/model-assets.md`.
* **All identity, quality and speed evidence is greedy.** Sampled requests are accepted; they are not gated.

## 6. Known limitations

* **Tool-call quality is the model's.** A real Codex session saw malformed tool calls produced by the model (the server refuses them and nothing partial is published); there is no constrained decoding and no repair
  step. Codex re-sends once or twice, then fails the turn (`docs/e2e-run.md` section 5; 4 of 98 generations in job 942, 1 of 72 in job 945d).
* **One generation at a time.** Requests queue (16 slots, then 429 with `Retry-After`); sessions are switched through the prefix cache, not batched. Cancel during prefill takes up to one prefill chunk (1.6 s measured with a 2048 chunk; the profile now uses 8192, not re-measured).
* **Memory headroom is small.** The profile needs the host to keep about 100+ GiB for the runtime; the `workstation` preset cannot reach its free-memory target in the resident form on a 121 GB host and falls back to the
  mapped form, which is slower (`docs/deploy.md` 4b). Nothing else big should run on the server.
* **Cold start and the NVMe.** The server's root drive is a DRAM-less consumer NVMe: sustained **writes** stalled it three times (2026-10-28..30), buffered **reads** of the 55 GB archive run at a fraction of its
  capability (the owner can raise the device readahead; this release changes no system setting). Do not copy trees or rsync on it; the safety net (hardware watchdog, rescue sshd) is the owner's.
* **`leleka up` on the 5090 has not been run end to end for real**: the one-command deploy path is covered by unit and end-to-end tests with a test double and by a run on the RTX 3080 laptop (2026-10-17); on the
  server every measured run started the processes by hand inside a holder job (`docs/deploy.md` section 10, `docs/e2e-run.md`). `TBD`: what `claude/unattended` and the Phase B jobs closed.
* **The ranked expert table is an asset you must provide.** The profile's VRAM expert tier is sized from `data/expert-profile.bin` (upstream Strata's file, MIT, sha256 `8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf`). It is not in Git (binary data are kept out by rule) and `leleka up` does not download it: without it `up` warns and the engine runs without the ranked tier, which is slower. The package carries it under `share/leleka/data/` only when it was built with `--expert-profile`: `TBD` (build decision).
* **API limits** (`docs/api-over-rust-engine.md`): images, `reasoning_budget_tokens`, `strata_tune`, `experimental_speed_projection` are refused; `usage.reasoning_tokens` is derived from re-tokenized text; the output cap is
  32,768 tokens; `/unload` is unsupported while the runtime is attached.
* **Not ported on purpose** (`docs/port-remaining.md`): the KAR routed/prefill expert arm of the earlier line (section 5 there), the multi-GPU layer split (section 6), the `/api-monitor` HTML page.
* **Stability evidence is short.** The soak behind the numbers is 40 consecutive requests (flat RSS and VRAM) plus two 15-25 minute Codex sessions on 2026-10-17 code and the 72-cell task matrix. `TBD`: the soak of
  the unattended-operation work, if merged.
* **Variance of the comparison is vanilla's.** Do not read "ahead of vanilla" as a guarantee against its fast mode (section 4).

## 7. Install, upgrade, rollback

All commands are `leleka` subcommands (`leleka --help`); `docs/deploy.md` is the reference. The owner runs these; the packager and the notes never do.

**Install** (Linux x86_64, root for the system unit):

1. `sha256sum -c leleka-0.1.0-COMMIT12-5090-linux-x86_64.tar.xz.sha256`, then `tar -xJf` and `cd` into the directory; `sha256sum -c SHA256SUMS` (also run by `install.sh`); `./bin/leleka version` must show the commit and the Strata pin of the release.
2. `./bin/leleka up --dry-run --assets /data/leleka` prints the preflight, the plan and the exact engine command and changes nothing (any FAIL stops here).
3. `sudo ./install.sh --assets /data/leleka` (idempotent: preflight, fetch and verify, KAR archive, install, start, wait for ready); or `--foreground` in a terminal; or `--mode none` to prepare only. The MTP pack must be in
   `ASSETS/data/mtp-rt` or passed with `--mtp-pack`. The first start copies the archive into a sealed memfd (needs the RAM above) and verifies 84 GB of shards and 55 GB of archive (stamps skip this on restarts).
4. `./bin/leleka status`; the API key is in `STATE/api-key` (mode 0600), the API listens on `127.0.0.1:8081`. Use an SSH tunnel for remote clients. If the release ships unattended-operation files
   (`share/leleka/unattended/`), their README says what to copy where; installing a unit or changing a sysctl is a deliberate owner action.

**Upgrade:** `leleka down` (or stop the unit), copy `STATE/{leleka,daemon,strata,profile}.json` somewhere safe, unpack the new release next to the old one, run its `./install.sh` with the same flags (binaries are replaced
by rename, configuration is rewritten only when the content changes, secrets are never rotated, the model volume is untouched), then `leleka version` and `leleka status`. `leleka reconfigure --persist` changes are in
`leleka.json` and survive. 0.1 has no state migration; a later release that needs one must say so.

**Rollback:** `leleka down`, restore the saved `STATE/*.json`, run the **previous** release's `./install.sh` with the same flags (it copies its own `bin/`), `leleka status`. The model volume and the stamps are shared and
are not changed by an upgrade. The previous release directory is the rollback; keep it until the new one has served a real session.

## 8. Verification and provenance

* `scripts/release/package-5090.sh check|build|package|verify` (in the repository): gates, a deterministic archive, a `verify` of the unpacked package (digests, no forbidden content, `leleka version`).
* Licence and third-party audit and the secrets/PII scan: `docs/release/licence-and-secrets-audit-5090-v0.1.md` (a repository `LICENSE` is **missing at the time of this draft**; the release is blocked on it).
* Strata upstream: `https://github.com/Niko1221/Strata.git` at `41cf05a06a25dd29103b7b27a2279a3f60c21876`, kept deliberately although upstream is at 0.2.8; moving it is the next release's work (checklist section 3).
* The checklist with every gate, its evidence and its status: `docs/release/5090-v0.1-checklist.md`.
