# Per-step host costs of the Original serve loop (`claude/ms-trim`)

Status: measurements and host-side trims, RTX 5090 server, jobs 901/902 (`LELEKA_SERVE_PROFILE=1`). Not a quality or
throughput claim beyond the paired A/B rows below.

## Method

* `LELEKA_SERVE_PROFILE=1` prints one `DBG profile request:` line per request. Besides the stack's spans it now carries
  the driver's host spans (`drv.*`, `head.*`, `mtp.*`; `crates/cuda-driver/src/host_profile.rs`) and the controller's
  (`ctrl.*`, `round.verify_commit|emit|finish`). Off, a span is one cached boolean test.
* `STRATA_VERIFY_PROFILE=1` now prints `DBG verify-profile:` per request: the GPU stage stamps of the window graphs
  (verify.cpp's `profile_report`, never wired before).
* Bring-up `DBG`/`eprintln!` on the hot paths are all behind `LELEKA_BRINGUP_TRACE` or the profile switch (checked); three
  per-window `env::var` reads (`LELEKA_TRACE_LOGPROBS`, `LELEKA_TRACE_RESIDUAL`, `LELEKA_TRACE_PLE`) and `STRATA_COMMIT_SYNC`
  are read once now (microseconds, kept for hygiene).

## Where a round goes (job 901, static residency, greedy corpus, 523 rounds, ms per round)

| span | ms | note |
| --- | --- | --- |
| round (`round.verify_commit` + `round.finish`) | 49.8 | 1 / 50 ms = the decode rate |
| window (`window.verifier`) | 47.4 | |
| - CPU pool compute (`pool.cpu`) | 26.2 | owner: `claude/pool-zero-copy` |
| - host spinning for the GPU's next doorbell (`drv.doorbell_wait`) | 19.3 | GPU critical path while the host is idle |
| - PCIe span lookup (`pool.spans`) | 0.86 | cached since this branch (0.06 once warm) |
| - split + plan publish + PLE rows + sampling history + stage + launch | 0.37 | |
| - final GPU drain + head (`drv.sync_compute`, `drv.head`) | 0.88 | head validation scan 0.05 |
| draft (`draft.finish`: first MTP graph 0.64, chain steps 0.98) | 1.6 | GPU-latency bound, one host sync per graph |
| commit wait + publish | 0.5 | |
| emit, adapt (static), commit enqueue, controller | < 0.05 | |

GPU stage profile of one window (sum over the layers, ms): non-wait GPU work 12.3 (GDN 8.4, QSA 3.4, head 0.5; about
25 small kernels per layer, 0.26 ms per layer), `waitB` 48.8 (the PCIe copy-kernel stage of the layer, ~1.0 ms per layer
for ~22 MB), `waitA` 1.6 (host split + plan publish), `waitCPU` 0.3. At `pcie_frac` 0.55 the PCIe staging, not the CPU
pool (0.5 ms per layer), is the layer's critical path. SM clock while busy: median 2917 MHz, P1 (no clock problem).

Conclusion: the host work between GPU phases is < 1 ms of a 50 ms round; the rest is GPU latency (kernel count), the
PCIe stage and the CPU pool.

## Per request (ms)

| span | before | after |
| --- | --- | --- |
| lent-slot refill (`prefill.refill`) | 48-50 (46 in the per-call span scan) | 21 (copy enqueue), copies on their own stream |
| table clear of the suffix drafter (`ctrl.begin_request`, 262144-cell context) | 1.0 | 0.0 |
| canonical GDN intake (`drv.canonical_gdn`, 113 MB) | 11.5 | 11.7 (H2D bound, single pass kept) |
| verifier assembly (`decode.assemble`) | 61 | unchanged (owner: `claude/round-overhead`) |
| prompt read (`prefill.read`) | 520-570 for 60-100 token prompts | unchanged (owner: `claude/prefill-throughput`) |

Tokenizer: encode 1.0 Mtok/s (139K tokens in 130 ms), decode_bytes 0.06 us per token (`examples/bench_encode.rs`): not a cost.
Token publication: one `try_emit` per token on a 16-slot channel, issued right after the commit is enqueued and before the
draft: not a cost.

## Changes (all greedy-neutral; controls in brackets)

* PCIe / swap / refill source spans are looked up once per (layer, expert) and kept (`LELEKA_SPAN_CACHE=off`).
* Suffix drafter clears the slots it claimed instead of the whole table (`LELEKA_SUFFIX_RESET=full`).
* Lent-slot refill waits behind the decode phase's assembly, on its own non-blocking stream (`LELEKA_REFILL_DEFER=off`).
* KAR PLE rows with `pread` (half the system calls), one write for the window PLE staging, one-pass canonical GDN intake.

See the job 901/902 rows in the final report of the branch for the paired numbers.
