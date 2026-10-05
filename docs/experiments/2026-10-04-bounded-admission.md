# Bounded native HTTP admission — STRA-28

Date: 2026-10-04. POST `/v1/responses` now reserves a request slot before
parsing/tokenization, through response-body completion/drop. The validated
`max_in_flight_requests` setting defaults to 17 (one active request plus the
existing 16-command queue), range 1–256; `STRATA_MAX_IN_FLIGHT_REQUESTS`
overrides JSON. A full runtime rejects new requests with 429
`runtime_overloaded` and `Retry-After: 1`. Authentication runs first; drain's
503 takes precedence. Accepted work keeps its existing protocol and queue.

`/admin/lifecycle` exposes maximum and available request capacity; native
`check-config` reports the configured limit. Health, management and stored
response routes remain outside this admission gate. Overload does not change
readiness. See [the API contract](../api-contract.md#admission-lifecycle).

## Evidence

- Rust 1.99.0: all 136 library tests passed. A new 32-thread reservation test
  admits exactly three requests at capacity three and recovers all capacity
  after drop. Existing body/trailer/drop and STOP-cleanup lifecycle tests pass.
- Clippy all-targets with warnings denied, fmt and diff checks passed.
- `smoke-native-drain.py` passed on macOS debug and Linux x86_64 musl release:
  capacity two holds one active SSE and one queued JSON request. An unauthorized
  malformed request gets 401; an authorized malformed request gets 429 before
  parsing, including Retry-After. Drain then returns 503 at the same capacity.
  Both accepted requests produce exactly `OK` (zero text tolerance), with
  contiguous SSE sequence numbers and terminal completion. After release and
  resume the next request succeeds; exactly three generations start overall.
- `smoke-config-check.py`: 26 cases passed on both platforms, including default
  17, explicit file capacity, valid boundaries 1/256, invalid 0/257, and environment
  precedence. Preflight never launched the synthetic worker or acquired the
  occupied listener. Both scripts already run in the Linux workflow; hosted
  GitHub Actions has not run.

Private control-plane preview on the laptop:
`~/.local/share/strata-next/bin/strata-next-linux-x86_64-musl-admission-preview`,
**17,383,592 bytes**, SHA-256
`da014544322555658ab81f77c97f4abc4b8a5cee4836358119d65e9cfd87baee`.
Its adjacent private JSON records source revision and checks. The active GPU
trial was not upgraded or restarted: PID 4031422/start ticks 558428413 remained
unchanged and the existing tunnel still returned ready. No inference was sent
to that trial. The isolated Linux CPU fixture directory and release build
intermediates were removed after verification; the private final binary remains.

This bounds admitted HTTP handlers, not GPU slots, TCP connections, total
memory or generation jobs. A cancelled HTTP request may release its slot while
the worker finishes STOP cleanup under a separate generation guard. The engine
remains serial; neither batching nor performance improvement is claimed.
Real-model parity and long-running user-trial qualification for this candidate
remain pending. Development is ready for QA, not an independent QA pass.
