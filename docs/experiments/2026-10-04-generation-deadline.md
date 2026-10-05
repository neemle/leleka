# Optional active-generation deadline — STRA-29

Date: 2026-10-04. The control plane supports an operator-selected absolute
execution deadline through `engine.generation_timeout_s` or
`STRATA_GENERATION_TIMEOUT_S`, integer 1–86400 seconds. Omission leaves it
disabled. Native preflight reports the effective value. The clock covers the
active worker command, including blocked stdin and result-channel backpressure;
it excludes parsing, tokenization and queue wait.

Timeout revokes readiness and kills/reaps the worker before bounded failure
delivery and the existing finite restart policy. Neither the interrupted request
nor queued work is replayed. A consuming client receives JSON 502
`generation_failed` or terminal SSE `response.failed`. See the
[API contract](../api-contract.md#active-generation-deadline) for slow-client
delivery limits and [deployment notes](../../deploy/README.md#worker-recovery).

## Verification

- Rust 1.99.0: full 137-test library suite passed, including the new full-channel
  deadline test. The subsequently added blocked-stdin regression and full-channel
  test both passed together (138 distinct library tests now present). Clippy
  all-targets with warnings denied, fmt and diff checks passed.
- The blocked-stdin test sends a command larger than pipe capacity to an engine
  that does not read. Its 100 ms deadline yields explicit failure and a failed
  worker. The full-channel test does not consume tokens until the supervisor
  exits: cleanup still completes, failure counts once, generation activity is
  released, and the channel closes after its buffered token. These are timeout
  acceptance tests, not speed measurements.
- `smoke-generation-deadline.py` passed four HTTP cases on macOS debug and Linux
  x86_64 musl release: streaming/non-streaming crossed with restart budget 0/1.
  Every stalled command terminates with failure, original PID is gone, readiness
  is revoked, queued work is not executed, and generation activity returns to zero.
  Restart-enabled cases serve a fresh request with exact output `OK` (zero text
  tolerance). SSE event numbering stays contiguous without a completed event.
- `smoke-config-check.py` passed 35 cases on each platform, including absent
  deadline, valid 1/86400 bounds, invalid 0/86401, JSON configuration and environment
  precedence. The new HTTP smoke is wired into Linux CI; hosted Actions has not run.
- A first development run exposed changed crash-channel semantics; failure
  delivery was restricted to deadline expiry, and the original crash/no-replay
  regression then passed in the full suite. Existing cancellation and shutdown
  tests also pass with deadlines disabled.

Private preview:
`~/.local/share/strata-next/bin/strata-next-linux-x86_64-musl-deadline-preview`,
**17,437,920 bytes**, SHA-256
`11b427c42e27cc1492770075bc970f9ad480d9644f6a17d7ab9352d3b80815a5`.
Source revision and checks are recorded in adjacent private JSON. The isolated
remote fixture directory and release intermediates were removed; the final
artifact remains private. The user's GPU trial remained PID 4031422/start ticks
558428413, with the existing tunnel returning ready; no inference or management
mutation was sent to it.

No real-model deadline budget, speed improvement or long-term stability claim is
made. A timeout deliberately loses that worker's caches and may reload the model.
This feature is ready for QA, not independently approved or installed over the
qualified user trial.
