# Signal admission grace — STRA-33

Date: 2026-10-04. The native supervisor can wait for admitted inference work
before interrupting its worker on SIGTERM/SIGINT. Top-level `shutdown_grace_s`
or `STRATA_SHUTDOWN_GRACE_S` accepts 0–20 seconds; default 0 keeps the previous
immediate interruption policy. Native `check-config` reports the effective value.

Signal arrival marks lifecycle `shutting_down` and `draining` under the admission
lock. Resume cannot reopen it. With positive grace, the listener remains open
while admitted HTTP requests and generation commands finish; new inference gets
503 and readiness becomes false. The wait ends when both counters reach zero,
checked every 25 ms, or at its deadline. Worker shutdown then follows the existing
STOP/QUIT path. Existing administrative drain/resume remains reversible.

See [the contract](../api-contract.md#signal-shutdown-grace) and
[deployment procedure](../../deploy/README.md#drain-before-maintenance).

## Evidence

- Rust 1.99.0: all 142 library tests passed; Clippy all-targets with warnings
  denied, fmt and diff checks passed. The added lifecycle test covers irreversible
  signal drain, a previously admitted request enqueueing after signal, separate
  HTTP/worker guard lifetimes, timeout and idle completion.
- `smoke-signal-drain.py` passed six CPU cases on each of macOS debug and Linux
  x86_64 musl release: SIGTERM and SIGINT crossed with five-second successful
  drain, one-second expiry, and default zero grace.
- Successful drain retained an active SSE response and a queued JSON response.
  Both produced exactly `OK` (zero tolerance against the synthetic baseline).
  SSE sequences were contiguous and ended with `response.completed`; both
  generations ran, QUIT was observed, STOP was unnecessary, and the worker exited.
- During grace, readiness returned 503, new inference returned `runtime_draining`,
  and resume returned the still-draining shutdown state. Health remained available.
- Expiry/default cases emitted terminal SSE `response.failed`, rejected queued
  work without replay, sent STOP/QUIT, and left no worker process. One-second
  expiry did not interrupt before 0.9 seconds; cooperative fixture shutdown
  finished within five seconds in all cases. These are test bounds, not throughput
  or production shutdown-latency measurements.
- `smoke-config-check.py` passed 45 checks on each platform, including default,
  file/env precedence, 0/20 boundaries, invalid values and sanitized failures.
  No worker was launched and an occupied listener port was undisturbed.
- Existing `smoke-native-drain.py` passed on both platforms, preserving reversible
  maintenance, auth/429/503 precedence and exact SSE/queued JSON output.
- CI includes the new CPU signal fixture and expanded config checks. Hosted
  GitHub Actions has not run.

## Limits and artifact

Grace bounds only the initial admission drain. Worker and HTTP connection cleanup
follow it; standalone execution gains no total exit deadline. The rendered
systemd unit retains its 45-second hard stop. Longer maintenance uses explicit
admin drain before signal. A stalled request may be interrupted after grace.
No real-model qualification, speedup or soak claim is made. Independent QA remains
pending. The active GPU trial and SSH tunnel were preserved; only read-only status
was checked, which does not establish absence of active requests.

Private supervisor candidate:
`~/.local/share/strata-next/bin/strata-next-linux-x86_64-musl-signal-grace-preview`,
**17,444,848 bytes**, SHA-256
`154174705da6c73f290480fda3390714bf52b026868a695df89390064890d35f`.
The adjacent private JSON records source revision and checks. The external worker
and tokenizer remain deployment inputs. Owned remote CPU fixture files, local
fixture bytecode and release intermediates were removed; final evidence is kept.
