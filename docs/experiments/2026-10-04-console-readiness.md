# Console readiness waiting — STRA-34

Date: 2026-10-04. `qwen-codex-ctl native-api wait-ready --wait SECONDS`
provides a read-only model-readiness gate after service startup. It works with
both the retained native trial and newer candidates. It never starts or stops a
service, switches profiles, opens a tunnel, or invokes inference.

```sh
qwen-codex-ctl native-api wait-ready --wait 60
# Explicit endpoint without changing the selected connection:
qwen-codex-ctl native-api wait-ready \
  --url http://127.0.0.1:18084 --no-auth --wait 5
```

The selected native connection supplies its private key when configured; an
explicit URL requires explicit authentication choice. Every status response is
validated for native identity, Boolean readiness and worker state. Readiness
must agree with a ready worker. Connection failures and starting/restarting
states are retried. Authentication/HTTP/JSON failures, malformed status and
failed/stopping/unconfigured worker states fail immediately.

A positive budget starts before the first request. Polls are 250 ms apart;
individual socket timeouts are capped at the remaining budget and eight seconds.
Late responses do not count as success. Zero/omitted wait makes one check.
Socket timeouts do not provide a hard total deadline against a server that keeps
sending partial bytes. Readiness is an instantaneous observation, not idle state,
model quality, completed work or sustained stability.

## Evidence

- `python3 scripts/test-native-api.py`: all 12 tests passed on macOS and Linux.
  New coverage includes connection/startup/recovery progression, correct bearer
  forwarding, only GET status calls, zero-wait behavior, budget including initial
  request time, late-result rejection, terminal/malformed state rejection and
  fail-fast nonconnection errors. A real local HTTP fixture transitions from
  starting to ready under authentication without echoing its test key.
- CLI parsing and existing URL/auth rules pass. Installer coexistence,
  idempotence and unrelated-file protections remain covered.
- `python3 scripts/test-native-service.py`: all 13 tests passed on macOS and
  Linux. Existing service-controller behavior is unchanged.
- `scripts/check-local.sh`, already invoked by the Linux workflow, includes both
  test files. Hosted GitHub Actions has not run. Rust/engine code was unchanged
  and was not rebuilt for this client-only feature.
- Installed the helper through `scripts/install-qwen-native-api.py`. Reinstall
  was idempotent; the launcher and 19 profile/configuration files across ordinary
  and isolated trial profiles retained their byte digests. No private content
  was printed or committed.
- The installed command against the existing tunnel at `127.0.0.1:18084`
  returned `connection_changed: false`, native model `strata-native-iq3-s`,
  `worker: ready`, and `ready: true`. This used only GET status; no GPU generation
  or administrative mutation was sent.
- Owned remote CPU-test directory and local test bytecode were removed after
  verification. Final source, report and installed helper remain available.

The active runtime and tunnel remain unchanged. This feature is ready for
independent QA; the checks do not establish long-term server stability or speed.
