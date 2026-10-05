# Native configuration preflight — STRA-25

`strata-next check-config [--config FILE]` validates deployment inputs without
starting a worker or binding a listener. It uses the production configuration,
key and tokenizer readers. External executables require regular-file and execute
access; bare names are searched in PATH. Embedded selection checks Linux and
payload availability without materializing it. Output excludes credentials,
arguments and raw config data; failures use fixed stage diagnostics.

## Verification on 2026-10-04

- Rust 1.99.0: 134 library tests passed; all-target Clippy with warnings denied,
  formatting and diff checks passed.
- `python3 scripts/smoke-config-check.py <binary>` passed **18 checks** on both
  macOS (debug) and Linux rnr5090 (x86_64 musl release). Checks include an occupied
  bind port, worker execution marker, real synthetic tokenizer assets, explicit
  config precedence, environment overrides, PATH/relative executable lookup,
  missing/non-executable engine, missing payload, invalid tokenizer, key-file
  permissions and malformed config/argument/tokenizer credential-echo rejection.
- Linux embedded CPU fixture passed the new positive embedded preflight check,
  then existing sealed-memfd, READY, HTTP generation, crash restart and cleanup
  tests. Embedded and external fixture outputs were exactly `A` (zero tolerance).
- The hosted Linux workflow now invokes the config smoke before packaging the
  synthetic embedded worker. Hosted GitHub Actions have not run.

Private control-plane preview: `~/.local/share/strata-next/bin/strata-next-linux-x86_64-musl-preflight-preview`
on the laptop; **17,314,312 bytes**, SHA-256
`774c5c8f8c16ddd09d1fcb075865c243a086ee8a4fee5a657f3b4fa24bb8bb68`.
It contains no embedded engine and is not installed over the user trial.
Its adjacent JSON records the source commit. Temporary fixture binaries, remote
smoke directory and release build intermediates are removed after checking.

This is a point-in-time input check. It does not verify ELF dependencies, driver,
model weights, port availability, GPU behavior or generation quality. JSON always
reports `readiness_checked: false`; `inference_configured` only indicates both
worker and tokenizer are configured. The active native endpoint and tunnel were
preserved and reported ready; that observation is not an idle-request assertion.

## Controller integration — STRA-26

`qwen-codex-ctl native-service check-config` now invokes an explicit remote
candidate with required `--binary`, `--config`, `--working-dir` and optional
`--host`. Paths are passed as quoted positional shell arguments. The client
uses a 64 KiB stdout cap, a 30-second local SSH deadline and discards stderr;
only validated report fields are returned. It neither changes the selected
connection nor invokes systemd. It uses the SSH login environment, without
sourcing service environment files.

Verification: 13 native-service tests and 8 native-API tests passed. New tests
exercise actual shell interpretation of paths containing spaces, quotes, dollar
and command-substitution syntax, selector/parser rejection, malformed or oversized
reports, credential-echo suppression, transport output bounds and a simulated
deadline. Installer execution twice left the launcher and 19 profile files
byte-identical.

The installed controller passed a real SSH check against the private Linux
preflight preview with synthetic tokenizer/configuration and a marker executable.
The config named the already occupied trial port 18082; validation succeeded,
the marker was never created, and invalid config failed without echoing its
fixture secret. Active PID 4031422/start ticks 558428413, readiness and tunnel
were preserved. The isolated remote files were removed afterwards. No model,
GPU, performance or independent-QA qualification was performed by this check.
