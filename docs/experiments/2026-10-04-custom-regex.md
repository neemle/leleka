# Custom regex input validation preview — STRA-30

Date: 2026-10-04. Native Responses accepts regex-format custom tools and validates
the complete generated input before publishing a callable item. The lowered
Qwen input schema includes the regex as prompt guidance. The feature supports
top-level and namespaced tools, JSON/SSE, reasoning and continuation, preserving
input bytes and public identities.

This is **output validation, without constrained token sampling**. Invalid output
fails the response; there is no automatic repair or retry. Lark remains rejected.
The wire shape follows the official [custom tool grammar documentation](https://developers.openai.com/api/docs/guides/function-calling#regex-cfg),
read for this implementation. Exact supported syntax and resource limits are in
[the API contract](../api-contract.md#regex-custom-input-validation-preview).

## Evidence

- All 140 Rust library tests passed. New catalog checks cover whole-string
  alternation, exact Unicode/newline/whitespace, namespaces, empty-input match
  semantics, malformed patterns, unsupported lookarounds/backreferences/lazy and
  verbose/swap-greed syntax, oversized definitions, compiled-size rejection and
  aggregate request limits. Existing function/text custom and replay tests pass.
- Clippy all-targets with warnings denied, fmt and diff checks passed. The
  first Clippy run found test-module placement; moving it to the end resolved it.
- `smoke-custom-tools.py` passed on macOS debug and Linux x86_64 musl release.
  Each run executes 22 CPU fixture generations: four prior text-tool cases,
  text continuation, sixteen regex cases (valid/invalid × namespaced/top-level ×
  reasoning none/low × JSON/SSE), and regex continuation.
- Accepted input matched the exact multiline Unicode source (zero tolerance).
  Invalid buffered calls returned 502 without output; invalid SSE ended with
  `response.failed`, contiguous sequence numbers, no custom call item events and
  no custom input delta/done events. Invalid grammar declarations returned 400
  without starting a generation. Continuations returned exactly `OK`.
- The expanded smoke remains in the Linux workflow. Hosted GitHub Actions has
  not run. `regex` 1.13.1 and `regex-syntax` 0.8.11 were already in Cargo.lock;
  this change makes them direct dependencies without upgrading package versions.

Private preview:
`~/.local/share/strata-next/bin/strata-next-linux-x86_64-musl-regex-preview`,
**17,449,504 bytes**, SHA-256
`183fcdcce766244662bcf49cfe25dd1b3942586b138b97eb9602169db4d369f6`.
Adjacent private JSON records source revision and gates. The temporary Linux
fixture directory and release intermediates were removed; the final binary
remains private. The active GPU trial and tunnel were preserved, with no inference
or management mutation sent to that service.

Real-model grammar-following quality, latency and sustained stability are not
qualified. Compilation/cache bounds do not imply a total process memory bound.
Historical inputs are not revalidated under later tool definitions. Earlier valid
calls/text in an SSE stream cannot be retracted when a later call fails.
Development is ready for QA; this candidate does not replace the qualified trial.
