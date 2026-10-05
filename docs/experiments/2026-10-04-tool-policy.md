# Native tool choice and single-call policy — STRA-31

Date: 2026-10-04. Native Responses supports `tool_choice: "none"` by omitting
current tool declarations from the model prompt and refusing generated callable
items. Original tools/choice metadata and historical tool replay are preserved.
`parallel_tool_calls: false` now enforces at most one function/custom call across
namespaces. The prompt guides the model; complete and live paths enforce the
count before publishing a disallowed call. Auto/default behavior remains intact.

See [the policy contract](../api-contract.md#tool-choice-and-call-count) and its
official API reference. This controls tool calls in one response, not concurrent
GPU requests or token-level constrained sampling. In a live stream the first
valid call may already be visible before a later violation fails the response;
it cannot be retracted. Required/named/allowed-tools choices remain unsupported.

## Evidence

- Rust 1.99.0: all 141 library tests passed, including prompt equivalence between
  none and no declarations, retention of historical calls/results, validation of
  hidden declarations, original response metadata, and rejection of two mixed
  function/custom calls when only one is allowed. Clippy all-targets with
  warnings denied, fmt and diff checks passed.
- `smoke-tool-policy.py` passed 36 CPU HTTP cases on macOS debug and Linux
  x86_64 musl release: nine policies/outputs × JSON/SSE × reasoning none/low.
  The matrix covers auto/default two calls, false zero/one function/one custom/two
  calls, and none with plain text or forbidden custom/mixed calls.
- Accepted arguments and Unicode custom input were preserved
  exactly (zero tolerance); text returned exactly `OK`. Tools, metadata, effective
  default choice and parallel flags matched the request.
- Violations returned JSON 502 or terminal SSE `response.failed`. SSE sequence
  numbers remained contiguous. None published zero callable items; ordinary live
  false mode published only the first valid function call, with no second custom
  item/input events. Buffered reasoning published no callable items on failure.
- Unsupported required/named choices returned 501 without additional generation.
  The smoke is wired into Linux CI. Hosted GitHub Actions has not run.

Private preview:
`~/.local/share/strata-next/bin/strata-next-linux-x86_64-musl-tool-policy-preview`,
**17,440,336 bytes**, SHA-256
`a13719af9b7ad28821b09ddaffc3b75b8949a3dd4798512a1c19c50dbcf8db9a`.
Adjacent private JSON records source revision and checks. The isolated remote
fixture directory and release intermediates were removed; the final executable
remains private. The active GPU trial and existing tunnel were preserved, with
no inference or management mutation sent to them.

No real-model policy-following quality, speedup or sustained stability is claimed.
This is a development candidate ready for QA, not an upgrade of the qualified
user trial.
