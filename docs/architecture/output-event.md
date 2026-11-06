# OutputEvent: the canonical output of a model in the gateway (STRA-338 S23)

One page: how model output reaches the Responses and Messages answers for each family, every place that branched on the family, the
canonical `OutputEvent` that replaced the family-specific text between the decoder and the answer, and what is left.
Every statement was read from the code at `cbc1a9587` (before) and at the tip of `claude/hexagonal-s23` (after). Detail pages:
`hexagonal.md` (layers and ports), `gateway-ports.md` (the five gateway ports), `tech-debt.md` (what a step moved but did not fix).

## How output flows today

The engine side hands the gateway `wire::Event::{Token(id), Done, Error}` (gRPC `EngineClient`, or the worker pool for gpt-oss). The
gateway turns ids into a response in four places that differ only in when they publish:

| Consumer | Source file | Chosen when | Publishes |
|---|---|---|---|
| plain-text stream | `responses/stream/text.rs` | no tools, no reasoning, no structured output | text deltas as UTF-8 completes |
| tool-call stream | `responses/stream/tool_run.rs` | tools declared, no reasoning | text and each whole call as it completes |
| buffered stream | `responses/stream/buffered.rs` | reasoning on or structured output | reasoning deltas live; the rest after DONE |
| buffered answer | `responses/create/answer.rs` | `stream: false` | the whole response |

Chat Completions (`chat/`) and Messages (`messages/`) do not read model output at all: they call the Responses handler and rewrite its
JSON or SSE events, so they never knew the family.

| Question | Qwen3.5 | gpt-oss |
|---|---|---|
| Generation ends on | `<\|im_end\|>`, `<\|endoftext\|>` (`terminal_ids`) | `<\|return\|>`, `<\|call\|>`, `<\|endoftext\|>` |
| Ids to bytes | tokenizer, one id at a time, no state | `HarmonyDecoder`: parses Harmony messages, writes Qwen-style markup |
| Reasoning | the prompt opens `<think>` (effort other than `none`); the model closes with `</think>` | always: the analysis channel becomes the text before `</think>` |
| Tool calls | `<tool_call><function=NAME><parameter=P>..` read by `tool_output` | commentary channel JSON becomes the same markup (`tool_markup`), read by the same parser |
| Usage | `Done` (prompt, generated, reused); reasoning tokens counted from the ids up to `</think>` | the same |
| Finish | `Done.finish` Stop, Length, Cancel | the same |
| Errors | `Event::Error` or a closed source: `response.failed`, or a 502 / memory refusal when buffered | the same |

Before S23 the markup text (`</think>`, `<tool_call>`) was the canonical form: every stream loop owned a piece of the reader
(`drain_utf8`, `ReasoningStream`, `tool_output::Incremental`, `decode_generation_noted`), and gpt-oss worked only because its decoder
wrote that markup.

## Where the family was asked (before)

| Site | What it did | After S23 |
|---|---|---|
| `gateway-domain/responses/effort.rs` `reasoning_enabled(request, family)` | `family == GptOss` means always reasoning; used by `text.rs` (which stream), `buffered.rs`, `answer.rs`, `reasoning.rs` | `reasoning_enabled(request, codec)` reads `TextCodec::always_reasons()` |
| `responses/create/admit.rs` `check_live_features` | gpt-oss: refuse samplers the worker `GEN` line lacks | `TextCodec::sampling_limit()` (the message is the family's) |
| `responses/create/admit.rs` `apply_sampling_defaults` | gpt-oss: drop the samplers it lacks | the same capability |
| `responses/stream/*.rs`, `create/answer.rs` | `tokenizer.decoder()` bytes, then `</think>` and `<tool_call>` scanning in each loop | `TextCodec::output_decoder(plan)` returns `OutputDecoder`; the loops read `OutputEvent` |
| `responses/intake/parts.rs` `render_prompt` | `match family`: ChatML template with control-token marks, or the Harmony renderer | unchanged (input side, see below) |
| `responses/intake.rs` `expand_images` | needs the Qwen tokenizer (`qwen()`) for pictures | unchanged (input side) |
| `responses/reasoning.rs` `reasoning_plan` | reasoning budget uses the Qwen tokenizer (`qwen()`) | unchanged (Qwen-only feature) |
| `serve/engine.rs` | the runtime backend counts with the Qwen tokenizer (`qwen()`) | unchanged (composition) |
| `serve/state.rs` | builds `GptOssCodec` when `gptoss_gguf` is set | unchanged (composition root) |
| `config/*`, `preflight.rs` | `gptoss_gguf` option checks | unchanged (configuration) |

## The canonical type

`leleka_gateway_domain::output` (pure, no IO, no tokio):

```text
OutputEvent::ReasoningDelta(String)                  a piece of reasoning to show; not an item
OutputEvent::Reasoned { text, complete, tokens }     the reasoning of the response, whether the model closed it, its tokens
OutputEvent::Text(String)                            answer text
OutputEvent::Call { name, arguments: Value }         one whole call of a declared tool

OutputError::Decode(msg)   the ids could not be read, or the reasoning never ended   -> 502 detokenization_failed
OutputError::Parse(msg)    a tool call in the text is not acceptable                  -> 502 tool_call_parse_failed
```

`TextCodec::output_decoder(ReadPlan) -> OutputDecoder`. `OutputDecoder` is an enum over the families (`Bytes::Qwen`,
`Bytes::Harmony`), so a token costs a `match`, not a virtual call. Two readings, chosen by the consumer:

* `ReadPlan::Live(LivePlan { tools, recovery, keep_raw })`: text and whole calls as the bytes arrive (UTF-8 completion, then
  `tool_output::Incremental`). Every event of `push` and `finish` is final. Used by the plain-text stream and the tool-call stream.
* `ReadPlan::AtEnd(AtEndPlan { reasoning, tools, recovery, keep_raw })`: the answer is read once the generation is over.
  `push` returns only `ReasoningDelta` previews; `finish(Finish)` returns the events that make up the response (`Reasoned`, then
  `Text` and `Call` as `tool_output::parse_with` reads them, or one `Text` when the request declared no tools). Used by the buffered
  stream and the buffered answer. The two readings stay apart because the incremental and the batch tool-call readers are not the
  same function (a `</function>` left out is accepted only at the end).

`output_items(events, response_id)` turns the events into `OutputItem`s and the reasoning token count. `OutputDecoder` also exposes
what the callers log: `notes()` (calls accepted beyond the template form), `accepted_call_in_reasoning()`, `raw_text()` and
`split_text()` (the debug copy of a failed output, only when `keep_raw`).

A new family implements its bytes (or events) behind a new `OutputDecoder` arm and states `always_reasons()` and `sampling_limit()`;
no consumer changes.

## Migrated sites

| Step | Site | What it reads |
|---|---|---|
| golden | `responses/tests/output_golden.rs`, `tests/fixtures/golden/output_{cases,events}.json` | the proof harness (below) |
| 1 | `stream/text.rs` | `Live`, no tools: `Text` |
| 2 | `stream/tool_run.rs`, `stream/tools.rs` | `Live`, tools: `Text`, `Call` |
| 3 | `create/answer.rs`, `tool_recovery.rs` (`at_end_plan`, `finish_output`) | `AtEnd`: all events |
| 4 | `stream/buffered.rs` | `AtEnd`: `ReasoningDelta` live, the rest at DONE |
| 5 | `reasoning_enabled`, `admit.rs` | `TextCodec::always_reasons`, `sampling_limit` |
| 6 | the replaced readers | `decode_generation_noted`, `decoded_items`, `ReasoningStream`, `drain_utf8` copies removed |

## Identity proof

`responses::tests::output_golden` drives the real `create` handler with 66 scripted token sequences (37 Qwen3.5, 29 gpt-oss) in both modes
(stream and buffered), 132 captures, and compares status, content type and body bytes (SSE framing included; ids made of the clock and
a counter, and timestamps, are replaced) with `output_events.json`. The scripts cover: plain text, multi-byte text split over tokens,
a terminal token followed by more tokens, tools with text, one call, two calls, unknown tool, schema violation, an unfinished call
at the length limit, a missing closer, a custom tool, reasoning that closes, reasoning that never closes (length and natural stop),
reasoning that ends on whole calls, structured output valid and invalid, worker failures at the start and in the middle (also a memory
refusal), and for gpt-oss: analysis and final, final only, analysis only, a cut analysis, calls with and without analysis, preamble
and two calls, calls without declared tools, unknown tool, schema violation, invalid JSON, a non-object, a bad argument name, empty
arguments, a cut call, two finals, analysis after the answer, multi-byte text, trailing newlines. The captures were recorded on
`cbc1a9587` and have not been rewritten since. Scripts are synthetic.

Results: the golden passed unchanged after each migration step. `cargo test --no-fail-fast --all-targets` for `strata-control`,
`leleka-gateway-domain`, `leleka-gateway-text`, `leleka-harmony`, `leleka-tokenizer` and `leleka-runtime-client` on Linux (WSL), before
(`cbc1a9587`) and after, compared with `scripts/dev/test-outcomes.py compare`: 0 missing, 0 outcome changes, 13 new ids (10 unit
tests of `output/` in `leleka-gateway-domain`, the two golden tests and the ignored `regenerate_output_golden`); 515 ok / 1 ignored
before, 527 ok / 2 ignored after. The tests that read the replaced code (`reasoning_marker_and_unicode_split_at_every_byte`, the
unclosed-reasoning test, the utf8 test) keep their ids and now read through the new decoder. `cargo check --all-targets` and
`cargo clippy --no-deps --all-targets -- -D warnings` for `strata-control` and `leleka-gateway-domain`: 0 warnings. `rustfmt --check`
on the changed files: no diff. `check-limits.py --base origin/claude/hexagonal-integ`, `check-architecture.py` and
`check-ci-coverage.py`: green; `architecture-baseline.json` tightened (`dyn-trait` gateway-domain 5 to 4, strata-control 14 to 12).
No performance claim is made: the buffered readings now decode each token as it arrives instead of once at the end, which was
not measured.

## Behaviours kept on purpose

These are in the golden, so the migration could not change them silently:

* gpt-oss: a call when the request declares no tools is not an error: its markup stays in the answer text.
* gpt-oss: invalid JSON, a non-object, or an argument name that cannot be passed on is a decode error (`detokenization_failed`) at
  the end of the call, while an unknown tool or a schema violation is a parse error (`tool_call_parse_failed`) after the whole
  generation was read. A decode error wins over an earlier parse problem because decoding finishes first.
* Reasoning that never closes: at the length limit it is an incomplete reasoning item; on a natural stop it is an error, unless the
  text ends on whole calls of declared tools, which then become the answer (the live reasoning deltas have already shown the call
  text).
* The index in `call_<response>_<n>` counts answer items in the buffered readings and all items in the tool-call stream, as before.
* Reasoning tokens are the tokens up to the one that completed `</think>` (for gpt-oss, the one that closed the analysis).

## Not done, and why

* **The gpt-oss adapter still writes the Qwen-style markup inside the decoder.** `HarmonyDecoder` (moved unchanged from
  `control-plane/src/harmony_family.rs` to `gateway-domain/src/output/harmony.rs`) turns Harmony messages into `</think>` and
  `<tool_call>` text, and the shared reader parses that. Reading the channels directly would change two corners that the golden
  pins: a `</think>` written inside the analysis text would stay reasoning instead of ending it, and the call-without-tools quirk
  above would need a decision. Both are behaviour changes, so they are left for a step with an owner decision.
* **Prompt rendering is still chosen by `Family`** (`intake/parts.rs`), and the picture expansion, the reasoning budget and the
  runtime backend still ask for the Qwen tokenizer (`qwen()`). They are the input side of the codec; they need a prompt-rendering
  port, not an output one.
* **`TextCodec::decoder()` and `TokenDecoder`** remain (two `dyn` mentions in `gateway-domain`) because the Harmony tests and
  `decode_all` use them. They can go with the direct Harmony reading.
* **`unsupported_gptoss_sampling`** keeps its name; it is selected by `sampling_limit()` now, and no longer by the family.
