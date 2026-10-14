# Remaining Strata port: status, divergences and call sites

Everything here is verified without a GPU. Items are numbered as in the port brief. Oracle = the Python server and
engine under `engine/strata`.

## 1. Vision over HTTP

| Piece | Rust | Oracle |
| --- | --- | --- |
| Image parts, three dialects | `control-plane/src/chat.rs` (`image_url`), `messages.rs` (`image` blocks), `responses.rs` (`input_image`) | `serve/frontend.py` `_parts_of`, `_image_source`, `images_of` |
| Template with picture items | `prompt.rs` (`Part`, `render_with_images`) | `serve/chat_template.jinja` |
| Encoder client, cache, `ENC` protocol | `control-plane/src/vision.rs` | `serve/server.py` `Vision`, `tools/vision/strata_vision.cpp` |
| Pad expansion, SVE1 files, M-RoPE positions | `crates/serving-policy/src/vision.rs` (existing) | `Service.prepare`, `generate.cpp` |
| `GENI` line | `wire.rs` (existing) | `StrataEngine.generate` |

Flow of a request with pictures: parse the part in the dialect adapter (all three reduce to a Responses
`input_image`), `render_request` writes `<|vision_start|><|image_pad|><|vision_end|>` per picture and returns the
sources in prompt order, the prompt is tokenized, `expand_images` encodes the pictures (holding `Vision::gate`, the
mutex the worker also holds for every generation, so encoder and engine never share the GPU), turns each pad that
follows `<|vision_start|>` into one pad per image token (a pad anywhere else stays literal text), concatenates the SVE1
files into a per-request `req-*.sve` and puts its path in `Generate.embeddings` (`GENI`). The reasoning-budget
wrap-up pass re-sends the same embeddings. The file is removed when the last clone of the request is dropped.

Configuration: a top-level `vision` object `{exe, mmproj, model, gpu, threads, max_tokens, cuda_device}` (as in the
Python config). It needs an engine and refuses `lazy_load` (`lazy loading is text-only`). `strata-vision` starts
before the engine, stops when the engine is unloaded and starts again before the next load. `/props`, `/v1/status`,
`/api/health` and `/v1/models` report `images`/`modalities`/`architecture` accordingly.

Goldens: `control-plane/tests/fixtures/golden/vision_dialects.json` is recorded from the real Python handlers and
template by `gen_goldens.py vision_dialects`; `tests/vision_http.rs` replays all fourteen requests over HTTP against
the mock engine and a stand-in encoder (`tests/fixtures/fake_vision.sh`) and compares prompt text and picture order.
`crates/serving-policy` already golden-tests the base64 decoder, sources, expansion and position table.

Deliberate divergences:

1. WebP, TIFF, AVIF and other formats `stb_image` cannot read are refused with a clear 400. Python converts them
   with Pillow; the Python-free serving path has no decoder for them.
2. A fetched `http(s)` image is capped at 64 MiB and a network failure is a 400 naming it (Python: no cap, an
   unhandled `URLError`).
3. `req-*.sve` files are deleted with the request (Python leaves them in its temp directory).
4. `count_tokens` / `input_tokens` render the prompt with one pad per picture and never start the encoder, as the
   Python `_count_tokens` does; the true count only exists after encoding.
5. Local file paths are accepted as image sources exactly as in Python. This lets an API client name any file the
   server can read as an image (the bytes only reach the encoder), so run the server behind an API key.
6. The Chat adapter is stricter than Python's: image parts only in user messages, unknown part keys rejected.
   An image beside a `tool_result` in a Messages user turn is kept (Python drops it).

## 2. Reasoning budget on the live path

The budget was already wired when this item started (`wire::ReasoningPlan` built by `responses.rs::reasoning_plan`,
executed in `worker.rs::generate`: count thinking tokens with `serving_policy::reasoning::BudgetTracker`, send `STOP`
at a clean point, discard the tokens until that pass's `DONE`, deliver the wrap-up tokens, re-submit `prompt + segment
+ wrap-up` with `max_new - generated`, report one combined `DONE`); `docs/offline-port.md` still called it open.
What was missing was evidence on that path, because `reasoning_budget_oracle.rs` replays the pure port
(`reasoning_budget::run`), not the worker:

* `control-plane/tests/reasoning_budget_live.rs::the_live_worker_matches_python_service_run` plays the 288 non-cancel,
  non-empty-prompt cases of the real-`Service.run` golden through the real worker supervisor and a scripted engine
  process (`tests/fixtures/scripted_engine.rs`, compiled with `rustc` at test time; it honours `STOP` between tokens)
  and compares every engine request (prompt, `max_new`), the finish reason, the completion tokens and the delivered
  text with Python. A mutation of the budget comparison fails it at case 2.
* `the_budget_applies_on_the_responses_http_path` runs `/v1/responses` (buffered and streamed) through the real router,
  tokenizer and template: reasoning, wrap-up text, answer, `output_tokens`, and the second engine request.

Not applicable: the Chat and Messages adapters pin thinking off (`reasoning: none`), so `reasoning_budget_tokens`
has no effect there; the Python server accepts it in every dialect because it thinks by default.

## 3. MTP with non-greedy sampling (host side)

Oracle: `engine/strata/src/program/generate.cpp` (the `--serve` request setup at 5362-5382, the verify loop at
5489-5620), `include/strata/core/coupled_draft.hpp`, `MtpDrafter::set_draft_sampling/set_draft_history`.

Already in the tree (not touched): Philox, the sampler chain and the coupled draft arithmetic
(`crates/sampler-ref`, fixture-tested against the Original headers), `original_sampler.rs` host helpers, the actor's
`CoupledDraftHost`, `OriginalSpecController` (`coupled` flag, exact-match acceptance), `OriginalServeEngine`'s
history-staged check.

New:

* `crates/sampler-ref/src/serve.rs` - `ServeSampling`: `req_sp` construction (greedy iff `temperature <= 0`,
  `seed == 0` takes one steady-clock tick, `min_p` clamped, `penalty_last_n >= 0`, `counter = 0`), `window(p,
  consumed, window)` (counter `p`, the `T x hist_n` literal penalty rows), `draft_history_due` (the exact
  `hist_n > 0 && mtp.coupled() && !eos && produced < max_new` condition), `draft_history` (ring base),
  `draft_params` (`coupled_ready && !greedy && temperature > 0`), `draft_counter`, plus `window_rows` (the `T` rule
  with the confidence floor) and `settle_window` (acceptance and the emit loop with eos and `max_new`).
* `crates/sampler-ref/tests/serve_loop.rs` - the whole serve loop on a toy model with a noisy, optionally
  subset-headed draft: 768 combinations of sampler settings (top_k / top_p / min_p / the four penalties up to the
  4096 cap), prompts, window sizes, draft chains with and without a confidence floor, coupled and argmax drafts, and
  the seed-0 clock fallback. The speculative token stream equals plain sampled decoding in every one; with a draft
  equal to the target every coupled draft is accepted and argmax drafts are not. Mutating the window counter or the
  draft counter (`cell + 1`) fails the suite.
* `crates/leleka-runtime/src/qwen_forward/original_sampled_serve.rs` - `SampledServe`: the same for the cuda-driver
  types (`SamplerParams` blob, `DriverWindow` with the history to upload), cross-checked against `original_sampler.rs`
  (`penalty_rows`, `coupled_hist_base`, `target_params`, `request_params`). Its tests run in
  `crates/sampler-ref/oracle/run_port_host_tests.sh` (macOS) and as ordinary crate tests on Linux.

Call sites for the serve host (nothing in `backend.rs` or `original_serve_*.rs` was edited):

| Where | Call |
| --- | --- |
| request start, after `request_sampler(..)` | `SampledServe::new(&params, clock_seed(), actor.coupled())`; `verifier.set_sampling(s.driver_params())`; `verifier.set_history(s.hist_n())`; `actor.set_draft_sampling(s.driver_params())` |
| `OriginalServePort::run_window` | `s.window(position, consumed, inputs)` -> `NativeHeadSampling { position, params, history, history_len: hist_n, enabled: true }` |
| `OriginalServePort::stage_draft_history` | only when `s.draft_history_due(eos, produced, max_new)`: `actor.set_draft_history(consumed, next)` |
| `OriginalServePort::draft_committed(.., coupled)` | `coupled = s.coupled_active()` |
| `backend.rs` `generate_mtp_resume` | drop the `sampling is unavailable with MTP` branch and pass the `request_sampler` result to the port |

Still GPU-bound: the device sampler and verifier assets are unsealed, so nothing above has run on a device; the
host sampler of the plain path (`step_sampler.rs`) remains the only live sampled path.
