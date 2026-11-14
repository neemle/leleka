# Gateway ports (STRA-338 S16)

The layers, the engine-side ports and the architecture gates are on `hexagonal.md`; this page is the gateway half.

The HTTP/Responses gateway (`leleka-control-plane`, binary `leleka-api`) talks to everything outside the request through five
small traits in `control-plane/src/ports/`. `AppState` holds `Arc<dyn Port>` (type aliases `SharedClock`,
`SharedEngine`, `SharedResponseStore`, `SharedToolHub`, `SharedVisionEncoder`), never a concrete adapter. The real
adapters are chosen in one place, `serve()` in `control-plane/src/serve.rs` (the composition root, called from `main.rs`).

`AppState` (`app/state.rs`) is grouped by responsibility, and the ports sit in the group they belong to:

| Group | Holds | Ports |
|---|---|---|
| `lifecycle` | admission, drain, in-flight count | |
| `engine: EngineLink` | `client`, `control` channel, `worker` status, `pool`, `queue_timeout` | `EngineClient` (`engine.client`) |
| `http: HttpPolicy` | `api_key`, `cors`, `trusted_origins` | |
| `model: ModelView` | `name`, `aliases`, `tokenizer`, `chat_template`, `prefix_cache`, `memory` | `VisionEncoder` (`model.vision`) |
| `services: Services` | `settings`, `monitor`, `started_at` | `ResponseStore`, `ToolHub`, `Clock` |

The pure part of the gateway (request sampling, the reasoning budget, the model-family codec, JSON ordering, the Chat
Completions translation) is the crate `leleka-gateway-domain` (layer L2); `leleka-control-plane` re-exports it under the old paths.

| Port | Trait file | What the gateway asks | Real adapter |
|---|---|---|---|
| `EngineClient` | `ports/engine.rs` | `submit(command, queue budget)`, `queue_capacity()`, `queue_used()` | `adapters/channel_engine.rs`: the `mpsc` channel plus `queue::enqueue_with`. The worker supervisor, the runtime backend worker and the pool dispatcher read the other end; they stay behind the port. |
| `ResponseStore` | `ports/response_store.rs` | `transcript`, `response`, `input_page`, `insert`, `delete`, `count` | `responses/history_adapter.rs`: `ResponseHistory` (64 entries, byte limit) and, with `response_history_dir`, the checksummed disk snapshot of `history_store.rs`. A durable commit runs on the blocking pool. |
| `Clock` | `ports/clock.rs` | `now()` (tokio `Instant`), `system_time()`, `unix_time()` | `adapters/system_clock.rs` |
| `ToolHub` | `ports/tool_hub.rs` | `status`, `template_tools`, `call`, `close` | `mcp::Hub` (`adapters/mcp_tool_hub.rs`) |
| `VisionEncoder` | `ports/vision.rs` | `encode_all(sources)` (takes the engine/encoder GPU gate), `combine(images)` | `vision::Vision` (`adapters/vision_encoder.rs`); the resident process lifecycle (`start`, `unload`, `restart`, `close`) is not a port and stays with the worker supervisor and `main`. |

## Dependency picture

```
              HTTP (axum)                       composition root: main.rs serve()
   routes: app::router, responses::*,                   |
   server_api::*, models_api::*  -- State<AppState> ----+--- picks the adapters below
                  |
                  v
      domain handlers (responses/, server_api/, ...)
                  |  call only the traits
                  v
   +-----------+---------------+-------------+---------+--------------+
   | Clock     | EngineClient  | ResponseStore| ToolHub | VisionEncoder|    control-plane/src/ports/
   +-----------+---------------+-------------+---------+--------------+
        ^              ^               ^            ^           ^
        |              |               |            |           |
  SystemClock    ChannelEngine   HistoryResponse-  mcp::Hub  vision::Vision    adapters, one per port
                 (mpsc channel)  Store (memory +   (stdio/    (strata-vision
                  |               disk snapshot)    http)      process)
                  v
        worker::run_supervised / backend_worker::run_backend_worker (gRPC runtime-client) / pool::dispatch
```

## Rules

* A port is called once per request or once per process. No port is called per token or per stream event: the streaming
  loops read the plain `mpsc` receiver of the command, so the trait objects cost one virtual call per request.
* A port method returns a boxed future (`ports::BoxFuture`) so the trait is object safe without a new dependency.
* `EngineClient::submit` keeps the queue semantics of `queue::enqueue`: with a budget the worker must claim the command
  before the deadline; the deadline is measured on the injected `Clock`.
* Fakes for every port are in `ports/fakes/` (`ScriptedEngine`, `MemoryResponseStore`, `ManualClock`, `FakeToolHub`,
  `FakeVisionEncoder`). `control-plane/tests/ports_fakes.rs` drives the real `/v1/responses`, `/mcp` and metrics handlers
  through them, and `queue.rs` has a test of the queue deadline on a `ManualClock`.
* The request's own stamps read the `Clock`: `Observe.clock` (the router builds it from `services.clock`) goes into the
  request record `ReqCtx`, which stamps `admitted`, `engine_start`, `first_token` and the line written at the end with it.
  The backend worker's `serve_one` and `conclude` and the stdio worker's `combine_done` take the start and end of a
  request, and the `last_activity` stamps at the start and the end of a request, from `ObsHandle::now()` (the clock of the
  request's record; the system's when the request has none). Those are a few stamps per request and none per streamed token
  or event.
* Still direct `Instant::now()`, tracked with the `instant-now` ratchet in `architecture-baseline.json`: the activity
  stamps of the worker supervisors at attach or `READY` and per engine line, the per-event progress stamps and the cancel and stop-drain deadlines
  inside the streaming loops, the metrics counters, the MCP hub and server, the model fetch, the memory, prefix and
  hardware views, the request monitor and the stage trace.

## Composition root

`serve()` in `control-plane/src/serve.rs` is the list of start-up phases in the order they must run (load the config and
the history, check the host, resolve the embedded engine, provision, bind, build the state, MCP, codec, vision, prompt
switches, runtime worker, worker or pool, idle unload, serve, stop). Each phase is a function of at most 30 lines in
`serve/state.rs`, `serve/engine.rs` or `serve/http.rs`; `serve` keeps no logic of its own. The order matters: the image
encoder starts before the engine (a GPU encoder takes its VRAM first), and the state is handed to the router by value so
that the engine channel closes when the server stops.

## The offline commands stay in `leleka-control-plane` (S10, STRA-352)

The offline KAR/GGUF commands (the `model_*` and `kar_*` groups under `control-plane/src/cli/`, with the code they call:
the ggml bridge, `kar*`, `native_pack`, `derived_*`, `mtp_*`, `tensor_export`, `gguf_*`) are not moved out of
`leleka-control-plane`. This is the owner default the integration session gave for S10: one crate and one binary,
`leleka-api`, with the offline groups beside the service group (`operations`). The seam for a later move is the dispatch
in `cli.rs`: each group owns its own `run`, so a second binary or a feature split can take the offline groups without
touching the gateway. Nothing in the gateway track depends on that move, and it needs a release decision (a second
binary to package), so it stays open.

## Domain crate

`leleka-gateway-domain` (layer L2) holds the pure protocol: sampling, the reasoning budget, the model-family codec, JSON
ordering, the Chat Completions translation and, since S21 wider, `responses/` (the `CreateRequest` type and its
validation, the prompt rendering, the reading of tool calls and reasoning out of the model text, the response object with
its event stream). `leleka-control-plane` keeps `responses::*` as re-exports and wrappers: the HTTP handlers, the history, the
streaming loops, the process switches (tool-call recovery, prompt date) and the log lines stay there. The Harmony prompt
of a gpt-oss request (`harmony_conversation`, `harmony_render`, `PromptDate`, `civil_date`) is in the domain too; only the
process-wide prompt date, `today()` and `render(request)` (which reads them) stay in `responses/harmony_prompt.rs`, next to
the byte-exact prompt tests. The pure part of the Anthropic Messages adapter (`messages/`: the request as a Responses request, and the reply fields,
stop reason, usage and error envelope) is in the domain as well; the route layers, the SSE adaptation and the HTTP error
responses stay in `leleka-control-plane`. What is not moved: `ReasoningStream` and the SSE loops of `responses/stream/`, the
Chat Completions handler around the domain translation, and `harmony_family::GptOssCodec` (it reads a GGUF from disk).
