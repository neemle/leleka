# Gateway ports (STRA-338 S16)

The HTTP/Responses gateway (`strata-control`, binary `strata-next`) talks to everything outside the request through five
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
Completions translation) is the crate `leleka-gateway-domain` (layer L2); `strata-control` re-exports it under the old paths.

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
* Not behind the `Clock` yet: the activity stamps of the worker supervisors (`last_activity`), the request log, the
  metrics counters and the stall watchdog. They run inside the engine-side loops, are per event, and are tracked with the
  `instant-now` ratchet in `architecture-baseline.json`.
