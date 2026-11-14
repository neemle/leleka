//! The `/metrics` document and the process uptime.

use super::{AppState, RECENT_REQUESTS, WorkerState};

/// What one `/metrics` request reads from the process, once, so every block describes the same moment.
struct Gathered {
    worker: crate::worker::WorkerStatus,
    busy: bool,
    queued: usize,
    elapsed_ms: Option<u64>,
    memory: serde_json::Value,
    hardware: serde_json::Value,
    hardware_static: serde_json::Value,
    telemetry: serde_json::Value,
    history: serde_json::Value,
}

impl Gathered {
    async fn collect(state: &AppState) -> Self {
        let worker = *state.engine.worker.read().await;
        let generation = worker.metrics;
        let lifecycle = state.lifecycle.snapshot();
        let memory = state.model.memory.status();
        let (hardware, hardware_static, telemetry, history) = state.model.memory.hardware();
        let busy = generation.active_since.is_some();
        let elapsed_ms = generation
            .active_since
            .map(|start| start.elapsed().as_millis().min(u64::MAX as u128) as u64);
        Self {
            worker,
            busy,
            queued: lifecycle.generation_jobs.saturating_sub(usize::from(busy)),
            elapsed_ms,
            memory,
            hardware,
            hardware_static,
            telemetry,
            history,
        }
    }

    /// The value while a request is running, `null` otherwise.
    fn while_busy(&self, value: &serde_json::Value) -> serde_json::Value {
        if self.busy {
            value.clone()
        } else {
            serde_json::Value::Null
        }
    }

    fn engine_state(&self, phase: Option<&str>) -> serde_json::Value {
        if self.worker.state != WorkerState::Ready {
            serde_json::to_value(self.worker.state).unwrap_or(serde_json::Value::Null)
        } else if self.busy {
            serde_json::json!(if phase == Some("prefill") {
                "reading"
            } else {
                "generating"
            })
        } else {
            serde_json::json!("idle")
        }
    }

    fn live(&self) -> serde_json::Value {
        let phase = self.telemetry["phase"].as_str();
        let phase_value = phase.map_or(serde_json::Value::Null, |p| serde_json::json!(p));
        serde_json::json!({
            "state": self.engine_state(phase),
            "active": self.busy,
            "queued": self.queued,
            "phase": self.while_busy(&phase_value),
            "prompt_tokens": self.while_busy(&self.telemetry["request"]["prompt_tokens"]),
            "generated": self.while_busy(&self.telemetry["request"]["generated_tokens"]),
            "elapsed_s": self.elapsed_ms.map(|ms| (ms as f64 / 100.0).round() / 10.0),
            "tok_s": self.while_busy(&self.hardware["tok_s"]),
            "tok_s_mean": self.while_busy(&self.hardware["tok_s_mean"]),
            "prefill_tok_s_mean": self.while_busy(&self.hardware["prefill_tok_s_mean"]),
            "prompt_read": null, "prompt_total": null, "max_tokens": null, "tok_s_window_s": null,
        })
    }

    fn engine(&self, state: &AppState) -> serde_json::Value {
        serde_json::json!({
            "model": state.model.name,
            "max_context": self.worker.max_context.or(self.worker.known_max_context),
            "images": state.model.vision.is_some(), "version": env!("CARGO_PKG_VERSION"),
            "api_monitor": state.services.monitor.enabled(),
            "settings": self.telemetry["settings"].clone(),
        })
    }

    /// Identity, queue and memory gate of the process.
    fn process_block(&self, state: &AppState) -> serde_json::Value {
        let queue_capacity = state
            .engine
            .client
            .as_ref()
            .map(|engine| engine.queue_capacity());
        let queue_used = state
            .engine
            .client
            .as_ref()
            .map(|engine| engine.queue_used());
        serde_json::json!({
            "schema_version": 1,
            "scope": "control_plane_process",
            "model": state.model.name,
            "worker": self.worker.state,
            "up": self.worker.state == WorkerState::Ready,
            "active": self.busy,
            "active_elapsed_ms": self.elapsed_ms,
            "queue_capacity": queue_capacity,
            "queue_used": queue_used,
            "memory": {
                "level": self.memory["gate"]["level"].clone(),
                "gate_rejections": state.model.memory.gate_rejections(),
                "available_bytes": self.memory["gate"]["available_bytes"].clone(),
            },
        })
    }

    fn generation_block(&self, state: &AppState) -> serde_json::Value {
        let generation = self.worker.metrics;
        let decode_rate =
            crate::metrics::token_rate(generation.done_generated_tokens, generation.done_decode_ms);
        serde_json::json!({
            "generation": generation,
            "done_decode_tokens_per_second": decode_rate,
            "engine": self.engine(state),
            "live": self.live(),
        })
    }

    fn requests_block(&self, state: &AppState, all_requests: bool) -> serde_json::Value {
        let (requests, requests_kept, totals) = match self.worker.metrics.history {
            Some(history) => (
                history.requests((!all_requests).then_some(RECENT_REQUESTS)),
                history.kept(),
                history.totals(),
            ),
            None => (Vec::new(), 0, serde_json::Value::Null),
        };
        serde_json::json!({
            "requests": requests,
            "requests_kept": requests_kept,
            "totals": totals,
            "api_uptime_s": uptime_s(state),
            "supervisor": supervisor_block(),
        })
    }

    fn hardware_block(self, state: &AppState) -> serde_json::Value {
        serde_json::json!({
            "hardware": self.hardware,
            "hardware_static": self.hardware_static,
            "history": self.history,
            "telemetry": self.telemetry,
            "time": state.services.clock.unix_time().as_secs_f64(),
        })
    }
}

/// `into` extended by the members of `part`, in order.
fn merged(mut into: serde_json::Value, part: serde_json::Value) -> serde_json::Value {
    if let (Some(into), serde_json::Value::Object(part)) = (into.as_object_mut(), part) {
        into.extend(part);
    }
    into
}

/// The `/metrics` document. `schema_version` stays 1: the members below `generation` are the Python Monitor's
/// (`engine`, `live`, `requests`, `requests_kept`, `totals`, `hardware`, `hardware_static`, `history`, `time`) and were
/// added beside the native ones, which are unchanged.
pub async fn metrics_document(state: &AppState, all_requests: bool) -> serde_json::Value {
    let gathered = Gathered::collect(state).await;
    let document = gathered.process_block(state);
    let document = merged(document, gathered.generation_block(state));
    let document = merged(document, gathered.requests_block(state, all_requests));
    merged(document, gathered.hardware_block(state))
}
/// Seconds since the API started, on the state's clock.
pub(crate) fn uptime_s(state: &AppState) -> u64 {
    let now = state.services.clock.system_time();
    now.duration_since(state.services.started_at)
        .map_or(0, |d| d.as_secs())
}

/// The supervisor's own account (`LELEKA_STATUS_FILE`, set by `leleka run`): restarts and uptime of the service.
/// `null` when this process was not started by a supervisor, or the file cannot be read.
pub(super) fn supervisor_block() -> serde_json::Value {
    let Some(path) = crate::env_settings::supervisor_status_file() else {
        return serde_json::Value::Null;
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return serde_json::Value::Null;
    };
    let Ok(status) = serde_json::from_str::<serde_json::Value>(&text) else {
        return serde_json::Value::Null;
    };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    serde_json::json!({
        "phase": status["phase"],
        "restarts_total": status["restarts_total"],
        "uptime_s": status["started_unix"].as_u64().map(|started| now.saturating_sub(started)),
        "last_restart_reason": status["last_restart_reason"],
    })
}
