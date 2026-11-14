//! Serves one queued generation: asks the engine to start it, answers a refused or lost start, hands the event stream
//! to the pump, and closes the request record. It decides whether the engine stays attached after a refusal.

use super::{
    Context, Engine, GenerationCommand, Run, RwLock, Served, Started, WorkerStatus, api, fail_command, on_engine,
    prepare, pump_events, watch,
};

/// One generation, from the contract request to the terminal event the HTTP layer sees, plus its record.
pub(super) async fn serve_one(
    ctx: Context<'_>,
    shutdown: &mut watch::Receiver<bool>,
    command: &mut GenerationCommand,
    loaded: &api::LoadedModel,
) -> Served {
    let served = serve_one_inner(ctx, shutdown, command, loaded).await;
    let obs = &command.request.obs;
    match &served {
        Served::Lost(reason) => {
            obs.error(reason);
            obs.engine_restarted();
        }
        Served::Shutdown => obs.error("the service is shutting down"),
        Served::Done => {}
    }
    obs.finalize();
    served
}

/// Ask the engine to start; its answer, or why the engine could not be asked.
async fn call_start(
    engine: &Engine,
    loaded: &api::LoadedModel,
    request: api::GenerationRequest,
) -> Result<Result<api::GenerationStream, api::BackendError>, String> {
    let _span = crate::stage_trace::span("engine_start");
    let model = loaded.clone();
    on_engine(engine, move |backend| {
        backend.start_generation(&model, request)
    })
    .await
}

async fn count_failed_start(status: &RwLock<WorkerStatus>) {
    status.write().await.metrics.fail();
}

/// The engine refused the generation: fail the request; the worker is lost only when the engine itself is unavailable.
async fn answer_refused_start(
    status: &RwLock<WorkerStatus>,
    command: &mut GenerationCommand,
    error: &api::BackendError,
) -> Served {
    let message = format!("engine refused the generation: {error}");
    count_failed_start(status).await;
    fail_command(command, message.clone()).await;
    served_after_refusal(error, message)
}

/// The engine could not be asked at all: fail the request; the engine is lost.
async fn answer_lost_start(
    status: &RwLock<WorkerStatus>,
    command: &mut GenerationCommand,
    message: String,
) -> Served {
    count_failed_start(status).await;
    fail_command(command, message.clone()).await;
    Served::Lost(message)
}

/// How the worker goes on after the engine refused a generation: it is lost only when the engine itself is unavailable.
fn served_after_refusal(error: &api::BackendError, message: String) -> Served {
    if error.code == api::ErrorCode::BackendUnavailable {
        Served::Lost(message)
    } else {
        Served::Done
    }
}

fn log_generation_start(start_ms: u128, counted_input: u64, max_new: u32) {
    if leleka_obs::settings().legacy {
        // parsed by the lab scripts (scripts/cp/live_report.py, scripts/e2e/analyze_session.py)
        leleka_obs::legacy_line(&format!(
            "generation start: t_unix_ms={start_ms} prompt_tokens={counted_input} max_new={max_new}"
        ));
    }
}

/// Start the generation: the engine's stream and the request's identity, or how the worker goes on without one.
async fn start_engine(
    engine: &Engine,
    status: &RwLock<WorkerStatus>,
    command: &mut GenerationCommand,
    loaded: &api::LoadedModel,
    request: api::GenerationRequest,
) -> Result<(api::GenerationStream, Started), Served> {
    let id = request.request_id.clone();
    let counted_input = u64::try_from(command.request.token_ids.len()).unwrap_or(u64::MAX);
    status.write().await.metrics.start();
    command.request.obs.engine_start();
    // The line is written once the engine has the request, so a slow log sink cannot delay the start.
    let start_ms = crate::worker::unix_ms();
    let max_new = request.max_output_tokens;
    let started = command.request.obs.now();
    let start = call_start(engine, loaded, request).await;
    log_generation_start(start_ms, counted_input, max_new);
    match start {
        Ok(Ok(stream)) => Ok((
            stream,
            Started {
                id,
                counted_input,
                started,
            },
        )),
        Ok(Err(error)) => Err(answer_refused_start(status, command, &error).await),
        Err(message) => Err(answer_lost_start(status, command, message).await),
    }
}

pub(super) async fn serve_one_inner(
    ctx: Context<'_>,
    shutdown: &mut watch::Receiver<bool>,
    command: &mut GenerationCommand,
    loaded: &api::LoadedModel,
) -> Served {
    let request = match prepare(ctx.config, &command.request).await {
        Ok(request) => request,
        Err(message) => {
            fail_command(command, message).await;
            return Served::Done;
        }
    };
    let (stream, started) =
        match start_engine(ctx.engine, ctx.status, command, loaded, request).await {
            Ok(started) => started,
            Err(served) => return served,
        };
    let events = pump_events(stream);
    Run::new(ctx, shutdown, command, events, started)
        .run()
        .await
}
