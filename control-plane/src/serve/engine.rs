//! The engine side of `serve`: the runtime backend worker, the worker process or pool, and the idle-unload loop.

use std::{sync::Arc, time::Duration};

use tokio::{
    sync::{mpsc, watch},
    task::JoinHandle,
};

use leleka_control_plane::{
    BoxError, app, backend_worker::BackendWorkerConfig, config::Config,
    runtime_config::RuntimeBackend, tokenizer, worker,
};

use super::{GrpcBackend, Tasks, Vision};

/// The Qwen tokenizer the runtime backend counts with. The runtime backend is the Qwen path: the gpt-oss family has no
/// runtime block (config rejects the mix).
pub(super) fn qwen_tokenizer(state: &app::AppState) -> Result<Arc<tokenizer::Tokenizer>, BoxError> {
    let codec = state
        .model
        .tokenizer
        .as_ref()
        .and_then(|codec| codec.qwen());
    Ok(codec
        .cloned()
        .ok_or("runtime requires the tokenizer assets (runtime.tokenizer_dir)")?)
}

/// The worker configuration and the gRPC connection of a `runtime` block.
pub(super) fn runtime_parts(
    mut runtime: RuntimeBackend,
    state: &app::AppState,
) -> Result<(BackendWorkerConfig, GrpcBackend), BoxError> {
    let tokenizer = qwen_tokenizer(state)?;
    let token = std::mem::take(&mut runtime.token);
    let handle = tokio::runtime::Handle::current();
    let backend = GrpcBackend::new(handle, runtime.address, token);
    Ok((worker_config(runtime, tokenizer, state), backend))
}

pub(super) fn worker_config(
    runtime: RuntimeBackend,
    tokenizer: Arc<tokenizer::Tokenizer>,
    state: &app::AppState,
) -> BackendWorkerConfig {
    BackendWorkerConfig {
        tokenizer,
        model: runtime.model,
        runtime: runtime.runtime,
        max_context: runtime.max_context,
        max_output_tokens: runtime.max_output_tokens,
        generation_timeout: runtime.generation_timeout,
        stall_timeout: runtime.stall_timeout,
        attach_retry: runtime.attach_retry,
        health_interval: runtime.health_interval,
        cancel_drain_timeout: Duration::from_secs(20),
        prefix_view: Some(state.model.prefix_cache.clone()),
        memory_view: Some(state.model.memory.clone()),
    }
}

/// The engine side: the runtime backend worker (when configured), then the worker process(es).
pub(super) async fn start_engine(
    state: &mut app::AppState,
    config: &mut Config,
    vision: Option<Arc<Vision>>,
    shutdown: &watch::Receiver<bool>,
) -> Result<Tasks, BoxError> {
    let mut tasks = Tasks {
        runtime: start_runtime_worker(state, config, shutdown).await?,
        ..Tasks::default()
    };
    start_workers(state, config, vision, shutdown, &mut tasks);
    Ok(tasks)
}

/// The runtime backend worker (the Rust engine over gRPC), when the config has a `runtime` block.
pub(super) async fn start_runtime_worker(
    state: &mut app::AppState,
    config: &mut Config,
    shutdown: &watch::Receiver<bool>,
) -> Result<Option<JoinHandle<()>>, BoxError> {
    let Some(runtime) = config.runtime.take() else {
        return Ok(None);
    };
    let (worker_config, backend) = runtime_parts(runtime, state)?;
    let receiver = state.attach_engine(16);
    let (control_sender, control_receiver) = mpsc::channel(16);
    state.engine.control = Some(control_sender);
    state.engine.worker.write().await.known_max_context = Some(worker_config.max_context);
    Ok(Some(tokio::spawn(
        leleka_control_plane::backend_worker::run_backend_worker(
            Box::new(backend),
            worker_config,
            state.engine.worker.clone(),
            shutdown.clone(),
            leleka_control_plane::backend_worker::WorkerInbox {
                requests: receiver,
                control: control_receiver,
            },
        ),
    )))
}

/// The engine process(es): none, one supervised worker, or (experimental) a pool behind one channel.
pub(super) fn start_workers(
    state: &mut app::AppState,
    config: &mut Config,
    vision: Option<Arc<Vision>>,
    shutdown: &watch::Receiver<bool>,
    tasks: &mut Tasks,
) {
    let extra_workers = std::mem::take(&mut config.extra_workers);
    match config.worker.take() {
        None => {}
        Some(mut main) if extra_workers.is_empty() => {
            main.vision = vision;
            let receiver = state.attach_engine(16);
            let (control_sender, control_receiver) = mpsc::channel(16);
            state.engine.control = Some(control_sender);
            tasks.workers.push(tokio::spawn(worker::run_supervised(
                main,
                state.engine.worker.clone(),
                shutdown.clone(),
                receiver,
                control_receiver,
            )));
        }
        Some(main) => start_pool(state, main, extra_workers, shutdown, tasks),
    }
}

/// Several workers behind one channel (experimental): the first reports the service status and metrics.
/// The pool has no administrative channel (no load/unload/control vector) and no vision: config rejects
/// those combinations.
pub(super) fn start_pool(
    state: &mut app::AppState,
    main: worker::WorkerConfig,
    extra: Vec<worker::WorkerConfig>,
    shutdown: &watch::Receiver<bool>,
    tasks: &mut Tasks,
) {
    let receiver = state.attach_engine(16);
    let mut members = Vec::new();
    for (index, config) in std::iter::once(main).chain(extra).enumerate() {
        let status = if index == 0 {
            state.engine.worker.clone()
        } else {
            Arc::new(tokio::sync::RwLock::new(worker::WorkerStatus::default()))
        };
        state.engine.pool.push(status.clone());
        let (requests, received) = mpsc::channel(1);
        tasks.workers.push(tokio::spawn(worker::run_with_requests(
            config,
            status.clone(),
            shutdown.clone(),
            received,
        )));
        members.push(leleka_control_plane::pool::Member { requests, status });
    }
    leleka_control_plane::elog!("{} workers in a pool", members.len());
    tasks.dispatcher = Some(tokio::spawn(leleka_control_plane::pool::dispatch(
        receiver, members,
    )));
}

pub(super) fn start_idle_unload(state: &app::AppState, config: &Config) {
    let (Some(idle), true) = (config.idle_unload, state.engine.control.is_some()) else {
        return;
    };
    leleka_control_plane::elog!(
        "the model unloads after {} s without requests",
        idle.as_secs_f64()
    );
    let poll = Duration::from_secs_f64(leleka_serving_policy::idle::poll_interval_s(
        idle.as_secs_f64(),
    ));
    tokio::spawn(leleka_control_plane::server_api::idle_unload_loop(
        state.clone(),
        idle,
        poll,
    ));
}
