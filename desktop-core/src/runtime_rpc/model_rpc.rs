//! The model RPCs: load, unload and reconfigure.

use super::{
    Arc, FRAME_LIMIT, Inner, LifecycleGuard, Request, Response, RuntimeServer, State, Status, api, backend_status,
    config_from_proto, descriptor_from_proto, fence, loaded_to_proto, loaded_with_handle, lock, operation_digest,
    proto, proves_nonacceptance, publish, refusal,
};
use std::ops::ControlFlow;

type LoadResult = Result<(api::LoadedModel, api::BackendCapabilities), Status>;
/// The final phase, reason and loaded model of a lifecycle operation.
type Outcome = (
    proto::operation_result::State,
    &'static str,
    Option<proto::LoadedModel>,
);

/// The descriptor and the config a load request names; each must be present and valid.
fn load_arguments(
    command: &proto::LoadRequest,
) -> Result<(api::ModelDescriptor, api::RuntimeConfig), Status> {
    let model = descriptor_from_proto(
        command
            .model
            .as_ref()
            .ok_or_else(|| refusal(tonic::Code::InvalidArgument, "missing_model"))?,
    )?;
    let config = config_from_proto(
        command
            .config
            .as_ref()
            .ok_or_else(|| refusal(tonic::Code::InvalidArgument, "missing_config"))?,
    )?;
    Ok((model, config))
}

/// Loads the model in the backend and validates what it returned against the request.
fn backend_load(
    inner: &Inner,
    model: &api::ModelDescriptor,
    config: &api::RuntimeConfig,
) -> LoadResult {
    let mut backend = lock(&inner.backend)?;
    let loaded = backend
        .load(model.clone(), config.clone())
        .map_err(|e| backend_status(&e))?;
    loaded
        .validate_for_load(model, config)
        .map_err(|_| Status::internal("invalid_backend_load_result"))?;
    Ok((loaded, backend.capabilities()))
}

/// What a load result proves about the backend.
enum LoadVerdict {
    Accepted(Box<(api::LoadedModel, api::BackendCapabilities)>),
    /// A proven nonacceptance: the state stays as it was.
    Refused,
    /// The load may have taken effect: the state forgets the model.
    Uncertain,
}

fn judge_load(result: LoadResult) -> LoadVerdict {
    match result {
        Ok(loaded) => LoadVerdict::Accepted(Box::new(loaded)),
        Err(status) if proves_nonacceptance(&status) => LoadVerdict::Refused,
        Err(_) => LoadVerdict::Uncertain,
    }
}

/// The operation's final phase, reason and loaded model for a verdict.
fn describe_load_verdict(verdict: &LoadVerdict) -> Outcome {
    match verdict {
        LoadVerdict::Accepted(accepted) => (
            proto::operation_result::State::Completed,
            "completed",
            Some(loaded_to_proto(&accepted.0)),
        ),
        LoadVerdict::Refused => (proto::operation_result::State::Failed, "load_failed", None),
        LoadVerdict::Uncertain => (
            proto::operation_result::State::Indeterminate,
            "load_uncertain",
            None,
        ),
    }
}

fn apply_load_verdict(state: &mut State, verdict: LoadVerdict) {
    match verdict {
        LoadVerdict::Accepted(accepted) => {
            let (loaded, capabilities) = *accepted;
            state.loaded = Some(loaded);
            state.capabilities = capabilities;
        }
        LoadVerdict::Refused => {}
        LoadVerdict::Uncertain => {
            state.loaded = None;
            state.capabilities = api::BackendCapabilities::default();
        }
    }
}

/// Records the final result of the guarded operation, opens the lifecycle gate and publishes the change.
fn finish_operation(
    inner: &Inner,
    state: &mut State,
    guard: &mut LifecycleGuard,
    outcome: Outcome,
) {
    let (phase, reason, loaded) = outcome;
    if let Some(operation) = state.operations.get_mut(&guard.operation_id) {
        operation.result.state = phase as i32;
        operation.result.reason = reason.into();
        operation.result.loaded = loaded;
    }
    state.lifecycle_busy = false;
    guard.armed = false;
    publish(inner, state);
}

/// The blocking part of a load: the backend call, then the state update under the same guard.
fn run_load(
    inner: Arc<Inner>,
    operation_id: String,
    model: api::ModelDescriptor,
    config: api::RuntimeConfig,
) {
    let mut guard = LifecycleGuard {
        inner: inner.clone(),
        operation_id,
        armed: true,
    };
    let result = backend_load(&inner, &model, &config);
    if let Ok(mut state) = inner.state.lock() {
        let verdict = judge_load(result);
        let outcome = describe_load_verdict(&verdict);
        apply_load_verdict(&mut state, verdict);
        finish_operation(&inner, &mut state, &mut guard, outcome);
    }
}

/// The blocking part of an unload; a failed or uncertain unload also closes model admission.
fn run_unload(inner: Arc<Inner>, operation_id: String, loaded: api::LoadedModel) {
    let mut guard = LifecycleGuard {
        inner: inner.clone(),
        operation_id,
        armed: true,
    };
    let result =
        lock(&inner.backend).and_then(|mut b| b.unload(loaded).map_err(|e| backend_status(&e)));
    if let Ok(mut state) = inner.state.lock() {
        state.loaded = None;
        state.capabilities = api::BackendCapabilities::default();
        let outcome = if result.is_ok() {
            (proto::operation_result::State::Completed, "completed", None)
        } else {
            (
                proto::operation_result::State::Indeterminate,
                "unload_uncertain",
                None,
            )
        };
        finish_operation(&inner, &mut state, &mut guard, outcome);
    }
}

/// The wire name of a backend error code.
fn reconfigure_error_code(code: &api::ErrorCode) -> &'static str {
    match code {
        api::ErrorCode::InvalidRequest => "invalid",
        api::ErrorCode::UnsupportedModel => "unsupported",
        api::ErrorCode::ResourceExhausted => "exhausted",
        api::ErrorCode::BackendUnavailable => "unavailable",
        api::ErrorCode::Internal => "internal",
    }
}

/// The reply to a reconfigure request from the backend outcome.
fn reconfigure_reply(
    command: proto::ReconfigureRequest,
    outcome: Result<String, api::BackendError>,
) -> proto::ReconfigureReply {
    match outcome {
        Ok(effective) => proto::ReconfigureReply {
            operation_id: command.operation_id,
            epoch: command.expected_epoch,
            ok: true,
            effective_json: effective,
            ..Default::default()
        },
        Err(error) => proto::ReconfigureReply {
            operation_id: command.operation_id,
            epoch: command.expected_epoch,
            ok: false,
            error_code: reconfigure_error_code(&error.code).to_owned(),
            error: error.message,
            retryable: error.retryable,
            ..Default::default()
        },
    }
}

impl RuntimeServer {
    pub(super) async fn handle_load(
        &self,
        request: Request<proto::LoadRequest>,
    ) -> Result<Response<proto::OperationResult>, Status> {
        let _permit = self.authorize(&request, FRAME_LIMIT)?;
        let command = request.into_inner();
        let (model, config) = load_arguments(&command)?;
        let mut canonical = command.clone();
        canonical.operation_id.clear();
        let digest = operation_digest(b"load\0", &canonical);
        let (accepted, execute) =
            self.reserve(&command.operation_id, &command.expected_epoch, digest)?;
        if execute {
            let inner = self.inner.clone();
            let id = command.operation_id;
            tokio::task::spawn_blocking(move || run_load(inner, id, model, config));
        }
        Ok(Response::new(accepted))
    }
    pub(super) async fn handle_unload(
        &self,
        request: Request<proto::UnloadRequest>,
    ) -> Result<Response<proto::OperationResult>, Status> {
        let _permit = self.authorize(&request, FRAME_LIMIT)?;
        let command = request.into_inner();
        let mut canonical = command.clone();
        canonical.operation_id.clear();
        let digest = operation_digest(b"unload\0", &canonical);
        let loaded = match self.unload_target(&command, digest)? {
            ControlFlow::Break(result) => return Ok(Response::new(result)),
            ControlFlow::Continue(loaded) => loaded,
        };
        let (accepted, execute) =
            self.reserve(&command.operation_id, &command.expected_epoch, digest)?;
        if execute {
            let inner = self.inner.clone();
            let id = command.operation_id;
            tokio::task::spawn_blocking(move || run_unload(inner, id, loaded));
        }
        Ok(Response::new(accepted))
    }
    /// The model an unload names, or the recorded result of a duplicate of the same operation.
    fn unload_target(
        &self,
        command: &proto::UnloadRequest,
        digest: [u8; 32],
    ) -> Result<ControlFlow<proto::OperationResult, api::LoadedModel>, Status> {
        let state = lock(&self.inner.state)?;
        fence(&state, &command.expected_epoch)?;
        // Completed duplicates are resolved even when the model was unloaded.
        if let Some(old) = state.operations.get(&command.operation_id) {
            if old.digest != digest {
                return Err(refusal(tonic::Code::AlreadyExists, "operation_conflict"));
            }
            return Ok(ControlFlow::Break(old.result.clone()));
        }
        loaded_with_handle(&state, &command.handle).map(ControlFlow::Continue)
    }
    pub(super) async fn handle_reconfigure(
        &self,
        request: Request<proto::ReconfigureRequest>,
    ) -> Result<Response<proto::ReconfigureReply>, Status> {
        let _permit = self.authorize(&request, FRAME_LIMIT)?;
        let command = request.into_inner();
        if command.settings_json.is_empty() || command.settings_json.len() > 4096 {
            return Err(refusal(tonic::Code::InvalidArgument, "settings_size"));
        }
        self.reconfigurable(&command.expected_epoch)?;
        let inner = self.inner.clone();
        let settings = command.settings_json.clone();
        let outcome = tokio::task::spawn_blocking(move || {
            let mut backend = lock(&inner.backend)?;
            Ok::<_, Status>(backend.reconfigure(&settings))
        })
        .await
        .map_err(|_| Status::internal("reconfigure_uncertain"))??;
        Ok(Response::new(reconfigure_reply(command, outcome)))
    }
    /// A model is loaded and nothing is in flight under the current epoch.
    fn reconfigurable(&self, epoch: &str) -> Result<(), Status> {
        let state = lock(&self.inner.state)?;
        fence(&state, epoch)?;
        if state.loaded.is_none() {
            return Err(refusal(tonic::Code::FailedPrecondition, "no_model_loaded"));
        }
        if state.active.is_some() || state.lifecycle_busy {
            return Err(refusal(tonic::Code::FailedPrecondition, "runtime_busy"));
        }
        Ok(())
    }
}
