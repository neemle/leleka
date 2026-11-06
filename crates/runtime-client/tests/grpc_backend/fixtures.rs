//! Descriptor, configuration and loaded-model fixtures of the scripted server tests.

#[allow(unused_imports)]
use super::*;

pub(super) fn descriptor() -> ModelDescriptor {
    ModelDescriptor {
        family: "fixture_family".into(),
        architecture: "fixture_arch".into(),
        artifact_digest: format!("sha256:{}", "e".repeat(64)),
        weight_format: "fixture:format".into(),
    }
}

pub(super) fn config() -> RuntimeConfig {
    RuntimeConfig {
        load_config_version: leleka_backend_api::LOAD_CONFIG_VERSION,
        inference_mode: InferenceMode::Native,
        gpu_memory_limit_bytes: None,
        allow_experimental: false,
    }
}

pub(super) fn loaded(handle: &str) -> LoadedModel {
    LoadedModel {
        handle: handle.into(),
        descriptor: descriptor(),
        load_config_version: leleka_backend_api::LOAD_CONFIG_VERSION,
        effective_mode: InferenceMode::Native,
        mode_identity_digest: format!("sha256:{}", "f".repeat(64)),
    }
}

impl Fake {
    pub(super) fn new(loaded: Option<LoadedModel>) -> Self {
        Self {
            state: Arc::new(Mutex::new(FakeState {
                epoch: uuid::Uuid::new_v4().to_string(),
                sequence: 1,
                loaded,
                scripts: Vec::new(),
                requests: Vec::new(),
                cancel_requests: Vec::new(),
            })),
            cancels: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub(super) fn snapshot(&self) -> proto::Snapshot {
        let mut state = self.state.lock().unwrap();
        state.sequence += 1;
        proto::Snapshot {
            protocol_version: 1,
            backend_api_version: 2,
            epoch: state.epoch.clone(),
            sequence: state.sequence,
            full_snapshot: true,
            transport_ready: true,
            model_ready: state.loaded.is_some(),
            loaded: state.loaded.as_ref().map(convert::loaded_to_proto),
            capabilities: Some(capabilities_of(state.loaded.is_some())),
            active_request_id: String::new(),
            prefix_cache_json: String::new(),
            memory_json: String::new(),
            telemetry_json: String::new(),
        }
    }

    /// A new process: new epoch, model gone until `set_loaded`.
    pub(super) fn restart(&self) {
        let mut state = self.state.lock().unwrap();
        state.epoch = uuid::Uuid::new_v4().to_string();
        state.loaded = None;
    }

    pub(super) fn set_loaded(&self, loaded: Option<LoadedModel>) {
        self.state.lock().unwrap().loaded = loaded;
    }

    pub(super) fn push(&self, frames: Frames) {
        self.state.lock().unwrap().scripts.push(frames);
    }
}

/// What the fake advertises: the fixture model when one is loaded.
fn capabilities_of(loaded: bool) -> proto::Capabilities {
    let models = if loaded {
        let model = descriptor();
        vec![proto::SupportedModelTuple {
            family: model.family,
            architecture: model.architecture,
            weight_format: model.weight_format,
        }]
    } else {
        Vec::new()
    };
    proto::Capabilities {
        models,
        max_concurrent_generations: 1,
        cancellation: true,
        tool_call_streaming: false,
    }
}
