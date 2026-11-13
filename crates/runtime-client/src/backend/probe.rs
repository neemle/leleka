//! The stages of `Backend::capabilities`, `start_generation` and `reconfigure` that need the connection or the
//! attached identity.

use super::{
    Attached, GrpcBackend, Mutex, RuntimeClient, RuntimeGeneration, SocketAddr, api, convert, error, from_status,
    log_status, proto,
};

impl GrpcBackend {
    /// One snapshot read over the connection we have, or one of its own: `None` when the runtime is unreachable.
    pub(super) fn probe_snapshot(&self) -> Option<proto::Snapshot> {
        // `capabilities` takes `&self` by contract; the probe needs a connection of its own.
        let (address, token) = (self.address, self.token.clone());
        let existing = self.client.clone();
        self.runtime
            .block_on(probe_runtime(existing, address, token))
    }

    /// The probe is one snapshot read per health tick: keep the reports it carries for `memory_report`,
    /// `telemetry_report` and `prefix_cache_summary`.
    pub(super) fn keep_reports(&self, probe: Option<&proto::Snapshot>) {
        let report = |read: fn(&proto::Snapshot) -> &String| {
            probe.map(read).filter(|text| !text.is_empty()).cloned()
        };
        // memory pressure matters before and without a loaded model: no epoch/ready condition, only a non-empty report
        keep(&self.memory_report, report(|s| &s.memory_json));
        keep(&self.telemetry_report, report(|s| &s.telemetry_json));
        let attached = self.attached.as_ref();
        let current =
            probe.filter(|s| s.model_ready && attached.is_some_and(|a| a.epoch == s.epoch));
        let prefix = current
            .map(|s| &s.prefix_cache_json)
            .filter(|text| !text.is_empty())
            .cloned();
        keep(&self.prefix_summary, prefix);
    }

    /// The attached identity for a generation on `model`: attached, and to this handle.
    pub(super) fn attached_to(
        &self,
        model: &api::LoadedModel,
    ) -> Result<Attached, api::BackendError> {
        let attached = self.attached.clone().ok_or_else(|| {
            error(
                api::ErrorCode::BackendUnavailable,
                "not attached to a loaded model",
                true,
            )
        })?;
        if attached.handle != model.handle {
            return Err(error(
                api::ErrorCode::BackendUnavailable,
                "stale model handle",
                true,
            ));
        }
        Ok(attached)
    }

    /// Fresh identity check: the runtime may have restarted since the last call.
    /// A failed check detaches this backend.
    pub(super) fn detach_if_unattached(
        &mut self,
        attached: &Attached,
    ) -> Result<(), api::BackendError> {
        let verdict = self
            .snapshot()
            .and_then(|snapshot| check_snapshot_is_attached(&snapshot, attached));
        if verdict.is_err() {
            self.attached = None;
        }
        verdict
    }

    /// Sends the generation to the runtime; nothing is retried.
    pub(super) fn dispatch(
        &mut self,
        wire: proto::GenerateRequest,
    ) -> Result<RuntimeGeneration, api::BackendError> {
        let client = self.client.as_mut().expect("snapshot connected the client");
        self.runtime
            .block_on(client.generate(wire))
            .map_err(|status| {
                log_status("generate_failed", &status);
                from_status(&status)
            })
    }

    /// Sends the reconfiguration for the attached epoch.
    pub(super) fn send_reconfigure(
        &mut self,
        epoch: String,
        settings_json: &str,
    ) -> Result<proto::ReconfigureReply, api::BackendError> {
        let Some(client) = self.client.as_mut() else {
            return Err(error(
                api::ErrorCode::BackendUnavailable,
                "not connected",
                true,
            ));
        };
        self.runtime
            .block_on(client.reconfigure(proto::ReconfigureRequest {
                operation_id: String::new(),
                expected_epoch: epoch,
                settings_json: settings_json.to_owned(),
            }))
            .map_err(|status| from_status(&status))
    }
}

fn keep(cell: &Mutex<Option<String>>, value: Option<String>) {
    if let Ok(mut cell) = cell.lock() {
        *cell = value;
    }
}

/// A snapshot read over `existing`, or over a connection made for it.
async fn probe_runtime(
    existing: Option<RuntimeClient>,
    address: SocketAddr,
    token: String,
) -> Option<proto::Snapshot> {
    let mut client = match existing {
        Some(client) => client,
        None => connect_for_probe(address, token).await?,
    };
    match client.snapshot().await {
        Ok(snapshot) => Some(snapshot),
        Err(status) => {
            log_status("probe_failed", &status);
            None
        }
    }
}

async fn connect_for_probe(address: SocketAddr, token: String) -> Option<RuntimeClient> {
    match RuntimeClient::connect(address, token).await {
        Ok(client) => Some(client),
        Err(status) => {
            log_status("probe_failed", &status);
            None
        }
    }
}

/// What the runtime advertises when it is ready, at the epoch and with the model this backend is attached to.
pub(super) fn advertised(
    probe: Option<proto::Snapshot>,
    attached: Option<Attached>,
) -> api::BackendCapabilities {
    match (probe, attached) {
        (Some(snapshot), Some(attached))
            if snapshot.model_ready
                && snapshot.epoch == attached.epoch
                && snapshot
                    .loaded
                    .as_ref()
                    .is_some_and(|l| l.handle == attached.handle) =>
        {
            snapshot
                .capabilities
                .as_ref()
                .map(convert::capabilities_from_proto)
                .unwrap_or_default()
        }
        _ => api::BackendCapabilities::default(),
    }
}

/// The error code a refused reconfiguration carries on the wire.
pub(super) fn reconfigure_error_code(code: &str) -> api::ErrorCode {
    match code {
        "invalid" => api::ErrorCode::InvalidRequest,
        "unsupported" => api::ErrorCode::UnsupportedModel,
        "exhausted" => api::ErrorCode::ResourceExhausted,
        "unavailable" => api::ErrorCode::BackendUnavailable,
        _ => api::ErrorCode::Internal,
    }
}

/// The runtime still holds the model this backend attached to, in the same epoch.
fn check_snapshot_is_attached(
    snapshot: &proto::Snapshot,
    attached: &Attached,
) -> Result<(), api::BackendError> {
    let still = snapshot
        .loaded
        .as_ref()
        .is_some_and(|l| l.handle == attached.handle);
    if snapshot.epoch != attached.epoch || !snapshot.model_ready || !still {
        return Err(error(
            api::ErrorCode::BackendUnavailable,
            "the runtime restarted or unloaded the model",
            true,
        ));
    }
    Ok(())
}
