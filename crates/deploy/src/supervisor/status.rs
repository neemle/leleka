//! The status document, its phases and the health notes of the running supervisor.

use super::{Phase, ServiceSupervisor, StatusDoc, logs, unix_now, write_private};

impl ServiceSupervisor {
    pub(super) fn set_phase(&mut self, phase: Phase, message: &str) {
        self.phase = phase;
        self.message = message.to_owned();
        self.write_status();
    }

    /// Rewrite the status file as it is, so that its `updated_unix` shows that the supervisor is alive (`leleka status`
    /// calls a status that is minutes old stale).
    pub(super) fn heartbeat(&mut self) {
        self.write_status();
    }

    pub(super) fn write_status(&self) {
        let endpoint = format!("http://{}", self.api_addr);
        let doc = StatusDoc {
            schema_version: 1,
            phase: self.phase,
            ready: self.phase == Phase::Ready,
            message: &self.message,
            updated_unix: unix_now(),
            supervisor_pid: std::process::id(),
            engine_pid: self.pids[0],
            gateway_pid: self.pids[1],
            api_pid: self.pids[2],
            engine_restarts: self.engine_restarts,
            endpoint: &endpoint,
            model: &self.config.model_id,
            model_digest: &self.config.model_digest,
            profile: &self.config.profile.name,
            kar_source: self.config.profile.kar_source.as_str(),
            memfd_extents: self.config.profile.memfd_extents.as_str(),
            started_unix: self.started_unix,
            restarts_total: self.restarts_total,
            last_restart_unix: self.last_restart.as_ref().map(|(at, _)| *at),
            last_restart_reason: self.last_restart.as_ref().map(|(_, why)| why.as_str()),
            health: &self.health_note,
            log_bytes: logs::total_bytes(&self.paths.logs()),
        };
        if let Ok(text) = serde_json::to_string_pretty(&doc) {
            let _ = write_private(&self.status_path, &(text + "\n"));
        }
    }

    /// What the host offers now, for the resource planner.
    pub(super) fn host_facts(&self) -> crate::facts::Facts {
        crate::facts::probe(&crate::facts::ProbeRequest {
            dirs: Vec::new(),
            ports: Vec::new(),
            binary_dir: None,
            binaries: Vec::new(),
            extra_library_dirs: Vec::new(),
        })
    }

    pub(super) fn note_health(&mut self, note: &str) {
        if self.health_note != note {
            self.health_note = note.to_owned();
            self.write_status();
        }
    }
}
