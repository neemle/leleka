//! The trusted worker `Profile` (validation of its identity, capabilities, model, process and endpoint, and the
//! gateway configuration derived from it) and the `Manager` that accepts worker commands: it replays them against the
//! journal, enforces the history capacity, reports the worker state, and aborts the owner task on drop.

use super::{
    Arc, BTreeMap, Child, Duration, Entries, Gateway, History, IpAddr, Journal, Manager, Mutex, Owner, Profile,
    SocketAddr, Status, WorkerCommand, WorkerOperation, WorkerState, gateway, mpsc, run, watch,
};

pub(super) fn default_capabilities() -> Vec<String> {
    vec!["responses".into()]
}
impl Profile {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1
            || !self.identity_ok()
            || !self.capabilities_ok()
            || !self.model_ok()
            || !self.process_ok()
            || !self.endpoint_ok()
        {
            return Err("invalid managed worker profile".into());
        }
        Ok(())
    }

    fn identity_ok(&self) -> bool {
        !self.id.is_empty()
            && self.id.len() <= 128
            && self
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    }

    fn capabilities_ok(&self) -> bool {
        const KNOWN: [&str; 7] = [
            "responses",
            "tools",
            "reasoning",
            "structured_output",
            "image",
            "audio",
            "file",
        ];
        !self.capabilities.is_empty()
            && self.capabilities.len() <= 16
            && self.capabilities.iter().any(|c| c == "responses")
            && self
                .capabilities
                .iter()
                .all(|c| KNOWN.contains(&c.as_str()))
    }

    fn model_ok(&self) -> bool {
        !self.model.is_empty()
            && self.model.len() <= 256
            && !self.model.chars().any(char::is_control)
    }

    fn process_ok(&self) -> bool {
        self.executable.is_absolute()
            && self.executable.is_file()
            && self.args.len() <= 256
            && self
                .args
                .iter()
                .all(|a| a.len() <= 4096 && !a.contains('\0'))
            && self.args.iter().map(String::len).sum::<usize>() <= 32768
    }

    fn endpoint_ok(&self) -> bool {
        self.endpoint.ip().is_loopback()
            && self.endpoint.port() >= 1024
            && (100..=3600000).contains(&self.startup_timeout_ms)
    }
    pub fn gateway(&self, token: String) -> Result<Gateway, String> {
        self.validate()?;
        let gateway = Gateway::with_token(self.gateway_config(), token)?;
        gateway.set_managed_ready(false);
        Ok(gateway)
    }

    /// The one-group, one-deployment gateway configuration of this worker profile.
    fn gateway_config(&self) -> gateway::Config {
        gateway::Config {
            schema_version: 1,
            listen: SocketAddr::new(IpAddr::from([127, 0, 0, 1]), 0),
            token_env: "UNUSED".into(),
            queue_limit: 16,
            queue_timeout_ms: 1000,
            request_timeout_ms: 3600000,
            groups: vec![gateway::Group {
                id: self.id.clone(),
                slots: 1,
                available_bytes: 1,
            }],
            deployments: vec![gateway::Deployment {
                id: self.id.clone(),
                model: self.model.clone(),
                endpoint: format!("http://{}", self.endpoint),
                token_env: None,
                group: self.id.clone(),
                slots: 1,
                request_bytes: 1,
                capabilities: self.capabilities.clone(),
            }],
            aliases: BTreeMap::new(),
        }
    }
}
impl Drop for Owner {
    fn drop(&mut self) {
        self.task.abort();
    }
}
/// The journal at `path` and the entries it holds; without a path there is no journal and no entry.
fn open_journal(
    path: Option<&std::path::Path>,
    profile: &Profile,
) -> Result<(Option<Journal>, Entries), String> {
    match path {
        Some(path) => {
            let (journal, entries) = Journal::open(path, profile)?;
            Ok((Some(journal), entries))
        }
        None => Ok((None, Entries::new())),
    }
}

/// The state of a worker that has not been started.
fn stopped_state(profile: &Profile) -> WorkerState {
    WorkerState {
        profile_id: profile.id.clone(),
        model: profile.model.clone(),
        phase: "stopped".into(),
        pid: 0,
        reason: String::new(),
    }
}

impl Manager {
    pub fn new(profile: Profile, gateway: Gateway) -> Result<Self, String> {
        Self::with_journal(profile, gateway, None)
    }
    pub fn with_journal(
        profile: Profile,
        gateway: Gateway,
        path: Option<&std::path::Path>,
    ) -> Result<Self, String> {
        profile.validate()?;
        gateway.set_managed_ready(false);
        let (journal, entries) = open_journal(path, &profile)?;
        let blocked = entries.values().any(|(_, r)| r.status == "indeterminate");
        let (state_tx, state) = watch::channel(stopped_state(&profile));
        let records = Arc::new(Mutex::new(History {
            entries,
            journal,
            blocked,
        }));
        let (tx, rx) = mpsc::channel(8);
        let task = tokio::spawn(run(profile, gateway.clone(), state_tx, records.clone(), rx));
        Ok(Self(Arc::new(Owner {
            tx,
            records,
            state,
            task,
            gateway,
        })))
    }
    pub fn durable(&self) -> bool {
        self.0.records.lock().unwrap().journal.is_some()
    }
    pub fn state(&self) -> WorkerState {
        let mut state = self.0.state.borrow().clone();
        if self.0.records.lock().unwrap().blocked {
            state.phase = "failed".into();
            state.reason = "reconciliation_required".into();
        }
        state
    }
    pub fn operation(&self, id: &str) -> Result<WorkerOperation, Status> {
        self.0
            .records
            .lock()
            .unwrap()
            .entries
            .get(
                &uuid::Uuid::parse_str(id)
                    .map_err(|_| Status::invalid_argument("operation UUID required"))?
                    .to_string(),
            )
            .map(|(_, r)| r.clone())
            .ok_or_else(|| Status::not_found("unknown operation for this epoch"))
    }
    pub fn submit(&self, mut c: WorkerCommand) -> Result<WorkerOperation, Status> {
        check_command(&mut c)?;
        let mut records = self.0.records.lock().unwrap();
        if let Some(done) = replay(&records, &c)? {
            return Ok(done);
        }
        check_capacity(&records)?;
        let permit = self
            .0
            .tx
            .try_reserve()
            .map_err(|_| Status::resource_exhausted("worker command queue full"))?;
        let result = WorkerOperation {
            operation_id: c.operation_id.clone(),
            status: "accepted".into(),
            reason: String::new(),
        };
        if records.persist(&c, &result).is_err() {
            self.0.gateway.set_managed_ready(false);
            return Err(Status::internal("journal unavailable; reconcile operation"));
        }
        records
            .entries
            .insert(c.operation_id.clone(), (c.clone(), result.clone()));
        permit.send(c);
        Ok(result)
    }
}
/// Normalizes the operation ID and refuses an unknown action or an out-of-range drain timeout.
fn check_command(c: &mut WorkerCommand) -> Result<(), Status> {
    c.operation_id = uuid::Uuid::parse_str(&c.operation_id)
        .map_err(|_| Status::invalid_argument("operation UUID required"))?
        .to_string();
    if !(1..=2).contains(&c.action)
        || c.drain_timeout_ms > 30000
        || (c.action == 1 && c.drain_timeout_ms != 0)
        || c.expected_epoch.len() > 128
    {
        return Err(Status::invalid_argument(
            "invalid worker action or drain timeout",
        ));
    }
    Ok(())
}
/// The recorded outcome of a repeated operation ID; the same ID with other parameters is refused.
fn replay(records: &History, c: &WorkerCommand) -> Result<Option<WorkerOperation>, Status> {
    let Some((old, result)) = records.entries.get(&c.operation_id) else {
        return Ok(None);
    };
    if old.action == c.action && old.drain_timeout_ms == c.drain_timeout_ms {
        Ok(Some(result.clone()))
    } else {
        Err(Status::already_exists(
            "operation ID has different parameters",
        ))
    }
}
/// A blocked journal or a full history takes no new operation.
fn check_capacity(records: &History) -> Result<(), Status> {
    if records.blocked {
        return Err(Status::failed_precondition(
            "journal reconciliation required",
        ));
    }
    if records.entries.len() >= 256 {
        return Err(Status::resource_exhausted(
            "operation history full; reconcile before new epoch",
        ));
    }
    Ok(())
}
pub(super) fn state(tx: &watch::Sender<WorkerState>, phase: &str, pid: u32, reason: &str) {
    tx.send_modify(|s| {
        s.phase = phase.into();
        s.pid = pid;
        s.reason = reason.into();
    });
}
pub(super) async fn healthy(client: &reqwest::Client, profile: &Profile) -> bool {
    let Ok(response) = client
        .get(format!("http://{}/health", profile.endpoint))
        .send()
        .await
    else {
        return false;
    };
    if !response.status().is_success() {
        return false;
    }
    let mut response = response;
    let mut data = vec![];
    loop {
        match response.chunk().await {
            Ok(Some(b)) if data.len() + b.len() <= 65536 => data.extend(b),
            Ok(None) => break,
            _ => return false,
        }
    }
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&data) else {
        return false;
    };
    value["status"] == "ok" && value["loaded"] == true && value["model"] == profile.model
}
pub(super) async fn terminate(child: &mut Option<Child>) -> Result<(), &'static str> {
    if let Some(c) = child {
        c.start_kill().map_err(|_| "stop_failed")?;
        tokio::time::timeout(Duration::from_secs(5), c.wait())
            .await
            .map_err(|_| "stop_timeout")?
            .map_err(|_| "wait_failed")?;
    }
    *child = None;
    Ok(())
}
