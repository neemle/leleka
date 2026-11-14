//! The worker process of the managed profile: the restricted command and environment it is launched with, start (wait
//! until its health endpoint answers) and stop, and the owner task that runs queued start and stop commands, watches
//! for a child that exited, and writes each command's outcome to the operation history.

use crate::clock::{Clock, RuntimeClock};
use super::{
    Child, Command, Duration, Gateway, History, Profile, Records, Stdio, WorkerCommand, WorkerOperation, WorkerState,
    healthy, mpsc, state, terminate, watch,
};

/// Environment variables a managed worker inherits; nothing else is passed on.
const INHERITED_ENVIRONMENT: [&str; 11] = [
    "PATH",
    "HOME",
    "USER",
    "TMPDIR",
    "TEMP",
    "TMP",
    "SystemRoot",
    "WINDIR",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "CUDA_VISIBLE_DEVICES",
];

/// Whether the owned child has already exited (`try_wait` failing is `wait_failed`).
fn exited(child: &mut Child) -> Result<bool, &'static str> {
    Ok(child.try_wait().map_err(|_| "wait_failed")?.is_some())
}

fn worker_command(profile: &Profile, gateway: &Gateway) -> Command {
    let mut command = Command::new(&profile.executable);
    command.args(&profile.args).env_clear();
    for key in INHERITED_ENVIRONMENT {
        if let Some(value) = crate::env_settings::inherited_variable(key) {
            // Even a nonstandard token variable must not leak through the allowlist.
            if !gateway.matches_credential(&value.to_string_lossy()) {
                command.env(key, value);
            }
        }
    }
    command
        .env("STRATA_WORKER_ENDPOINT", profile.endpoint.to_string())
        .env("STRATA_WORKER_MODEL", &profile.model);
    command
}

/// The owned child process (cleared when it exits) and its pid.
struct OwnedChild<'a> {
    child: &'a mut Option<Child>,
    pid: u32,
}

/// Polls until the worker is healthy and still alive, it exits, or the startup deadline passes.
async fn await_ready(
    profile: &Profile,
    gateway: &Gateway,
    tx: &watch::Sender<WorkerState>,
    owned: OwnedChild<'_>,
    client: &reqwest::Client,
) -> Result<(), &'static str> {
    let OwnedChild { child, pid } = owned;
    let deadline = RuntimeClock.now() + Duration::from_millis(profile.startup_timeout_ms);
    while RuntimeClock.now() < deadline {
        if exited(child.as_mut().unwrap())? {
            *child = None;
            return Err("worker_exited");
        }
        if healthy(client, profile).await && !exited(child.as_mut().unwrap())? {
            gateway.set_managed_ready(true);
            state(tx, "ready", pid, "");
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    terminate(child).await?;
    Err("startup_timeout")
}

pub(super) async fn start(
    profile: &Profile,
    gateway: &Gateway,
    tx: &watch::Sender<WorkerState>,
    child: &mut Option<Child>,
    client: &reqwest::Client,
) -> Result<(), &'static str> {
    if let Some(c) = child.as_mut()
        && exited(c)?
    {
        *child = None;
    }
    if child.is_some() {
        return if tx.borrow().phase == "ready" {
            Ok(())
        } else {
            Err("stop_existing_owned_worker_first")
        };
    }
    gateway.set_managed_ready(false);
    require_free_endpoint(profile).await?;
    gateway.clear_response_owners();
    state(tx, "starting", 0, "");
    let process = spawn_worker_process(profile, gateway)?;
    let pid = process.id().unwrap_or(0);
    *child = Some(process);
    state(tx, "starting", pid, "");
    let owned = OwnedChild { child, pid };
    await_ready(profile, gateway, tx, owned, client).await
}

/// Binding a temporary listener proves the endpoint was free before spawn.
async fn require_free_endpoint(profile: &Profile) -> Result<(), &'static str> {
    let listener = tokio::net::TcpListener::bind(profile.endpoint)
        .await
        .map_err(|_| "endpoint_occupied")?;
    drop(listener);
    Ok(())
}

fn spawn_worker_process(profile: &Profile, gateway: &Gateway) -> Result<Child, &'static str> {
    worker_command(profile, gateway)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| "spawn_failed")
}
pub(super) async fn stop(
    gateway: &Gateway,
    tx: &watch::Sender<WorkerState>,
    child: &mut Option<Child>,
    grace: u32,
) -> Result<(), &'static str> {
    gateway.set_managed_ready(false);
    state(
        tx,
        "draining",
        child.as_ref().and_then(Child::id).unwrap_or(0),
        "",
    );
    let deadline = RuntimeClock.now() + Duration::from_millis(grace as u64);
    while !gateway.idle() {
        if RuntimeClock.now() >= deadline {
            return Err("drain_timeout");
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    terminate(child).await?;
    state(tx, "stopped", 0, "");
    Ok(())
}
impl History {
    pub(super) fn persist(&mut self, c: &WorkerCommand, r: &WorkerOperation) -> Result<(), ()> {
        if self.blocked {
            return Err(());
        }
        if let Some(j) = self.journal.as_mut()
            && j.append(c, r).is_err()
        {
            self.blocked = true;
            return Err(());
        }
        Ok(())
    }
    pub(super) fn update(
        &mut self,
        c: &WorkerCommand,
        status: &str,
        reason: &str,
    ) -> Result<(), ()> {
        let r = WorkerOperation {
            operation_id: c.operation_id.clone(),
            status: status.into(),
            reason: reason.into(),
        };
        if self.persist(c, &r).is_err() {
            if let Some((_, old)) = self.entries.get_mut(&c.operation_id) {
                old.status = "indeterminate".into();
                old.reason = "journal_unavailable".into();
            }
            return Err(());
        }
        self.entries.insert(c.operation_id.clone(), (c.clone(), r));
        Ok(())
    }
}
/// The owner task's state: the profile it launches, the child it owns and the records it keeps.
struct Owner {
    profile: Profile,
    gateway: Gateway,
    tx: watch::Sender<WorkerState>,
    records: Records,
    client: reqwest::Client,
    child: Option<Child>,
}

impl Owner {
    /// Runs one start or stop command, recording it before and after.
    async fn command(&mut self, command: WorkerCommand) {
        if self.write_command_status(&command, "running", "").is_err() {
            return;
        }
        let result = self.run_worker_command(&command).await;
        if let Err(reason) = result {
            self.gateway.set_managed_ready(false);
            let pid = self.child.as_ref().and_then(Child::id).unwrap_or(0);
            state(&self.tx, "failed", pid, reason);
        }
        let status = if result.is_ok() {
            "succeeded"
        } else {
            "failed"
        };
        let _ = self.write_command_status(&command, status, result.err().unwrap_or(""));
    }

    /// Writes the command's status to the records; a journal failure closes admission.
    fn write_command_status(
        &self,
        command: &WorkerCommand,
        status: &str,
        reason: &str,
    ) -> Result<(), ()> {
        let updated = self.records.lock().unwrap().update(command, status, reason);
        if updated.is_err() {
            self.gateway.set_managed_ready(false);
        }
        updated
    }

    async fn run_worker_command(&mut self, command: &WorkerCommand) -> Result<(), &'static str> {
        if command.action == 1 {
            let (profile, gateway) = (&self.profile, &self.gateway);
            start(profile, gateway, &self.tx, &mut self.child, &self.client).await
        } else {
            let grace = command.drain_timeout_ms;
            stop(&self.gateway, &self.tx, &mut self.child, grace).await
        }
    }

    /// Notices a child that exited, or could not be polled, between commands.
    fn tick(&mut self) {
        let Some(c) = self.child.as_mut() else { return };
        match c.try_wait() {
            Ok(Some(_)) => {
                self.child = None;
                self.gateway.set_managed_ready(false);
                state(&self.tx, "failed", 0, "worker_exited");
            }
            Err(_) => {
                self.gateway.set_managed_ready(false);
                state(&self.tx, "failed", c.id().unwrap_or(0), "wait_failed");
            }
            Ok(None) => {}
        }
    }
}

fn health_client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_millis(500))
        .build()
        .expect("HTTP client")
}

pub(super) async fn run(
    profile: Profile,
    gateway: Gateway,
    tx: watch::Sender<WorkerState>,
    records: Records,
    mut rx: mpsc::Receiver<WorkerCommand>,
) {
    let client = health_client();
    let mut owner = Owner {
        profile,
        gateway,
        tx,
        records,
        client,
        child: None,
    };
    let mut tick = tokio::time::interval(Duration::from_millis(200));
    loop {
        tokio::select! {
            command = rx.recv() => {
                let Some(command) = command else { break };
                owner.command(command).await;
            },
            _ = tick.tick() => owner.tick(),
        }
    }
    owner.gateway.set_managed_ready(false);
    let _ = terminate(&mut owner.child).await;
}
