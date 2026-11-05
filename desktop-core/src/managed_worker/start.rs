//! Moved out of the parent module by STRA-338: fn start, fn stop, impl History, fn run.

#[allow(unused_imports)]
use super::*;

pub(super) async fn start(
    profile: &Profile,
    gateway: &Gateway,
    tx: &watch::Sender<WorkerState>,
    child: &mut Option<Child>,
    client: &reqwest::Client,
) -> Result<(), &'static str> {
    if let Some(c) = child.as_mut()
        && c.try_wait().map_err(|_| "wait_failed")?.is_some()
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
    // Binding a temporary listener proves the endpoint was free before spawn.
    let listener = tokio::net::TcpListener::bind(profile.endpoint)
        .await
        .map_err(|_| "endpoint_occupied")?;
    drop(listener);
    gateway.clear_response_owners();
    state(tx, "starting", 0, "");
    let mut command = Command::new(&profile.executable);
    command.args(&profile.args).env_clear();
    for key in [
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
    ] {
        if let Some(value) = std::env::var_os(key) {
            // Even a nonstandard token variable must not leak through the allowlist.
            if !gateway.matches_credential(&value.to_string_lossy()) {
                command.env(key, value);
            }
        }
    }
    command
        .env("STRATA_WORKER_ENDPOINT", profile.endpoint.to_string())
        .env("STRATA_WORKER_MODEL", &profile.model);
    let process = command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| "spawn_failed")?;
    let pid = process.id().unwrap_or(0);
    *child = Some(process);
    state(tx, "starting", pid, "");
    let deadline = tokio::time::Instant::now() + Duration::from_millis(profile.startup_timeout_ms);
    while tokio::time::Instant::now() < deadline {
        if child
            .as_mut()
            .unwrap()
            .try_wait()
            .map_err(|_| "wait_failed")?
            .is_some()
        {
            *child = None;
            return Err("worker_exited");
        }
        if healthy(client, profile).await
            && child
                .as_mut()
                .unwrap()
                .try_wait()
                .map_err(|_| "wait_failed")?
                .is_none()
        {
            gateway.set_managed_ready(true);
            state(tx, "ready", pid, "");
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    terminate(child).await?;
    Err("startup_timeout")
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
    let deadline = tokio::time::Instant::now() + Duration::from_millis(grace as u64);
    while !gateway.idle() {
        if tokio::time::Instant::now() >= deadline {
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
pub(super) async fn run(
    profile: Profile,
    gateway: Gateway,
    tx: watch::Sender<WorkerState>,
    records: Records,
    mut rx: mpsc::Receiver<WorkerCommand>,
) {
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_millis(500))
        .build()
        .expect("HTTP client");
    let mut child: Option<Child> = None;
    let mut tick = tokio::time::interval(Duration::from_millis(200));
    loop {
        tokio::select! {
            command=rx.recv()=>{
                let Some(command)=command else{break};
                if records.lock().unwrap().update(&command,"running","").is_err(){gateway.set_managed_ready(false);continue}
                let result=if command.action==1 {start(&profile,&gateway,&tx,&mut child,&client).await}else{stop(&gateway,&tx,&mut child,command.drain_timeout_ms).await};
                if let Err(reason)=result {gateway.set_managed_ready(false);state(&tx,"failed",child.as_ref().and_then(Child::id).unwrap_or(0),reason);}
                if records.lock().unwrap().update(&command,if result.is_ok(){"succeeded"}else{"failed"},result.err().unwrap_or("")).is_err(){gateway.set_managed_ready(false);}
            },
            _=tick.tick()=>{
                if let Some(c)=child.as_mut() {
                    match c.try_wait() {
                        Ok(Some(_))=>{child=None;gateway.set_managed_ready(false);state(&tx,"failed",0,"worker_exited");},
                        Err(_)=>{gateway.set_managed_ready(false);state(&tx,"failed",c.id().unwrap_or(0),"wait_failed");},
                        Ok(None)=>{}
                    }
                }
            }
        }
    }
    gateway.set_managed_ready(false);
    let _ = terminate(&mut child).await;
}
