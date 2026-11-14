//! The stdio transport to an MCP server Leleka starts itself: spawns the program with its arguments, environment and
//! working directory, writes newline-delimited JSON-RPC requests to its stdin, and reads the answers from its stdout
//! on a reader task. The last lines of its stderr are kept to explain a failure.

use super::{
    Arc, AsyncBufReadExt, AsyncMutex, AsyncWriteExt, AtomicU64, BufReader, Cancel, Child, ChildStdin, Command,
    Duration, HashMap, Map, McpError, Mutex, Ordering, Slot, Stdio, StdioTransport, Value, VecDeque, cancelled,
    dispatch, failed, json, oneshot, response_result, timeout_error,
};

impl StdioTransport {
    pub(super) async fn spawn(name: &str, config: &Map<String, Value>) -> Result<Self, McpError> {
        let command = config
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let mut child = server_command(&command, config)
            .spawn()
            .map_err(|error| failed(format!("could not start {command:?}: {error}")))?;
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");
        let pid = child.id();
        // The server's stderr is its log; the last lines explain a failure.
        let (done_tx, done_rx) = oneshot::channel::<()>();
        // Reader: one JSON-RPC message per line; requests from the server get "not supported".
        let reader = StdoutReader {
            pending: Arc::default(),
            writer: Arc::new(AsyncMutex::new(stdin)),
            log: Arc::default(),
            ended: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            done_rx,
        };
        spawn_stderr_log(name.to_owned(), stderr, reader.log.clone(), done_tx);
        let transport = reader.transport(name, child, pid);
        tokio::spawn(reader.run(stdout));
        Ok(transport)
    }

    pub(super) fn tail(&self) -> String {
        self.stderr
            .lock()
            .expect("mcp log")
            .back()
            .map(|l| format!(": {}", l.chars().take(300).collect::<String>()))
            .unwrap_or_default()
    }

    pub(super) fn alive(&self) -> bool {
        !self.ended.load(Ordering::SeqCst)
    }

    pub(super) async fn send(&self, message: &Value) -> Result<(), McpError> {
        let mut data = serde_json::to_vec(message).expect("json");
        data.push(b'\n');
        let mut stdin = self.stdin.lock().await;
        let Some(pipe) = stdin.as_mut() else {
            return Err(failed(format!("the server stopped{}", self.tail())));
        };
        if pipe.write_all(&data).await.is_err() || pipe.flush().await.is_err() {
            return Err(failed(format!("the server stopped{}", self.tail())));
        }
        Ok(())
    }

    /// Register request `id` and send it; the receiver resolves with the matching response.
    async fn send_request(
        &self,
        id: u64,
        method: &str,
        params: Value,
    ) -> Result<oneshot::Receiver<Result<Value, McpError>>, McpError> {
        let (slot, received) = oneshot::channel();
        self.pending.lock().expect("mcp pending").insert(id, slot);
        if let Err(error) = self
            .send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))
            .await
        {
            self.pending.lock().expect("mcp pending").remove(&id);
            return Err(error);
        }
        Ok(received)
    }

    pub(super) async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        mut cancel: Option<Cancel>,
    ) -> Result<Value, McpError> {
        if !self.alive() {
            return Err(failed(format!("the server is not running{}", self.tail())));
        }
        let id = self.next_id.fetch_add(1, Ordering::SeqCst) + 1;
        let received = self.send_request(id, method, params).await?;
        let outcome = tokio::select! {
            answer = received => match answer {
                Ok(Ok(message)) => return response_result(&message),
                Ok(Err(error)) => return Err(error),
                Err(_) => return Err(failed(format!("the server stopped{}", self.tail()))),
            },
            () = tokio::time::sleep(timeout) => timeout_error(method, timeout),
            () = cancelled(&mut cancel) => McpError::Cancelled,
        };
        self.pending.lock().expect("mcp pending").remove(&id);
        self.notify_cancelled(id, &outcome).await;
        Err(outcome)
    }

    /// Tell the server to stop working on request `id`; a failure to tell is ignored.
    async fn notify_cancelled(&self, id: u64, outcome: &McpError) {
        let _ = self
            .notify(
                "notifications/cancelled",
                Some(json!({"requestId": id, "reason": outcome.to_string()})),
            )
            .await;
    }

    pub(super) async fn notify(&self, method: &str, params: Option<Value>) -> Result<(), McpError> {
        let mut message = json!({"jsonrpc": "2.0", "method": method});
        if let Some(params) = params {
            message["params"] = params;
        }
        self.send(&message).await
    }

    /// As the spec says: close its stdin, give it a moment to exit, then end it and what it started.
    pub(super) async fn close(&self) {
        self.stdin.lock().await.take();
        let child = self.child.lock().await.take();
        let Some(mut child) = child else { return };
        if tokio::time::timeout(Duration::from_secs(2), child.wait())
            .await
            .is_err()
        {
            if let Some(pid) = self.pid {
                let _ = Command::new("kill")
                    .args(["-TERM", &format!("-{pid}")])
                    .stderr(Stdio::null())
                    .status()
                    .await;
                if tokio::time::timeout(Duration::from_secs(2), child.wait())
                    .await
                    .is_err()
                {
                    let _ = Command::new("kill")
                        .args(["-KILL", &format!("-{pid}")])
                        .stderr(Stdio::null())
                        .status()
                        .await;
                }
            }
            let _ = child.start_kill();
            let _ = child.wait().await;
        }
        let _ = &self.name;
    }
}

/// The command line of a stdio server: program, `args`, `env`, `cwd`, all three standard streams piped.
fn server_command(command: &str, config: &Map<String, Value>) -> Command {
    let mut process = Command::new(command);
    process
        .args(string_args(config))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    set_environment(&mut process, config);
    if let Some(dir) = config
        .get("cwd")
        .and_then(Value::as_str)
        .filter(|d| !d.is_empty())
    {
        process.current_dir(dir);
    }
    #[cfg(unix)]
    process.process_group(0); // its own group, so closing it ends its children too
    process
}

/// The `args` of a server entry, each as a string (any other value as its JSON text).
fn string_args(config: &Map<String, Value>) -> impl Iterator<Item = String> + '_ {
    config
        .get("args")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|a| a.as_str().map_or_else(|| a.to_string(), str::to_owned))
}

/// The `env` of a server entry.
fn set_environment(process: &mut Command, config: &Map<String, Value>) {
    let env = config.get("env").and_then(Value::as_object);
    for (key, value) in env.into_iter().flatten() {
        process.env(
            key,
            value
                .as_str()
                .map_or_else(|| value.to_string(), str::to_owned),
        );
    }
}

/// Keep the last 40 stderr lines of the server in `log`; `done` fires when the pipe closes.
fn spawn_stderr_log(
    label: String,
    stderr: tokio::process::ChildStderr,
    log: Arc<Mutex<VecDeque<String>>>,
    done: oneshot::Sender<()>,
) {
    tokio::spawn(async move {
        let mut lines = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let line = line.trim_end().to_owned();
            if line.is_empty() {
                continue;
            }
            if crate::env_settings::mcp_stderr_debug() {
                crate::elog!("[mcp {label}] {line}");
            }
            let mut log = log.lock().expect("mcp log");
            log.push_back(line);
            if log.len() > 40 {
                log.pop_front();
            }
        }
        let _ = done.send(());
    });
}

/// What the stdout reader of a stdio server needs besides the pipe.
struct StdoutReader {
    pending: Arc<Mutex<HashMap<u64, Slot>>>,
    writer: Arc<AsyncMutex<Option<ChildStdin>>>,
    log: Arc<Mutex<VecDeque<String>>>,
    ended: Arc<std::sync::atomic::AtomicBool>,
    done_rx: oneshot::Receiver<()>,
}

impl StdoutReader {
    /// The transport that shares this reader's state.
    fn transport(&self, name: &str, child: Child, pid: Option<u32>) -> StdioTransport {
        StdioTransport {
            name: name.to_owned(),
            stdin: self.writer.clone(),
            child: AsyncMutex::new(Some(child)),
            pid,
            pending: self.pending.clone(),
            next_id: AtomicU64::new(0),
            stderr: self.log.clone(),
            ended: self.ended.clone(),
        }
    }

    async fn run(self, stdout: tokio::process::ChildStdout) {
        let mut lines = BufReader::new(stdout).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Ok(message) = serde_json::from_str::<Value>(line) else {
                let mut log = self.log.lock().expect("mcp log");
                log.push_back(line.to_owned()); // a server that prints to stdout; the spec forbids it
                continue;
            };
            let batch = match message {
                Value::Array(items) => items,
                other => vec![other],
            };
            for m in batch.into_iter().filter(Value::is_object) {
                dispatch(&m, &self.pending, &self.writer).await;
            }
        }
        self.finish().await;
    }

    /// The pipe closed: every call still waiting gets the reason the server stopped.
    async fn finish(self) {
        self.ended.store(true, Ordering::SeqCst);
        // Let the stderr reader take the last log line first (the pipe closes with the process).
        let _ = tokio::time::timeout(Duration::from_secs(1), self.done_rx).await;
        let tail = self
            .log
            .lock()
            .expect("mcp log")
            .back()
            .map(|l| format!(": {}", l.chars().take(300).collect::<String>()))
            .unwrap_or_default();
        let error = failed(format!("the server stopped{tail}"));
        let slots: Vec<Slot> = self
            .pending
            .lock()
            .expect("mcp pending")
            .drain()
            .map(|(_, s)| s)
            .collect();
        for slot in slots {
            let _ = slot.send(Err(error.clone()));
        }
    }
}
