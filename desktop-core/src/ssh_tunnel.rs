//! Owned local listener + isolated OpenSSH stdio forwards. No remote commands.
use crate::remote::SshProfile;
use serde::{Deserialize, Serialize};
use std::{
    net::SocketAddr,
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use tokio::{
    io::AsyncWriteExt,
    net::{TcpListener, TcpStream},
    process::Command,
    sync::{Semaphore, watch},
    task::JoinSet,
};
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub schema_version: u32,
    pub ssh: SshProfile,
    pub listen: SocketAddr,
    pub remote_port: u16,
    pub max_connections: usize,
}
impl Config {
    pub fn arguments(&self) -> Result<Vec<String>, String> {
        if self.schema_version != 1
            || !self.listen.ip().is_loopback()
            || self.remote_port == 0
            || !(1..=16).contains(&self.max_connections)
        {
            return Err("invalid SSH tunnel profile".into());
        }
        let mut args = self.ssh.arguments()?;
        args.truncate(args.len() - 4); // remove -- host sh -s; no remote shell command
        args.extend(
            [
                "-o",
                "ControlMaster=no",
                "-o",
                "ControlPath=none",
                "-o",
                "ControlPersist=no",
                "-o",
                "ForwardX11=no",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "ServerAliveInterval=10",
                "-o",
                "ServerAliveCountMax=3",
                "-W",
            ]
            .into_iter()
            .map(str::to_owned),
        );
        args.extend([
            format!("127.0.0.1:{}", self.remote_port),
            "--".into(),
            self.ssh.host.clone(),
        ]);
        Ok(args)
    }
}
#[derive(Clone, Default)]
pub struct Counters {
    accepted: Arc<AtomicU64>,
    active: Arc<AtomicU64>,
    completed: Arc<AtomicU64>,
    failed: Arc<AtomicU64>,
    rejected: Arc<AtomicU64>,
}
#[derive(Serialize)]
pub struct Snapshot {
    pub accepted: u64,
    pub active: u64,
    pub completed: u64,
    pub failed: u64,
    pub rejected: u64,
}
impl Counters {
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            accepted: self.accepted.load(Ordering::Relaxed),
            active: self.active.load(Ordering::Relaxed),
            completed: self.completed.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            rejected: self.rejected.load(Ordering::Relaxed),
        }
    }
}
struct Active(Counters);
impl Drop for Active {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::Relaxed);
    }
}
pub struct Tunnel {
    listener: TcpListener,
    args: Vec<String>,
    limit: usize,
    counters: Counters,
}
impl Tunnel {
    pub async fn bind(config: &Config) -> Result<Self, String> {
        let args = config.arguments()?;
        let listener = TcpListener::bind(config.listen)
            .await
            .map_err(|_| "SSH tunnel local port unavailable")?;
        Ok(Self {
            listener,
            args,
            limit: config.max_connections,
            counters: Counters::default(),
        })
    }
    pub fn address(&self) -> SocketAddr {
        self.listener.local_addr().expect("bound listener")
    }
    pub fn counters(&self) -> Counters {
        self.counters.clone()
    }
    pub async fn serve(self, shutdown: impl Future<Output = ()> + Send) -> Result<(), String> {
        self.run("ssh", shutdown).await
    }
    async fn run(
        self,
        program: &str,
        shutdown: impl Future<Output = ()> + Send,
    ) -> Result<(), String> {
        let permits = Arc::new(Semaphore::new(self.limit));
        let mut tasks = JoinSet::new();
        let (cancel_tx, cancel) = watch::channel(false);
        tokio::pin!(shutdown);
        let mut next_start = tokio::time::Instant::now();
        loop {
            tokio::select! {
                _=&mut shutdown=>break,
                Some(_)=tasks.join_next(),if !tasks.is_empty()=>{},
                accepted=self.listener.accept()=>{
                    let (stream,_)=accepted.map_err(|_|"tunnel accept failed")?;
                    let Ok(permit)=permits.clone().try_acquire_owned() else{self.counters.rejected.fetch_add(1,Ordering::Relaxed);drop(stream);continue};
                    self.counters.accepted.fetch_add(1,Ordering::Relaxed);self.counters.active.fetch_add(1,Ordering::Relaxed);
                    let args=self.args.clone();let program=program.to_string();let counters=self.counters.clone();let cancel=cancel.clone();
                    let start=std::cmp::max(next_start,tokio::time::Instant::now());next_start=start+Duration::from_millis(250);
                    tasks.spawn(async move{
                        let _permit=permit;let _active=Active(counters.clone());
                        let result=forward(stream,&program,&args,cancel,start).await;
                        if result.is_ok(){counters.completed.fetch_add(1,Ordering::Relaxed);}else{counters.failed.fetch_add(1,Ordering::Relaxed);}
                    });
                }
            }
        }
        cancel_tx.send_replace(true);
        while tasks.join_next().await.is_some() {}
        Ok(())
    }
}
async fn forward(
    mut stream: TcpStream,
    program: &str,
    args: &[String],
    mut cancel: watch::Receiver<bool>,
    start: tokio::time::Instant,
) -> Result<(), ()> {
    tokio::select! {_=tokio::time::sleep_until(start)=>{},_=cancel.changed()=>return Ok(())}
    if *cancel.borrow() {
        return Ok(());
    }
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| ())?;
    let mut input = child.stdin.take().ok_or(())?;
    let mut output = child.stdout.take().ok_or(())?;
    // Both directions are bounded by copy's fixed buffer and pipe/socket backpressure.
    // EOF ends this SSH connection; no request replay or cross-connection byte reuse.
    let result = {
        let (mut read, mut write) = stream.split();
        let up = async move {
            let result = tokio::io::copy(&mut read, &mut input).await;
            let _ = input.shutdown().await;
            drop(input);
            result.map(|_| ()).map_err(|_| ())
        };
        let down = async {
            let result = tokio::io::copy(&mut output, &mut write).await;
            let _ = write.shutdown().await;
            result.map(|_| ()).map_err(|_| ())
        };
        tokio::pin!(up, down);
        tokio::select! {
            r=&mut down=>r,
            r=&mut up=>if r.is_err(){r}else{tokio::select!{r=&mut down=>r,_=cancel.changed()=>Ok(())}},
            _=cancel.changed()=>Ok(()),
        }
    };
    drop(output);
    let status = match tokio::time::timeout(Duration::from_millis(100), child.wait()).await {
        Ok(Ok(s)) => Some(s),
        _ => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            None
        }
    };
    let _ = stream.shutdown().await;
    if status.is_some_and(|s| !s.success()) {
        Err(())
    } else {
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncReadExt;
    fn config() -> Config {
        Config {
            schema_version: 1,
            ssh: SshProfile {
                schema_version: 1,
                id: "test".into(),
                host: "example.test".into(),
                user: None,
                port: None,
                identity_file: None,
            },
            listen: "127.0.0.1:0".parse().unwrap(),
            remote_port: 18766,
            max_connections: 2,
        }
    }
    #[test]
    fn safe_stdio_forward_arguments_and_validation() {
        let c = config();
        let a = c.arguments().unwrap();
        for v in [
            "StrictHostKeyChecking=yes",
            "ClearAllForwardings=yes",
            "ControlMaster=no",
            "ControlPath=none",
            "ControlPersist=no",
            "ForwardAgent=no",
            "PermitLocalCommand=no",
            "-W",
            "127.0.0.1:18766",
        ] {
            assert!(a.iter().any(|x| x == v), "{v}");
        }
        assert_eq!(&a[a.len() - 2..], ["--", "example.test"]);
        assert!(!a.iter().any(|x| x == "sh" || x == "-s" || x == "-L"));
        let mut bad = c.clone();
        bad.listen = "0.0.0.0:1234".parse().unwrap();
        assert!(bad.arguments().is_err());
        bad = c.clone();
        bad.remote_port = 0;
        assert!(bad.arguments().is_err());
        bad = c;
        bad.ssh.host = "-oProxyCommand=bad".into();
        assert!(bad.arguments().is_err());
    }
    #[tokio::test]
    async fn occupied_port_is_not_replaced() {
        let held = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut c = config();
        c.listen = held.local_addr().unwrap();
        assert!(Tunnel::bind(&c).await.is_err());
        assert!(TcpStream::connect(c.listen).await.is_ok());
    }
    // A direct subprocess exercises backpressure, binary data, half-close, lifetime,
    // connection admission and recreation independently of an SSH daemon.
    #[cfg(unix)]
    #[tokio::test]
    async fn bytes_half_close_reconnect_and_owned_shutdown() {
        let t = Tunnel::bind(&config()).await.unwrap();
        let addr = t.address();
        let stats = t.counters();
        let (stop, rx) = tokio::sync::oneshot::channel();
        // cat is a byte transport fixture; remove SSH arguments only inside this test.
        let t = Tunnel { args: vec![], ..t };
        let task = tokio::spawn(t.run("/bin/cat", async {
            let _ = rx.await;
        }));
        for _ in 0..2 {
            let mut stream = TcpStream::connect(addr).await.unwrap();
            let data: Vec<u8> = (0..300_000).map(|i| (i % 251) as u8).collect();
            let (mut r, mut w) = stream.split();
            let writer = async {
                w.write_all(&data).await.unwrap();
                w.shutdown().await.unwrap();
            };
            let reader = async {
                let mut out = vec![];
                r.read_to_end(&mut out).await.unwrap();
                out
            };
            let (_, out) = tokio::time::timeout(Duration::from_secs(4), async {
                tokio::join!(writer, reader)
            })
            .await
            .unwrap();
            assert_eq!(out, data);
        }
        let mut a = TcpStream::connect(addr).await.unwrap();
        a.write_all(b"a").await.unwrap();
        let mut b = [0];
        a.read_exact(&mut b).await.unwrap();
        stop.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(stats.snapshot().active, 0);
        assert_eq!(stats.snapshot().accepted, 3);
        assert_eq!(a.read(&mut b).await.unwrap(), 0);
        assert!(TcpListener::bind(addr).await.is_ok());
    }
    #[cfg(unix)]
    #[tokio::test]
    async fn failure_isolated_and_connection_limit_enforced() {
        let mut c = config();
        c.max_connections = 1;
        let t = Tunnel::bind(&c).await.unwrap();
        let addr = t.address();
        let stats = t.counters();
        let (stop, rx) = tokio::sync::oneshot::channel();
        let t = Tunnel { args: vec![], ..t };
        let task = tokio::spawn(t.run("/bin/cat", async {
            let _ = rx.await;
        }));
        let mut first = TcpStream::connect(addr).await.unwrap();
        first.write_all(b"x").await.unwrap();
        let mut b = [0];
        first.read_exact(&mut b).await.unwrap();
        let mut second = TcpStream::connect(addr).await.unwrap();
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), second.read(&mut b))
                .await
                .unwrap()
                .unwrap(),
            0
        );
        assert_eq!(stats.snapshot().rejected, 1);
        stop.send(()).unwrap();
        task.await.unwrap().unwrap();
        let t = Tunnel::bind(&c).await.unwrap();
        let addr = t.address();
        let stats = t.counters();
        let (stop, rx) = tokio::sync::oneshot::channel();
        let t = Tunnel { args: vec![], ..t };
        let task = tokio::spawn(t.run("/usr/bin/false", async {
            let _ = rx.await;
        }));
        let mut client = TcpStream::connect(addr).await.unwrap();
        assert_eq!(client.read(&mut b).await.unwrap(), 0);
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(stats.snapshot().failed, 1);
        stop.send(()).unwrap();
        task.await.unwrap().unwrap();
    }
}
