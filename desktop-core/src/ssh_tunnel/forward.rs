//! One accepted connection: an `ssh -W` child whose stdio is joined to the socket.
use std::{
    process::{ExitStatus, Stdio},
    time::Duration,
};
use tokio::{
    io::AsyncWriteExt,
    net::TcpStream,
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::watch,
};

pub(super) async fn forward(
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
    let (mut child, input, output) = spawn(program, args)?;
    let result = pump(&mut stream, input, output, cancel).await;
    let status = reap(&mut child).await;
    let _ = stream.shutdown().await;
    if status.is_some_and(|s| !s.success()) {
        Err(())
    } else {
        result
    }
}

fn spawn(program: &str, args: &[String]) -> Result<(Child, ChildStdin, ChildStdout), ()> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| ())?;
    let input = child.stdin.take().ok_or(())?;
    let output = child.stdout.take().ok_or(())?;
    Ok((child, input, output))
}

/// Both directions are bounded by copy's fixed buffer and pipe/socket backpressure.
/// EOF ends this SSH connection; no request replay or cross-connection byte reuse.
async fn pump(
    stream: &mut TcpStream,
    mut input: ChildStdin,
    mut output: ChildStdout,
    mut cancel: watch::Receiver<bool>,
) -> Result<(), ()> {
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
        r = &mut down => r,
        r = &mut up => if r.is_err() {
            r
        } else {
            tokio::select! { r = &mut down => r, _ = cancel.changed() => Ok(()) }
        },
        _ = cancel.changed() => Ok(()),
    }
}

/// Gives the child a moment to exit on its own, then kills it; `None` when it had to be killed.
async fn reap(child: &mut Child) -> Option<ExitStatus> {
    match tokio::time::timeout(Duration::from_millis(100), child.wait()).await {
        Ok(Ok(s)) => Some(s),
        _ => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            None
        }
    }
}
