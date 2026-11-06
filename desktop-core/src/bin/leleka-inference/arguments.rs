//! Small argument parsers of the inference binary: the stop signal, a pinned digest and one option with its operand.

/// Ctrl-C everywhere; on Windows also Ctrl-Break, which is how `leleka run` asks a child (they run in their own process
/// groups, where Ctrl-C is not delivered) to drain and stop.
pub(super) async fn stop_signal() {
    #[cfg(windows)]
    if let Ok(mut break_signal) = tokio::signal::windows::ctrl_break() {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = break_signal.recv() => {}
        }
        return;
    }
    let _ = tokio::signal::ctrl_c().await;
}

/// 64 hex digits as a SHA-256.
pub(super) fn parse_sha256(text: &str) -> Result<[u8; 32], &'static str> {
    let mut out = [0u8; 32];
    hex::decode_to_slice(text, &mut out).map_err(|_| "invalid_kar_sparse_extents_sha256")?;
    Ok(out)
}

/// Remove `--name VALUE` from `args` and return the value (`None` if absent, an error if it is repeated or has none).
pub(super) fn take_option(
    args: &mut Vec<String>,
    name: &str,
) -> Result<Option<String>, &'static str> {
    let Some(position) = args.iter().position(|arg| arg == name) else {
        return Ok(None);
    };
    let value = args
        .get(position + 1)
        .cloned()
        .ok_or("option_value_required")?;
    args.drain(position..position + 2);
    if args.iter().any(|arg| arg == name) {
        return Err("duplicate_option");
    }
    Ok(Some(value))
}
