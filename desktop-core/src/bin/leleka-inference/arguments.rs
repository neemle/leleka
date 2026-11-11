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

/// Consume one standalone execution flag at tuple boundaries (operands of the four-item source tuples stay opaque).
///
/// Returns whether `flag` was given and the remaining arguments; when it was, `replacement` (the closed old profile
/// grammar the flag reuses) is appended. Another execution flag in `others` makes the selection ambiguous.
pub(super) fn select_execution_flag(
    args: &[String],
    flag: &str,
    others: &[&str],
    duplicate: &'static str,
    replacement: &str,
) -> Result<(bool, Vec<String>), &'static str> {
    let (selected, other_selection, mut ordinary) =
        scan_execution_flag(args, flag, others, duplicate)?;
    if selected {
        if other_selection {
            return Err("conflicting_experimental_execution_flags");
        }
        ordinary.push(replacement.into());
    }
    Ok((selected, ordinary))
}

/// Walk the arguments tuple by tuple: (flag given, another execution flag given, everything else in order).
fn scan_execution_flag(
    args: &[String],
    flag: &str,
    others: &[&str],
    duplicate: &'static str,
) -> Result<(bool, bool, Vec<String>), &'static str> {
    let mut selected = false;
    let mut other_selection = false;
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0;
    while offset < args.len() {
        if args[offset] == flag {
            if selected {
                return Err(duplicate);
            }
            selected = true;
            offset += 1;
        } else if others.contains(&args[offset].as_str()) {
            other_selection = true;
            ordinary.push(args[offset].clone());
            offset += 1;
        } else {
            ordinary.extend_from_slice(source_tuple(args, offset)?);
            offset += 4;
        }
    }
    Ok((selected, other_selection, ordinary))
}

/// The four-item source tuple that starts at `offset`.
pub(super) fn source_tuple(args: &[String], offset: usize) -> Result<&[String], &'static str> {
    let end = offset
        .checked_add(4)
        .ok_or("invalid_operator_source_pairs")?;
    args.get(offset..end).ok_or("invalid_operator_source_pairs")
}
