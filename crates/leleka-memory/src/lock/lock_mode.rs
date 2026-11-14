//! Memory-lock policy for the model archive: parsing of the lock mode, the pure decision whether RLIMIT_MEMLOCK and
//! capabilities allow locking, with operator advice, and span helpers (checks, compact space walk, smaps residency).

use super::{CAP_IPC_LOCK_BIT, LockDecision, LockMode, LockOutcome, PAGE, ProcStatus, Residency, Span, procfs};

impl LockMode {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "off" | "0" => Some(Self::Off),
            "try" | "auto" => Some(Self::Try),
            "require" | "on" | "1" => Some(Self::Require),
            _ => None,
        }
    }
}

/// What the operator can change when `RLIMIT_MEMLOCK` cannot cover `need` bytes.
fn memlock_advice(need: u64) -> Vec<String> {
    vec![
        format!(
            "raise RLIMIT_MEMLOCK to at least {} MiB: systemd `LimitMEMLOCK=infinity` in the service unit (the \
             leleka unit sets it), or `ulimit -l unlimited` / /etc/security/limits.conf `memlock` for the user",
            need >> 20
        ),
        "or grant the binary CAP_IPC_LOCK (`setcap cap_ipc_lock+ep` / systemd `AmbientCapabilities=CAP_IPC_LOCK`)"
            .into(),
        concat!(
            "without the lock the guard still detects swapped pages and pulls them back ",
            "(MADV_POPULATE_READ); lower vm.swappiness and `MemoryLow=` on the service cgroup also keep the ",
            "memfd out of swap"
        )
        .into(),
    ]
}

/// Pure: can `len` bytes be locked given `RLIMIT_MEMLOCK` (`soft`, `hard`), what is already locked and the
/// capabilities?
pub fn plan_lock(mode: LockMode, len: u64, memlock: Option<(u64, u64)>, status: &ProcStatus) -> LockDecision {
    if mode == LockMode::Off {
        return LockDecision::Off;
    }
    if status.cap_eff.is_some_and(|c| c & CAP_IPC_LOCK_BIT != 0) {
        return LockDecision::Attempt { raise_soft_to: None };
    }
    let already = status.vm_lck.unwrap_or(0);
    let need = len.saturating_add(already);
    match memlock {
        Some((soft, _)) if soft >= need => LockDecision::Attempt { raise_soft_to: None },
        Some((_, hard)) if hard >= need => LockDecision::Attempt { raise_soft_to: Some(need) },
        Some((soft, hard)) => LockDecision::Insufficient { need, soft, hard, advice: memlock_advice(need) },
        None => LockDecision::Attempt { raise_soft_to: None },
    }
}

impl LockOutcome {
    pub fn locked_bytes(&self) -> u64 {
        match self {
            LockOutcome::Locked { bytes } => *bytes,
            LockOutcome::Partial { locked, .. } => *locked,
            LockOutcome::NotAttempted { .. } => 0,
        }
    }
}

/// Find the mapping that starts at `start` in `smaps` text and report its swap.
pub fn residency_from_smaps(smaps: &str, start: u64, len: u64) -> Option<Residency> {
    procfs::parse_smaps(smaps).into_iter().find(|e| e.start == start && e.end - e.start >= len).map(|e| Residency {
        mapping_bytes: e.end - e.start,
        swapped_bytes: e.swap,
        rss_bytes: e.rss,
        locked_bytes: e.locked,
    })
}

/// Total bytes of a list of spans.
pub fn spans_bytes(spans: &[Span]) -> u64 {
    spans.iter().map(|s| s.1).sum()
}

/// Are the spans usable for `mlock` / `madvise` on a mapping of `len` bytes: page-aligned starts, non-empty, sorted,
/// disjoint, inside?
pub fn check_spans(spans: &[Span], len: u64) -> Result<(), String> {
    let mut previous_end = 0u64;
    for (i, (offset, n)) in spans.iter().enumerate() {
        let end = offset.checked_add(*n).ok_or_else(|| format!("span {i} overflows"))?;
        if !offset.is_multiple_of(PAGE) || *n == 0 || end > len || *offset < previous_end {
            return Err(format!(
                "span {i} ({offset}+{n}) is unaligned, empty, out of order or outside the mapping of {len} bytes"
            ));
        }
        previous_end = end;
    }
    Ok(())
}

/// The piece of the spans at position `pos` of their concatenation ("compact space"): `(offset in the mapping, bytes)`,
/// at most `max` bytes and never across the end of a span. `None` when `pos` is past the last byte (or `max` is 0). A
/// sparse archive is walked with this so that nothing is ever asked of a hole.
pub fn compact_piece(spans: &[Span], pos: u64, max: u64) -> Option<(u64, u64)> {
    let mut start = 0u64;
    for (offset, n) in spans {
        if pos < start + n {
            let inside = pos - start;
            let piece = (n - inside).min(max);
            return (piece > 0).then_some((offset + inside, piece));
        }
        start += n;
    }
    None
}
