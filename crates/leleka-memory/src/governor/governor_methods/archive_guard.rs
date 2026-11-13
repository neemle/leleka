//! The steps of guarding a sealed KAR memfd (map it, decide and attempt the lock, report; read the swap state and heal
//! it), split out of [`Governor::guard_archive_extents`] and [`Governor::residency_tick`].
#![cfg(all(target_os = "linux", target_pointer_width = "64"))]

use super::{
    Clock, GIB, Governor, Guarded, Instant, LockDecision, LockMode, LockOutcome, LockReport, MIB, Ordering, Policy,
    Refusal, gib,
};
use crate::lock::{FdMapping, Residency, SharedPageLocking, Span, compact_piece, spans_bytes};

/// What every lock report of one `guard_archive_extents` call shares.
pub(super) struct ReportBase {
    pub(super) mode: LockMode,
    pub(super) started: Instant,
    pub(super) memlock: Option<(u64, u64)>,
    pub(super) extent_bytes: Option<u64>,
}

/// A refusal with the `memlock` code.
fn memlock_refusal(message: String, numbers: Vec<(String, u64)>, advice: Vec<String>) -> Refusal {
    Refusal { code: "memlock", message, numbers, advice }
}

/// The extents of a sparse archive must lie inside the `len`-byte descriptor.
pub(super) fn check_extents(extents: Option<&[Span]>, len: u64) -> Result<(), Refusal> {
    if let Some(spans) = extents
        && let Err(why) = crate::lock::check_spans(spans, len)
    {
        let message = format!("the sparse archive extents are invalid: {why}");
        return Err(memlock_refusal(message, vec![("archive".to_owned(), len)], vec![]));
    }
    Ok(())
}

/// Map a private READ-ONLY reopen of the descriptor, never the descriptor itself: a write-sealed memfd refuses a
/// shared mapping that could become writable (EPERM on kernels up to 5.15 when the description is read-write), and a
/// read-only description can never become writable, so the mapping is allowed everywhere and is immutable by
/// construction.
fn map_readonly_reopen(
    pages: SharedPageLocking,
    fd: std::os::fd::BorrowedFd<'_>,
    len: u64,
) -> std::io::Result<FdMapping> {
    use std::os::fd::{AsFd as _, AsRawFd as _};
    let path = format!("/proc/self/fd/{}", fd.as_raw_fd());
    let file = std::fs::OpenOptions::new()
        .read(true)
        .open(path)
        .map_err(|e| std::io::Error::new(e.kind(), format!("cannot reopen the descriptor read-only: {e}")))?;
    FdMapping::map_readonly(pages, file.as_fd(), usize::try_from(len).unwrap_or(usize::MAX))
}

/// The refusal of `LELEKA_MEMORY_LOCK=require` when the archive could not be locked.
pub(super) fn require_refusal(decision: &LockDecision, outcome: &LockOutcome, resident: u64) -> Refusal {
    let (numbers, advice) = match decision {
        LockDecision::Insufficient { need, soft, hard, advice } => (
            vec![
                ("needed to lock".to_owned(), *need),
                ("RLIMIT_MEMLOCK soft".to_owned(), *soft),
                ("RLIMIT_MEMLOCK hard".to_owned(), *hard),
            ],
            advice.clone(),
        ),
        _ => (vec![("archive".to_owned(), resident)], vec![]),
    };
    let message = format!("LELEKA_MEMORY_LOCK=require but the sealed KAR memfd could not be locked ({outcome:?})");
    memlock_refusal(message, numbers, advice)
}

impl Guarded {
    /// The guard of a freshly locked archive: nothing swapped, nothing healed yet.
    pub(super) fn new(mapping: FdMapping, report: LockReport, extents: Option<&[Span]>) -> Self {
        Self {
            mapping,
            report,
            extents: extents.map(<[_]>::to_vec),
            cursor: 0,
            last_swapped: 0,
            warned_swapped: 0,
            last_check: None,
            last: None,
        }
    }
}

impl Governor {
    /// Map the archive descriptor through the installed page-locking adapter (an error when none was installed).
    pub(super) fn map_readonly_archive(&self, fd: std::os::fd::BorrowedFd<'_>, len: u64) -> std::io::Result<FdMapping> {
        let pages = self.pages.clone();
        let pages = pages.ok_or_else(|| std::io::Error::other("no page-locking adapter was installed"))?;
        map_readonly_reopen(pages, fd, len)
    }

    /// The report of a lock attempt that mapped `mapping_bytes` of the archive.
    pub(super) fn lock_report(
        &self,
        base: &ReportBase,
        decision: LockDecision,
        outcome: LockOutcome,
        mapping_bytes: u64,
    ) -> LockReport {
        LockReport {
            mode: base.mode,
            decision,
            outcome,
            mapping_bytes,
            extent_bytes: base.extent_bytes,
            memlock_soft: base.memlock.map(|m| m.0),
            memlock_hard: base.memlock.map(|m| m.1),
            millis: self.inner.clock.since(base.started).as_secs_f64() * 1e3,
        }
    }

    /// The archive could not be mapped: report it, and refuse when the lock is required.
    pub(super) fn unmapped_archive(
        &self,
        base: &ReportBase,
        decision: LockDecision,
        e: &std::io::Error,
    ) -> Result<LockReport, Refusal> {
        let outcome = LockOutcome::NotAttempted { why: format!("mmap of the archive failed: {e}") };
        let report = self.lock_report(base, decision, outcome, 0);
        self.log(&format!("WARNING: cannot map the sealed KAR memfd for the residency guard: {e}"));
        if base.mode == LockMode::Require {
            return Err(memlock_refusal(format!("mmap of the archive failed: {e}"), vec![], vec![]));
        }
        Ok(report)
    }

    /// Act on the lock decision: do nothing, say why the lock cannot cover the archive, or lock it.
    pub(super) fn apply_decision(
        &self,
        decision: &LockDecision,
        mapping: &mut FdMapping,
        extents: Option<&[Span]>,
        resident: u64,
    ) -> LockOutcome {
        match decision {
            LockDecision::Off => LockOutcome::NotAttempted { why: "LELEKA_MEMORY_LOCK=off".into() },
            LockDecision::Insufficient { need, soft, hard, advice } => {
                self.insufficient_outcome(resident, (*need, *soft, *hard), advice)
            }
            LockDecision::Attempt { raise_soft_to } => self.attempt_lock(mapping, extents, *raise_soft_to, resident),
        }
    }

    /// `RLIMIT_MEMLOCK` cannot cover the archive: the archive stays swappable, and the log says how to change that.
    fn insufficient_outcome(&self, resident: u64, limits: (u64, u64, u64), advice: &[String]) -> LockOutcome {
        let (need, soft, hard) = limits;
        let hard_text = if hard == u64::MAX { "unlimited".into() } else { (hard >> 20).to_string() };
        let why =
            format!("RLIMIT_MEMLOCK soft {} MiB / hard {hard_text} MiB cannot cover {} MiB", soft >> 20, need >> 20);
        self.log(&format!(
            "WARNING: the sealed KAR memfd ({}) stays swappable: {why}. To keep it resident: {}",
            gib(resident),
            advice.join(" | ")
        ));
        LockOutcome::NotAttempted { why }
    }

    /// `mlock` the archive (or only its extents) chunk by chunk and log the outcome.
    fn attempt_lock(
        &self,
        mapping: &mut FdMapping,
        extents: Option<&[Span]>,
        raise_soft_to: Option<u64>,
        len: u64,
    ) -> LockOutcome {
        if let Some(to) = raise_soft_to
            && let Err(e) = mapping.raise_memlock_soft(to)
        {
            self.log(&format!("WARNING: could not raise the soft RLIMIT_MEMLOCK to {} MiB: {e}", to >> 20));
        }
        let policy = self.policy();
        let swapped = self.mapping_swapped(mapping).unwrap_or(0);
        let src = self.inner.src.clone();
        let allow = |n: u64| {
            // a swapped-out chunk is read back into RAM: keep the hard floor + reserve
            let need = if swapped > 0 { n } else { 0 };
            let floor = policy.hard_floor + policy.reserve;
            src.facts().effective_available().is_none_or(|a| a.saturating_sub(need) >= floor)
        };
        let outcome = match extents {
            Some(spans) => mapping.lock_ranges(spans, GIB, allow),
            None => mapping.lock(GIB, allow),
        };
        self.log_lock_outcome(&outcome, len);
        outcome
    }

    fn log_lock_outcome(&self, outcome: &LockOutcome, len: u64) {
        match outcome {
            LockOutcome::Locked { bytes } => {
                self.log(&format!("sealed KAR memfd locked in RAM: {} (mlock, never swapped)", gib(*bytes)))
            }
            LockOutcome::Partial { locked, why, .. } => {
                self.log(&format!("WARNING: sealed KAR memfd lock stopped at {} of {}: {why}", gib(*locked), gib(len)))
            }
            LockOutcome::NotAttempted { why } => self.log(&format!("sealed KAR memfd lock not attempted: {why}")),
        }
    }

    /// Warn (at most once per 64 MiB step) while pages of the archive are swapped out.
    pub(super) fn warn_swapped(&self, g: &mut Guarded, r: &Residency, read_ms: f64) {
        if r.swapped_bytes >= 64 * MIB && r.swapped_bytes.abs_diff(g.warned_swapped) >= 64 * MIB {
            g.warned_swapped = r.swapped_bytes;
            let healing = if self.inner.cfg.heal { "; healing" } else { "" };
            self.log(&format!(
                "WARNING: {} MiB of the sealed KAR memfd are swapped out ({} of {} resident, locked {} MiB; smaps \
                 read {read_ms:.0} ms): PLE reads fault from swap until they are pulled back{healing}",
                r.swapped_bytes >> 20,
                gib(r.rss_bytes),
                gib(r.mapping_bytes),
                r.locked_bytes >> 20,
            ));
        } else if r.swapped_bytes < 64 * MIB {
            g.warned_swapped = 0;
        }
    }

    /// Pull swapped pages back in, up to one tick's budget, when the host has the memory for it.
    pub(super) fn heal(&self, g: &mut Guarded, r: &Residency, policy: &Policy) {
        let budget = self.inner.cfg.heal_bytes_per_tick.min(r.swapped_bytes.max(GIB));
        let has_room = self
            .inner
            .src
            .facts()
            .effective_available()
            .is_some_and(|a| a.saturating_sub(budget.min(r.swapped_bytes)) >= policy.soft_floor + policy.reserve);
        if !has_room {
            return;
        }
        let done = match g.extents.clone() {
            Some(spans) => heal_extents(g, &spans, budget),
            None => heal_whole(g, budget),
        };
        self.inner.counters.heal_bytes.fetch_add(done, Ordering::Relaxed);
        self.inner.counters.heal_runs.fetch_add(1, Ordering::Relaxed);
    }
}

/// Populate a sparse archive: walk the concatenation of the extents, never a hole. Returns the bytes populated.
fn heal_extents(g: &mut Guarded, spans: &[Span], budget: u64) -> u64 {
    let total = spans_bytes(spans);
    let mut done = 0;
    while done < budget && done < total {
        if g.cursor >= total {
            g.cursor = 0;
        }
        let want = (256 * MIB).min(budget - done);
        let Some((offset, piece)) = compact_piece(spans, g.cursor, want) else {
            break;
        };
        // whole pages; the last page of the last extent may be partial and is rounded up by the kernel
        let n = if g.cursor + piece == total || piece < 4096 { piece } else { piece / 4096 * 4096 };
        if g.mapping.populate(offset, n).is_err() {
            break;
        }
        g.cursor += n;
        done += n;
    }
    done
}

/// Populate a full archive page by page from the cursor. Returns the bytes populated.
fn heal_whole(g: &mut Guarded, budget: u64) -> u64 {
    let total = g.mapping.len();
    let mut done = 0;
    while done < budget && done < total {
        if g.cursor >= total {
            g.cursor = 0;
        }
        let n = (256 * MIB).min(total - g.cursor).min(budget - done) / 4096 * 4096;
        if n == 0 || g.mapping.populate(g.cursor, n).is_err() {
            break;
        }
        g.cursor += n;
        done += n;
    }
    done
}
