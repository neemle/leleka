//! `Governor::guard_archive_extents` and `Governor::residency_tick`: the two calls that guard a sealed archive and heal
//! its swapped pages.
//! The steps themselves are in `archive_guard`; this file is the entry points the engine and the sampler call.

use super::{Clock, Governor, Level, LockMode, LockOutcome, LockReport, MIB, ProcSource, Refusal, lock};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use super::{Guarded, archive_guard, plan_lock, residency_from_smaps};

impl Governor {
    /// [`Self::guard_archive`] for a sparse memfd: `extents` are the `(offset, len)` ranges that hold data, everything
    /// else of the `len`-byte descriptor is a hole. Only the extents are locked and healed (locking or populating a
    /// hole allocates zero pages for it, which would turn the sparse copy back into the full archive), the lock limit
    /// is judged against their size, and the report says so. `None` is the whole archive.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub fn guard_archive_extents(
        &self,
        fd: std::os::fd::BorrowedFd<'_>,
        len: u64,
        extents: Option<&[crate::lock::Span]>,
    ) -> Result<LockReport, Refusal> {
        let started = self.inner.clock.now();
        let facts = self.probe();
        let mode = self.inner.cfg.lock_mode;
        archive_guard::check_extents(extents, len)?;
        // the bytes that are resident and have to be locked
        let resident = extents.map_or(len, crate::lock::spans_bytes);
        let extent_bytes = extents.map(crate::lock::spans_bytes);
        let base = archive_guard::ReportBase { mode, started, memlock: facts.memlock, extent_bytes };
        let decision = plan_lock(mode, resident, facts.memlock, &facts.status);
        let mut mapping = match self.map_readonly_archive(fd, len) {
            Ok(m) => m,
            Err(e) => return self.unmapped_archive(&base, decision, &e),
        };
        let outcome = self.apply_decision(&decision, &mut mapping, extents, resident);
        let report = self.lock_report(&base, decision.clone(), outcome.clone(), len);
        if mode == LockMode::Require && !matches!(outcome, LockOutcome::Locked { .. }) {
            return Err(archive_guard::require_refusal(&decision, &outcome, resident));
        }
        *lock(&self.inner.guarded) = Some(Guarded::new(mapping, report.clone(), extents));
        Ok(report)
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub(in super::super) fn mapping_swapped(&self, mapping: &crate::lock::FdMapping) -> Option<u64> {
        let text = self.inner.src.read("/proc/self/smaps").ok()?;
        residency_from_smaps(&text, mapping.start(), mapping.len()).map(|r| r.swapped_bytes)
    }

    /// Read the swap state of the archive mapping; warn when pages are swapped; pull them back when allowed.
    /// Returns the swapped bytes found (0 when no mapping is guarded).
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub fn residency_tick(&self) -> u64 {
        let policy = self.policy();
        let mut slot = lock(&self.inner.guarded);
        let Some(g) = slot.as_mut() else { return 0 };
        let started = self.inner.clock.now();
        let Some(text) = self.inner.src.read("/proc/self/smaps").ok() else { return 0 };
        let Some(r) = residency_from_smaps(&text, g.mapping.start(), g.mapping.len()) else { return 0 };
        let read_ms = self.inner.clock.since(started).as_secs_f64() * 1e3;
        g.last = Some(r);
        g.last_check = Some(self.inner.clock.now());
        g.last_swapped = r.swapped_bytes;
        self.warn_swapped(g, &r, read_ms);
        if self.inner.cfg.heal && r.swapped_bytes >= 16 * MIB && self.level() == Level::Normal {
            self.heal(g, &r, &policy);
        }
        r.swapped_bytes
    }

    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    pub fn residency_tick(&self) -> u64 {
        0
    }
}
