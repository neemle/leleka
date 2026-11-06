//! Moved out of the parent module by STRA-338: impl Governor (3).

#[allow(unused_imports)]
use super::*;

impl Governor {
    /// [`Self::guard_archive`] for a sparse memfd: `extents` are the `(offset, len)` ranges that hold data, everything else of the
    /// `len`-byte descriptor is a hole. Only the extents are locked and healed (locking or populating a hole allocates zero
    /// pages for it, which would turn the sparse copy back into the full archive), the lock limit is judged against their
    /// size, and the report says so. `None` is the whole archive.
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
        if let Some(spans) = extents
            && let Err(why) = crate::lock::check_spans(spans, len)
        {
            return Err(Refusal {
                code: "memlock",
                message: format!("the sparse archive extents are invalid: {why}"),
                numbers: vec![("archive".to_owned(), len)],
                advice: vec![],
            });
        }
        // the bytes that are resident and have to be locked
        let resident = extents.map_or(len, crate::lock::spans_bytes);
        let extent_bytes = extents.map(crate::lock::spans_bytes);
        let decision = plan_lock(mode, resident, facts.memlock, &facts.status);
        // Map a private READ-ONLY reopen of the descriptor, never the descriptor itself: a write-sealed memfd refuses a shared
        // mapping that could become writable (EPERM on kernels up to 5.15 when the description is read-write), and a read-only
        // description can never become writable, so the mapping is allowed everywhere and is immutable by construction.
        let readonly = {
            use std::os::fd::AsRawFd;
            std::fs::OpenOptions::new().read(true).open(format!("/proc/self/fd/{}", fd.as_raw_fd()))
        };
        let mapped = match &readonly {
            Ok(file) => {
                use std::os::fd::AsFd as _;
                crate::lock::FdMapping::map_readonly(file.as_fd(), usize::try_from(len).unwrap_or(usize::MAX))
            }
            Err(e) => Err(std::io::Error::new(e.kind(), format!("cannot reopen the descriptor read-only: {e}"))),
        };
        let mut mapping = match mapped {
            Ok(m) => m,
            Err(e) => {
                let report = LockReport {
                    mode,
                    decision,
                    outcome: LockOutcome::NotAttempted { why: format!("mmap of the archive failed: {e}") },
                    mapping_bytes: 0,
                    extent_bytes,
                    memlock_soft: facts.memlock.map(|m| m.0),
                    memlock_hard: facts.memlock.map(|m| m.1),
                    millis: self.inner.clock.since(started).as_secs_f64() * 1e3,
                };
                self.log(&format!("WARNING: cannot map the sealed KAR memfd for the residency guard: {e}"));
                if mode == LockMode::Require {
                    return Err(Refusal {
                        code: "memlock",
                        message: format!("mmap of the archive failed: {e}"),
                        numbers: vec![],
                        advice: vec![],
                    });
                }
                return Ok(report);
            }
        };
        let outcome = match &decision {
            LockDecision::Off => LockOutcome::NotAttempted { why: "LELEKA_MEMORY_LOCK=off".into() },
            LockDecision::Insufficient { need, soft, hard, advice } => {
                let why = format!(
                    "RLIMIT_MEMLOCK soft {} MiB / hard {} MiB cannot cover {} MiB",
                    soft >> 20,
                    if *hard == u64::MAX { "unlimited".into() } else { (hard >> 20).to_string() },
                    need >> 20
                );
                self.log(&format!(
                    "WARNING: the sealed KAR memfd ({}) stays swappable: {why}. To keep it resident: {}",
                    gib(resident),
                    advice.join(" | ")
                ));
                LockOutcome::NotAttempted { why }
            }
            LockDecision::Attempt { raise_soft_to } => {
                if let Some(to) = raise_soft_to
                    && let Err(e) = crate::lock::raise_memlock_soft(*to)
                {
                    self.log(&format!("WARNING: could not raise the soft RLIMIT_MEMLOCK to {} MiB: {e}", to >> 20));
                }
                let policy = self.policy();
                let swapped = self.mapping_swapped(&mapping).unwrap_or(0);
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
                match &outcome {
                    LockOutcome::Locked { bytes } => {
                        self.log(&format!("sealed KAR memfd locked in RAM: {} (mlock, never swapped)", gib(*bytes)))
                    }
                    LockOutcome::Partial { locked, why, .. } => self.log(&format!(
                        "WARNING: sealed KAR memfd lock stopped at {} of {}: {why}",
                        gib(*locked),
                        gib(len)
                    )),
                    LockOutcome::NotAttempted { why } => {
                        self.log(&format!("sealed KAR memfd lock not attempted: {why}"))
                    }
                }
                outcome
            }
        };
        let report = LockReport {
            mode,
            decision: decision.clone(),
            outcome: outcome.clone(),
            mapping_bytes: len,
            extent_bytes,
            memlock_soft: facts.memlock.map(|m| m.0),
            memlock_hard: facts.memlock.map(|m| m.1),
            millis: self.inner.clock.since(started).as_secs_f64() * 1e3,
        };
        if mode == LockMode::Require && !matches!(outcome, LockOutcome::Locked { .. }) {
            let (numbers, advice) = match &decision {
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
            return Err(Refusal {
                code: "memlock",
                message: format!(
                    "LELEKA_MEMORY_LOCK=require but the sealed KAR memfd could not be locked ({outcome:?})"
                ),
                numbers,
                advice,
            });
        }
        *lock(&self.inner.guarded) = Some(Guarded {
            mapping,
            report: report.clone(),
            extents: extents.map(<[_]>::to_vec),
            cursor: 0,
            last_swapped: 0,
            warned_swapped: 0,
            last_check: None,
            last: None,
        });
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
        if r.swapped_bytes >= 64 * MIB && r.swapped_bytes.abs_diff(g.warned_swapped) >= 64 * MIB {
            g.warned_swapped = r.swapped_bytes;
            self.log(&format!(
                "WARNING: {} MiB of the sealed KAR memfd are swapped out ({} of {} resident, locked {} MiB; smaps read {read_ms:.0} ms): PLE reads fault from swap until they are pulled back{}",
                r.swapped_bytes >> 20,
                gib(r.rss_bytes),
                gib(r.mapping_bytes),
                r.locked_bytes >> 20,
                if self.inner.cfg.heal { "; healing" } else { "" }
            ));
        } else if r.swapped_bytes < 64 * MIB {
            g.warned_swapped = 0;
        }
        if self.inner.cfg.heal && r.swapped_bytes >= 16 * MIB && self.level() == Level::Normal {
            let budget = self.inner.cfg.heal_bytes_per_tick.min(r.swapped_bytes.max(GIB));
            let ok =
                self.inner.src.facts().effective_available().is_some_and(|a| {
                    a.saturating_sub(budget.min(r.swapped_bytes)) >= policy.soft_floor + policy.reserve
                });
            if ok {
                let mut done = 0;
                match g.extents.clone() {
                    // a sparse archive: walk the concatenation of the extents, never a hole
                    Some(spans) => {
                        let total = crate::lock::spans_bytes(&spans);
                        while done < budget && done < total {
                            if g.cursor >= total {
                                g.cursor = 0;
                            }
                            let want = (256 * MIB).min(budget - done);
                            let Some((offset, piece)) = crate::lock::compact_piece(&spans, g.cursor, want) else {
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
                    }
                    None => {
                        let total = g.mapping.len();
                        while done < budget && done < total {
                            if g.cursor >= total {
                                g.cursor = 0;
                            }
                            let n = (256 * MIB).min(total - g.cursor).min(budget - done) / 4096 * 4096;
                            if n == 0 {
                                break;
                            }
                            if g.mapping.populate(g.cursor, n).is_err() {
                                break;
                            }
                            g.cursor += n;
                            done += n;
                        }
                    }
                }
                self.inner.counters.heal_bytes.fetch_add(done, Ordering::Relaxed);
                self.inner.counters.heal_runs.fetch_add(1, Ordering::Relaxed);
            }
        }
        r.swapped_bytes
    }

    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    pub fn residency_tick(&self) -> u64 {
        0
    }
}
