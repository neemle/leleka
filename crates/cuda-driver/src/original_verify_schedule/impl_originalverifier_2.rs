//! Moved out of the parent module by STRA-338: impl OriginalVerifier (2).

#[allow(unused_imports)]
use super::*;

impl<'ctx, R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>> OriginalVerifier<'ctx, R> {
    /// Cached real all-T graph; CPU/GPU split and mapped flag rings match Original.
    /// Callback must finish actual expert/source work before returning. An error
    /// releases every wait and drains both streams before preserving that primary.
    pub fn run(
        &mut self,
        tokens: &[i32],
        position: usize,
        ple: Option<&[f32]>,
        sampling: NativeHeadSampling<'_, 'ctx>,
        mut pool: impl FnMut(
            OriginalVerifyCpuRows<'_>,
            &mut OriginalVerifyCpuSink<'_, 'ctx>,
            &mut OriginalGpuStream<'ctx>,
        ) -> Result<()>,
    ) -> Result<OriginalVerifyWindowResult> {
        // #267: a released verifier (a window the GPU never finished) refuses every later window.
        if self.released || self.registration.as_ref().is_some_and(diag::Registration::is_released) {
            return Err(Error::InvalidDriverValue(
                "Verifier released: an earlier window never finished on the GPU (#267)",
            ));
        }
        if self.failed || self.active || self.window_ready || self.commit.is_none() {
            return Err(Error::InvalidQwenShape);
        }
        if sampling.position != position as u64 {
            return Err(Error::InvalidQwenShape);
        }
        let t = tokens.len();
        if !(1..=self.bank()?.geometry().max_t).contains(&t) || self.window[t - 1].is_none() {
            return Err(Error::InvalidQwenShape);
        }
        let wants_ple = self.window[t - 1].as_ref().ok_or(Error::InvalidQwenShape)?.verifier_uses_ple()?;
        if wants_ple != ple.is_some() {
            return Err(Error::InvalidQwenShape);
        }
        // The preceding asynchronous commit has the same compute stream. Its actual
        // mapped records are overwritten only after that completed receipt/window.
        let span_wait = crate::host_profile::span("drv.run_wait_commit");
        self.wait_commit()?;
        drop(span_wait);
        let span_stage = crate::host_profile::span("drv.stage");
        let generation = self.bank.as_mut().ok_or(Error::ContextPoisoned)?.stage(tokens, position)?;
        if let Some(ple) = ple {
            self.bank.as_mut().ok_or(Error::ContextPoisoned)?.stage_ple(ple)?
        }
        drop(span_stage);
        let span_begin = crate::host_profile::span("drv.begin_window");
        self.window[t - 1].as_ref().ok_or(Error::ContextPoisoned)?.verifier_begin_window(self.bank()?)?;
        drop(span_begin);
        self.active = true;
        if let Some(r) = &self.registration {
            r.begin_window(t, position as u64)
        }
        let operation = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<NativeHeadSelection> {
            let span_launch = crate::host_profile::span("drv.launch");
            self.window[t - 1]
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .enqueue(self.compute.as_ref().ok_or(Error::ContextPoisoned)?)?;
            let _ = self.compute.as_ref().ok_or(Error::ContextPoisoned)?.query()?;
            drop(span_launch);
            let groups = self.groups[t - 1];
            for k in 0..window_plan::window_rings(groups) {
                let layer = k / groups;
                let group = k % groups;
                let want = window_plan::ring(layer, groups, group);
                let start = Instant::now();
                let mut last_flush = start;
                let mut spins = 0u32;
                if let Some(r) = &self.registration {
                    r.layer_step(want)
                }
                let span_bell = crate::host_profile::span("drv.doorbell_wait");
                loop {
                    if self.bank()?.doorbell_sequence()? >= want {
                        break;
                    }
                    std::hint::spin_loop();
                    spins = spins.wrapping_add(1);
                    if spins & 1023 != 0 {
                        continue;
                    }
                    let now = Instant::now();
                    if self.registration.as_ref().is_some_and(diag::Registration::is_released) {
                        return Err(Error::InvalidDriverValue(
                            "Verifier window released while waiting for a layer (#267)",
                        ));
                    }
                    if now.duration_since(last_flush) > Duration::from_micros(2000) {
                        last_flush = now;
                        let q = self.compute.as_ref().ok_or(Error::ContextPoisoned)?.query()?;
                        if q && self.bank()?.doorbell_sequence()? < want {
                            return Err(Error::InvalidDriverValue("Verifier layer never rang"));
                        }
                    }
                    if now.duration_since(start) > Duration::from_secs(20) {
                        return Err(Error::InvalidDriverValue("Verifier layer doorbell timeout"));
                    }
                }
                drop(span_bell);
                let (begin, end) = window_plan::group_rows(t, groups, group);
                let rows = end - begin;
                let g = self.bank()?.geometry();
                let physical = self.bank()?.physical.clone();
                let x = physical.mapped[6].try_borrow().map_err(|_| Error::InvalidQwenShape)?;
                let ids = physical.mapped[7].try_borrow().map_err(|_| Error::InvalidQwenShape)?;
                let w = physical.mapped[8].try_borrow().map_err(|_| Error::InvalidQwenShape)?;
                MappedAllocation::with_cpu_rows(
                    x.as_ref().ok_or(Error::ContextPoisoned)?,
                    ids.as_ref().ok_or(Error::ContextPoisoned)?,
                    w.as_ref().ok_or(Error::ContextPoisoned)?,
                    begin,
                    rows,
                    g.n,
                    g.k,
                    |activation, ids, route_weights| {
                        pool(
                            OriginalVerifyCpuRows { layer, group, first_row: begin, activation, ids, route_weights },
                            &mut OriginalVerifyCpuSink {
                                bank: self.bank.as_mut().ok_or(Error::ContextPoisoned)?,
                                first: begin,
                                rows,
                                layer,
                                group,
                                groups,
                                ring: want,
                            },
                            self.copy.as_mut().ok_or(Error::ContextPoisoned)?,
                        )
                    },
                )?;
                drop((x, ids, w));
                // A pool with no GPU plan publishes the literal empty plan; actual DMA
                // producers publish A and raise B only from completed host callbacks.
                let span_flag = crate::host_profile::span("drv.group_publish");
                let flag = self.bank()?.physical.mapped[11]
                    .try_borrow()
                    .map_err(|_| Error::InvalidQwenShape)?
                    .as_ref()
                    .ok_or(Error::ContextPoisoned)?
                    .read_u32(0)?;
                if flag != want {
                    self.bank.as_mut().ok_or(Error::ContextPoisoned)?.publish_empty_plan(group, want)?
                }
                let stalled = self.test_stall > 0
                    && self.windows + 1 == self.test_stall
                    && k + 1 == window_plan::window_rings(groups);
                if !stalled {
                    self.bank.as_mut().ok_or(Error::ContextPoisoned)?.physical.mapped[10]
                        .try_borrow_mut()
                        .map_err(|_| Error::InvalidQwenShape)?
                        .as_mut()
                        .ok_or(Error::ContextPoisoned)?
                        .publish_u32(0, want)?;
                }
                drop(span_flag);
            }
            // Original order: compute fence, then copy-stream fence (no late flag B),
            // then request sampling with Philox counter tied to actual position.
            let span_sync = crate::host_profile::span("drv.sync_compute");
            let receipt = self.compute.as_ref().ok_or(Error::ContextPoisoned)?.synchronize_with_receipt()?;
            drop(span_sync);
            let span_copy = crate::host_profile::span("drv.sync_copy");
            self.copy.as_ref().ok_or(Error::ContextPoisoned)?.synchronize()?;
            drop(span_copy);
            // Every PCIe copy of the window has landed: the registered sources it read may go.
            self.bank.as_mut().ok_or(Error::ContextPoisoned)?.release_pcie_sources();
            // The window's GPU stage stamps (single-group windows only, as in Original).
            if groups == 1 && self.bank()?.profile_enabled() {
                let stamps = self.bank()?.read_profile()?;
                self.profile.add_window(&stamps, 48, |l| l % 4 == 3);
            }
            let _span_head = crate::host_profile::span("drv.head");
            self.window[t - 1].as_mut().ok_or(Error::ContextPoisoned)?.verifier_head_after_drain(
                self.compute.as_mut().ok_or(Error::ContextPoisoned)?,
                &receipt,
                sampling,
            )
        }));
        if let Some(r) = &self.registration {
            r.end_window()
        }
        match operation {
            Ok(Ok(selection)) => {
                if selection.ids().len() != t
                    || selection.position() != position as u64
                    || selection.vocabulary() != self.bank()?.geometry().vocabulary
                {
                    self.failed = true;
                    return combine(Err(Error::InvalidQwenShape), self.abort_gpu_waits());
                }
                self.completed_ids[..t].copy_from_slice(selection.ids());
                self.active = false;
                self.window_ready = true;
                self.completed_generation = Some(generation);
                self.windows = self.windows.checked_add(1).ok_or(Error::InvalidSize)?;
                Ok(OriginalVerifyWindowResult { selection, generation, first_position: position, rows: t })
            }
            Ok(Err(primary)) => {
                self.failed = true;
                let cleanup = self.abort_gpu_waits();
                combine(Err(primary), cleanup)
            }
            Err(panic) => {
                self.failed = true;
                let _ = self.abort_gpu_waits();
                std::panic::resume_unwind(panic)
            }
        }
    }
    /// n_keep is meaningful only after the actual preceding window completes.
    /// Root prepares all genuine accepted-prefix publication permits AFTER this
    /// commit completion; this controller does not forge session capabilities.
    pub fn commit(&mut self, n_keep: usize, async_commit: bool) -> Result<()> {
        if self.failed || self.active || !self.window_ready {
            return Err(Error::InvalidQwenShape);
        }
        let span_commit = crate::host_profile::span("drv.commit_enqueue");
        self.bank.as_mut().ok_or(Error::ContextPoisoned)?.stage_commit(n_keep)?;
        let operation = (|| {
            self.commit
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .enqueue(self.compute.as_ref().ok_or(Error::ContextPoisoned)?)?;
            self.window_ready = false;
            let forced = commit_sync_forced();
            if async_commit && !forced {
                self.event
                    .as_mut()
                    .ok_or(Error::ContextPoisoned)?
                    .record(self.compute.as_ref().ok_or(Error::ContextPoisoned)?)?;
                self.commit_pending = true;
                Ok(())
            } else {
                let receipt = self.compute.as_ref().ok_or(Error::ContextPoisoned)?.synchronize_with_receipt()?;
                self.commit.as_mut().ok_or(Error::ContextPoisoned)?.resources_after_stream_drain(&receipt)?;
                self.commit.as_ref().ok_or(Error::ContextPoisoned)?.verifier_complete_commit(self.bank()?)?;
                self.commits = self.commits.checked_add(1).ok_or(Error::InvalidSize)?;
                Ok(())
            }
        })();
        drop(span_commit);
        if let Err(primary) = operation {
            self.failed = true;
            return combine(Err(primary), self.abort_gpu_waits());
        }
        Ok(())
    }
}
