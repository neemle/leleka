//! Moved out of the parent module by STRA-338: impl OriginalPromptDevice (2).

#[allow(unused_imports)]
use super::*;



impl<'ctx> OriginalPromptDevice<'ctx> {
    /// `initialize` over the rows in place: each row's 10240 residual-stream values and 2560 PLE embedding
    /// values, in row order. The same finite refusal and the same device bytes, staged in one pass per buffer
    /// instead of a caller concatenation, a finite scan and a byte conversion.
    pub fn initialize_rows<'arena, 'loan>(
        &mut self,
        lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        rows: &[(&[f32], &[f32])],
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        self.validate(&lease, workspace)?;
        let t = lease.rows();
        if rows.len() != t || rows.iter().any(|(s, e)| s.len() != 10240 || e.len() != 2560) {
            return Err(Error::InvalidQwenShape);
        }
        let mut s = Vec::new();
        s.try_reserve_exact(t * 10240 * 4).map_err(|_| Error::HostAllocation)?;
        let mut e = Vec::new();
        e.try_reserve_exact(t * 2560 * 4).map_err(|_| Error::HostAllocation)?;
        let mut finite = true;
        for (streams, embedding) in rows {
            for x in streams.iter() {
                finite &= x.is_finite();
                s.extend_from_slice(&x.to_le_bytes());
            }
            for x in embedding.iter() {
                finite &= x.is_finite();
                e.extend_from_slice(&x.to_le_bytes());
            }
        }
        if !finite {
            return Err(Error::NonFiniteMmqOutput("Original prompt input"));
        }
        self.upload_initial(lease, workspace, s, e)
    }
    pub(in super::super) fn upload_initial<'arena, 'loan>(
        &mut self,
        mut lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        s: Vec<u8>,
        e: Vec<u8>,
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        let rh = Self::span(&lease, S::R, 40960)?;
        let eh = Self::span(&lease, S::PleEmbedding, 10240)?;
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(err) => {
                lease.mark_failed();
                workspace.mark_failed();
                self.context.retain_driver();
                return Err(err);
            }
        };
        let op = self
            .context
            .driver
            .api
            .copy_from(rh, &s)
            .and_then(|()| self.context.driver.api.copy_from(eh, &e));
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if op.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            lease.mark_failed();
            workspace.mark_failed()
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((s, e));
            self.context.retain_driver()
        }
        combine(combine(op, sync), pop)?;
        Ok(OriginalDeviceResidual { lease })
    }
    // Own every actual ABI argument until the vendor stream and readback drain.
    pub(in super::super) fn run(
        &mut self,
        lease: &mut OriginalPromptRows<'_, '_, '_>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        mut commands: Vec<C>,
        t: usize,
        stride: usize,
        order: &[usize],
        labels: &[&'static str],
    ) -> Result<()> {
        let status = self.status()?;
        let zero = bytes(t * stride * 4)?;
        let mut readback = bytes(t * stride * 4)?;
        let blas = workspace.blas()?;
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(e) => {
                self.failed = true;
                lease.mark_failed();
                self.context.retain_driver();
                return Err(e);
            }
        };
        // LELEKA_PREFILL_DEFER_GUARDS (experimental, deferred_status.rs): the status words are zeroed and read back on the stream and
        // looked at later (ring full, or before results leave the device); PLE (stride 10) and the profiling mode stay immediate.
        let defer = crate::deferred_status::enabled() && stride != 10 && !crate::command_profile::enabled();
        let status_bytes = t * stride * 4;
        let mut op = if defer {
            crate::deferred_status::begin(self.context, status, status_bytes, blas.stream(), self.capacity * 40)
        } else {
            self.context.driver.api.copy_from(status, &zero)
        };
        if op.is_ok() && !defer {
            op = self.context.driver.api.synchronize()
        }
        // LELEKA_PREFILL_PROFILE_SYNC: each command drained on its own and charged to (tag, position)
        let timed = crate::command_profile::enabled();
        for (position, cmd) in commands.iter_mut().enumerate() {
            if op.is_err() {
                break;
            }
            let started = std::time::Instant::now();
            let mut label = "gemm";
            op = match cmd {
                C::Kernel {
                    family,
                    index,
                    grid,
                    block,
                    args,
                } => {
                    let module = match family {
                        0 => self.pack.as_ref(),
                        1 => self.ple.as_ref(),
                        3 => self.stage.as_ref(),
                        _ => self.gr.as_ref(),
                    }
                    .ok_or(Error::ContextPoisoned)?;
                    if timed {
                        let entries = match family {
                            1 => PLE_ENTRIES,
                            3 => crate::prefill_stage::ENTRIES,
                            _ => GR_ENTRIES,
                        };
                        label = entries.get(*index).and_then(|e| e.to_str().ok()).unwrap_or("kernel");
                    }
                    module.launch(*index, *grid, *block, blas.stream(), args)
                }
                C::Gemm {
                    input,
                    weight,
                    output,
                    t,
                    n,
                    k,
                    alpha,
                    beta,
                } => blas.gemm_bf16(*input, *weight, *output, *t, *n, *k, alpha, beta),
            };
            if timed && op.is_ok() {
                op = blas.synchronize();
                crate::command_profile::add(self.profile_tag, position + 1, label, started.elapsed());
            }
        }
        if defer {
            // no host wait: the words and the cross-stream ordering are queued on the stream (deferred_status.rs)
            let queued = if op.is_ok() {
                crate::deferred_status::finish(self.context, status, status_bytes, blas.stream(), stride, order, labels)
            } else {
                op
            };
            let pop = guard.finish();
            if queued.is_err() || pop.is_err() {
                self.failed = true;
                lease.mark_failed();
                workspace.mark_failed();
                std::mem::forget((commands, zero, readback));
                self.context.retain_driver();
                return combine(queued, pop);
            }
            // cuLaunchKernel copies its parameter values at the call and cuBLAS (host pointer mode) reads alpha/beta at the
            // call, so the argument vectors need not outlive the enqueue (the immediate path keeps them until its drain
            // as a conservative audit rule; the failure path above still leaks them)
            drop(commands);
            return Ok(());
        }
        let sync = blas.synchronize();
        if op.is_ok() && sync.is_ok() {
            op = self.context.driver.api.copy_to(status, &mut readback)
        }
        let all = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if op.is_err() || sync.is_err() || all.is_err() || pop.is_err() {
            self.failed = true;
            lease.mark_failed();
            workspace.mark_failed()
        }
        if sync.is_err() || all.is_err() || pop.is_err() {
            std::mem::forget((commands, zero, readback));
            self.context.retain_driver();
            return combine(combine(combine(op, sync), all), pop);
        }
        combine(combine(combine(op, sync), all), pop)?;
        // Unknown status is never a usable finite product, including a later word after an earlier numerical flag. All actual
        // kernels write 0/1. The evaluation is shared with the deferred path (deferred_status::evaluate).
        if let Err(e) = crate::deferred_status::evaluate(&readback, stride, order, labels) {
            if matches!(e, Error::InvalidDriverValue(_)) {
                self.failed = true;
                lease.mark_failed();
                self.context.retain_driver();
            }
            return Err(e);
        }
        Ok(())
    }
}
