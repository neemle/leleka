//! Uploads the initial prompt rows (residual-stream and PLE embedding values) to the device in one staged pass,
//! and the shared run helper that executes a phase command list under finite guards and settles the result.

use super::run_phases::RunBuffers;
use super::{
    C, Error, NativeBatchWorkspace, OriginalDeviceResidual, OriginalPromptDevice, OriginalPromptRows, PhaseGuards,
    Result, S, combine,
};

impl<'ctx> OriginalPromptDevice<'ctx> {
    /// `initialize` over the rows in place: each row's residual-stream values (hc * n) and PLE embedding values (n),
    /// in row order. The same finite refusal and the same device bytes, staged in one pass per buffer
    /// instead of a caller concatenation, a finite scan and a byte conversion.
    pub fn initialize_rows<'arena, 'loan>(
        &mut self,
        lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        rows: &[(&[f32], &[f32])],
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        self.validate(&lease, workspace)?;
        let t = lease.rows();
        let dims = self.dims();
        if rows.len() != t || rows.iter().any(|(s, e)| s.len() != dims.hc_width() || e.len() != dims.n) {
            return Err(Error::InvalidQwenShape);
        }
        let (s, e) = stage_rows(rows, (dims.hc_width(), dims.n))?;
        self.upload_initial(lease, workspace, s, e)
    }
    pub(in super::super) fn upload_initial<'arena, 'loan>(
        &mut self,
        mut lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        s: Vec<u8>,
        e: Vec<u8>,
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        let dims = self.dims();
        let rh = Self::span(&lease, S::R, dims.hc_width() * 4)?;
        let eh = Self::span(&lease, S::PleEmbedding, dims.n * 4)?;
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(err) => {
                lease.mark_failed();
                workspace.mark_failed();
                self.context.retain_driver();
                return Err(err);
            }
        };
        let op = self.context.driver.api.copy_from(rh, &s).and_then(|()| self.context.driver.api.copy_from(eh, &e));
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        self.settle_upload(&mut lease, workspace, [op, sync, pop], (s, e))?;
        Ok(OriginalDeviceResidual { lease })
    }
    fn settle_upload(
        &mut self,
        lease: &mut OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        [op, sync, pop]: [Result<()>; 3],
        staged: (Vec<u8>, Vec<u8>),
    ) -> Result<()> {
        if op.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            lease.mark_failed();
            workspace.mark_failed()
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget(staged);
            self.context.retain_driver()
        }
        combine(combine(op, sync), pop)
    }
    // Own every actual ABI argument until the vendor stream and readback drain.
    pub(in super::super) fn run(
        &mut self,
        lease: &mut OriginalPromptRows<'_, '_, '_>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        commands: Vec<C>,
        guards: PhaseGuards<'_>,
    ) -> Result<()> {
        let PhaseGuards { rows: t, stride, order, labels } = guards;
        let status = super::super::traced("run status", self.status())?;
        let mut buffers = super::super::traced("run buffers", RunBuffers::new(commands, t * stride * 4))?;
        let blas = super::super::traced("run blas", workspace.blas())?;
        let guard = super::super::traced("run enter", self.enter_for_run(lease))?;
        // LELEKA_PREFILL_DEFER_GUARDS (experimental, deferred_status.rs): the status words are zeroed and read back on
        // the stream and looked at later (ring full, or before results leave the device); PLE (stride 10) and the
        // profiling mode stay immediate.
        let defer = crate::deferred_status::enabled() && stride != 10 && !crate::command_profile::enabled();
        let spec = (status, t * stride * 4, stride);
        let op = self.begin_status(blas, spec, defer, &buffers.zero);
        let launched = self.launch_commands(blas, &mut buffers.commands, op);
        let op = super::super::traced("run launch", launched)?;
        let parts = ((lease, workspace), (guard, op, buffers), (spec, order, labels));
        let finished = if defer {
            self.finish_deferred(parts.0, parts.1, parts.2)
        } else {
            self.finish_immediate(parts.0, parts.1, parts.2)
        };
        super::super::traced("run finish", finished)
    }
}

/// Each row's stream values (`widths.0`) and PLE embedding values (`widths.1`) as little-endian bytes, finite-checked
/// in one pass.
fn stage_rows(rows: &[(&[f32], &[f32])], widths: (usize, usize)) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut s = Vec::new();
    s.try_reserve_exact(rows.len() * widths.0 * 4).map_err(|_| Error::HostAllocation)?;
    let mut e = Vec::new();
    e.try_reserve_exact(rows.len() * widths.1 * 4).map_err(|_| Error::HostAllocation)?;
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
    Ok((s, e))
}
