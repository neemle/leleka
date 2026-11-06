//! Moved out of the parent module by STRA-338: impl OriginalQsaPromptDevice (2).

#[allow(unused_imports)]
use super::project_phases::{ProjectArgs, Projection};
use super::*;

impl<'ctx> OriginalQsaPromptDevice<'ctx> {
    pub(super) fn project(
        &mut self,
        read: &OriginalDeviceGrRead<'_, '_, '_>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        weight: ffi::BufferHandle,
        kind: Option<QsaNativeKind>,
        n: usize,
        k: usize,
        x: ffi::BufferHandle,
        output: ffi::BufferHandle,
    ) -> Result<()> {
        let t = read.rows();
        let status = self.index.as_ref().ok_or(Error::ContextPoisoned)?.handle(10, 64)?;
        let scratch = self.scratch_span(n * k)?;
        let fast = crate::prefill_stage::fast_dequant();
        let job = Projection { kind, n, k, t, fast, weight, x, output, status, scratch };
        let with_low = self.packing == QsaNativePacking::HighAndLow && kind.is_none();
        let args = ProjectArgs::new(read, &job, with_low)?;
        self.run_projection(ws, &job, args)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn prepare<'lease, 'arena, 'loan>(
        &'lease mut self,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        p0: u32,
        pooled: &[f32],
        tail: &[f32],
        dead: &[f32],
        weights: OriginalQsaPromptWeights<'_, 'ctx>,
    ) -> Result<OriginalQsaDeviceSelection<'lease, 'arena, 'loan, 'ctx>> {
        let (t, p) = (read.rows(), p0 as usize);
        Self::check_prior(t, p, [pooled, tail, dead])?;
        let (w, gamma) = self.admit(&read, &weights, ws)?;
        self.project_prior(&read, ws, &weights.kinds, w)?;
        let (out, [raw, qfull, iq]) = self.index_spans(&read, t)?;
        let index = self.index.as_mut().ok_or(Error::ContextPoisoned)?;
        index.run_original_arena(p0, t as u32, pooled, tail, dead, raw, qfull, iq, gamma, out, ws, false)?;
        let state = index.final_state_original_arena(p, t, tail, raw)?;
        Ok(OriginalQsaDeviceSelection { owner: self, read, p0, state })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
