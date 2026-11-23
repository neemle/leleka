//! Prepare step of the Original QSA prompt device: projects the chunk rows with native weights, runs the prompt index
//! program after the prior image, and returns the pending selection that complete() later finishes.

use super::project_phases::{ProjectArgs, Projection};
use super::{
    ArenaRows, Error, IndexProgramSpans, NativeBatchWorkspace, OriginalDeviceGrRead, OriginalQsaDeviceSelection,
    OriginalQsaPromptDevice, OriginalQsaPromptWeights, ProjectionSpans, ProjectionWeight, QsaChunkPrior, QsaIndexPrior,
    QsaNativePacking, Result,
};

impl<'ctx> OriginalQsaPromptDevice<'ctx> {
    /// One native projection of the chunk rows of `read` through `weight` (dequantized to F16 first when quantized).
    pub(super) fn project(
        &mut self,
        read: &OriginalDeviceGrRead<'_, '_, '_>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        weight: ProjectionWeight,
        spans: ProjectionSpans,
    ) -> Result<()> {
        let ProjectionWeight { handle: weight, kind, output_width: n, input_width: k } = weight;
        let ProjectionSpans { input: x, output } = spans;
        let t = read.rows();
        let status = self.index.as_ref().ok_or(Error::ContextPoisoned)?.handle(10, 64)?;
        let scratch = self.scratch_span(n * k)?;
        let fast = crate::prefill_stage::fast_dequant();
        let job = Projection { kind, n, k, t, fast, weight, x, output, status, scratch };
        let with_low = self.packing == QsaNativePacking::HighAndLow && kind.is_none();
        let args = ProjectArgs::new(read, &job, with_low)?;
        self.run_projection(ws, &job, args)
    }
    /// Projects the chunk rows of `read`, runs the prompt index over them after the `prior` image and keeps the
    /// selection pending until it is completed.
    pub fn prepare<'lease, 'arena, 'loan>(
        &'lease mut self,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        prior: QsaChunkPrior<'_>,
        weights: OriginalQsaPromptWeights<'_, 'ctx>,
    ) -> Result<OriginalQsaDeviceSelection<'lease, 'arena, 'loan, 'ctx>> {
        let QsaChunkPrior { first_position: p0, image } = prior;
        let QsaIndexPrior { pooled, tail, dead } = image;
        let (t, p) = (read.rows(), p0 as usize);
        Self::check_prior(self.context.serving_geometry(), t, p, [pooled, tail, dead])?;
        let (w, gamma) = self.admit(&read, &weights, ws)?;
        self.project_prior(&read, ws, &weights.kinds, w)?;
        let (out, [raw, qfull, iq]) = self.index_spans(&read, t)?;
        let index = self.index.as_mut().ok_or(Error::ContextPoisoned)?;
        let rows =
            ArenaRows { first_position: p0, row_count: t as u32, raw_scores: raw, full_query: qfull, index_query: iq };
        index.run_original_arena(image, rows, IndexProgramSpans { norm_weights: gamma, outputs: out }, ws)?;
        let state = index.final_state_original_arena(p, t, tail, raw)?;
        Ok(OriginalQsaDeviceSelection { owner: self, read, p0, state })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
