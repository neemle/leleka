//! claude/verify-gdn-fused-kernels: the journal side of the fused GDN launch and of the unrolled a/b kernel
//! (`original_verify_window_gdn_fused.rs`, `sm120_gdn_fused.cu`). The operand spans are the ones
//! `capture_layer_stage` binds for the three Original kernels.

use super::super::gdn_fused::{AbUnrolledStep, FusedGdnBuffers, FusedGdnStep, GateSource, GdnGateOperands, RowSpan};
use super::verify_gdn_journal_commit::StageOperands;
use super::{EPS, Error, OriginalCapture, OriginalGraphResources, OriginalVerifyGdnJournal, Result, admit};

impl<'ctx> OriginalVerifyGdnJournal<'ctx> {
    /// One launch for the conv, the gates (computed inside unless `gates` says they are joined) and the recurrence of
    /// layer `layer` over `rows`. Writes `h`, `gate`, `beta` and `y` of those rows exactly as the three kernels do.
    pub(crate) fn capture_fused_recurrence(
        &self,
        capture: &mut OriginalCapture<'_, 'ctx>,
        layer: usize,
        rows: std::ops::Range<usize>,
        gates: GateSource,
    ) -> Result<()> {
        self.validate_context(self.physical.context)?;
        let op = self.stage_operands(layer, rows.start, rows.end)?;
        let gate_operands = match gates {
            GateSource::InKernel => self.gate_operands(&op)?,
            GateSource::Joined => GdnGateOperands::JOINED,
        };
        let step = FusedGdnStep {
            buffers: self.fused_buffers(&op)?,
            gates: gate_operands,
            rows: RowSpan { begin: op.begin, end: op.end },
            eps: EPS,
        };
        self.submit_launches(capture, vec![step.launch()?])
    }

    /// The alpha/beta gates of layer `layer` over `rows` by the unrolled kernel of `LELEKA_SM120_GDN_AB_UNROLL`.
    pub(crate) fn capture_ab_unrolled(
        &self,
        capture: &mut OriginalCapture<'_, 'ctx>,
        layer: usize,
        rows: std::ops::Range<usize>,
    ) -> Result<()> {
        self.validate_context(self.physical.context)?;
        let op = self.stage_operands(layer, rows.start, rows.end)?;
        let first_row = (op.begin * self.shape().value_heads * 4) as u64;
        let step = AbUnrolledStep {
            gates: self.gate_operands(&op)?,
            gate: op.gate + first_row,
            beta: op.beta + first_row,
            rows: op.end - op.begin,
        };
        self.submit_launches(capture, vec![step.launch()?])
    }

    /// The buffers the three Original kernels share, by their arena spans and weights.
    fn fused_buffers(&self, op: &StageOperands) -> Result<FusedGdnBuffers> {
        let (g, c, w) = (self.physical.layout.geometry, self.physical.context, &self.weights[op.layer]);
        Ok(FusedGdnBuffers {
            state: self.canonical.span(op.layer, false)?,
            hist: self.canonical.span(op.layer, true)?,
            qkv: op.qkv,
            conv_w: admit(c, &w.conv, g.channels * 4 * 4)?,
            h: op.h,
            gate: op.gate,
            beta: op.beta,
            z: self.physical.span("z", 0, g.max_t * g.value_heads * 128 * 4)?,
            gamma: admit(c, &w.norm, 128 * 4)?,
            y: self.physical.span("y", 0, g.max_t * g.value_heads * 128 * 4)?,
        })
    }

    /// The a/b projection operands: the mixed rows of the stage and the layer's alpha/beta weights.
    fn gate_operands(&self, op: &StageOperands) -> Result<GdnGateOperands> {
        let (g, c, w) = (self.physical.layout.geometry, self.physical.context, &self.weights[op.layer]);
        let n = op.end - op.begin;
        let compiled = leleka_model_profile::FLASH_NEXT.geometry.dims();
        if g.n != compiled.n || g.value_heads != compiled.value_heads {
            // the sealed a/b kernels are compiled for the Flash-Next widths
            return Err(Error::InvalidQwenShape);
        }
        Ok(GdnGateOperands {
            x: self.physical.span("mixed", op.begin * g.n * 4, n * g.n * 4)?,
            alpha_w: admit(c, &w.alpha, g.value_heads * g.n * 2)?,
            beta_w: admit(c, &w.beta, g.value_heads * g.n * 2)?,
            dt: admit(c, &w.dt, g.value_heads * 4)?,
            a: admit(c, &w.a, g.value_heads * 4)?,
        })
    }
}
