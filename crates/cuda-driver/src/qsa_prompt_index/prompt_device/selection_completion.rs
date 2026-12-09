//! The pending selection of the Original QSA prompt device and its completion (INT8 KV append, attention, gate and
//! native Out projection), plus the Drop of the device.

use super::{
    CAP, CompletedQsaKvAppend, Context, Error, NativeBatchWorkspace, OriginalDeviceBlock, OriginalQsaDeviceSelection,
    OriginalQsaPromptDevice, QsaAttendedKv, QsaKvAppendTarget, QsaNativeWeight, QsaPromptAttention,
    QsaPromptIndexState, QsaWidths, Result, arena_span, ffi,
};

impl<'ctx> OriginalQsaPromptDevice<'ctx> {
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.close_resources()
    }
}
impl Drop for OriginalQsaPromptDevice<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl<'lease, 'arena, 'loan, 'ctx> OriginalQsaDeviceSelection<'lease, 'arena, 'loan, 'ctx> {
    pub fn rows(&self) -> usize {
        self.read.rows()
    }
    pub fn first_position(&self) -> usize {
        self.p0 as usize
    }
    pub fn final_index(&self) -> &QsaPromptIndexState {
        &self.state
    }
    pub(super) fn validate(&self, c: &Context<'_>) -> Result<()> {
        if self.owner.is_failed() || self.read.lease().is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if !self.read.context_matches(c) || !std::ptr::eq(self.owner.context, c) {
            return Err(Error::ContextMismatch);
        }
        Ok(())
    }
    pub(crate) fn kv_spans(&self, c: &Context<'_>) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        self.validate(c)?;
        let kv = self.owner.widths().kv * 4;
        Ok((arena_span(&self.read, "Kc", kv)?, arena_span(&self.read, "Vc", kv)?))
    }
    pub(crate) fn attention_spans(
        &self,
        c: &Context<'_>,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle)> {
        self.validate(c)?;
        let b = self.owner.steps.as_ref().ok_or(Error::ContextPoisoned)?;
        let attended = self.owner.widths().attended * 4;
        Ok((
            arena_span(&self.read, "q", attended)?,
            arena_span(&self.read, "sel_ids", CAP * 4)?,
            b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.len(), 0, self.rows() * 16)?,
            arena_span(&self.read, "attn", attended)?,
        ))
    }
    /// Full INT8 append, MMA/exp2 attention, literal strided Qf gate, native
    /// FP16 Out. Only actual completed source/causal runtime may publish state.
    pub fn complete(
        mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        target: QsaKvAppendTarget<'_, 'ctx>,
        attention: &mut QsaPromptAttention<'ctx>,
        out: QsaNativeWeight<'_, 'ctx>,
    ) -> Result<(OriginalDeviceBlock<'arena, 'loan, 'ctx>, QsaPromptIndexState, CompletedQsaKvAppend)> {
        let QsaKvAppendTarget { kv, stage, prior } = target;
        let QsaNativeWeight { buffer: out_weight, kind: out_kind } = out;
        self.validate(self.owner.context)?;
        let t = self.rows();
        let widths = self.owner.widths();
        let bytes = QsaWidths::matrix_bytes(Some(out_kind), widths.n, widths.attended);
        let weight = self.owner.own(out_weight, bytes, 2)?;
        // Real Out owner admission again; no weight identity is inferred from
        // earlier role bytes or a caller range. Runtime rechecks binding role.
        ws.reject_alias(weight, bytes)?;
        self.check_out_weight_clear(weight, bytes)?;
        let appended = kv.append_original_arena(ws, stage, prior, &self)?;
        let attended = QsaAttendedKv { stage, kv, snapshot: appended.final_snapshot() };
        attention.attend_original_arena(ws, attended, &self)?;
        let half = self.owner.run_gate(ws, t, &self.read)?;
        self.project_out(ws, weight, (out_kind, half))?;
        Ok((self.read.from_completed_block(), self.state, appended))
    }
}
