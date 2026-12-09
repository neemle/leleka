//! Public face of the resident Original QSA prompt device: the pending resident selection (abort, complete with KV
//! append, attention, Qf gate and native Out projection), the Out weight overlap check, and device byte accounting.

use super::original_qsa_prompt_device::lap;
use super::{
    B, Context, Error, KernelArguments, NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead,
    OriginalQsaIndexBatch, OriginalQsaIndexCheckpoint, OriginalQsaMappedAppend, OriginalQsaMappedJournal,
    OriginalQsaMappedPrefix, OriginalQsaPromptDevice, OriginalQsaPromptWeights, OriginalQsaResidentAppendTarget,
    OriginalQsaResidentPromptDevice, OriginalQsaResidentSelection, ProjectionSpans, ProjectionWeight, QsaNativeKind,
    QsaNativePacking, QsaNativeWeight, QsaWidths, ResidentContinuation, Result, S, arena_span, combine, common, ffi,
    sizes,
};
use crate::ple_batch_ffi::LinearLaunch;
use crate::qsa_prompt_attention::OriginalQsaAttendedKv;
use leleka_context::geometry::QsaGeometry;

impl<'lease, 'index, 'weights, 'arena, 'loan, 'ctx>
    OriginalQsaResidentSelection<'lease, 'index, 'weights, 'arena, 'loan, 'ctx>
{
    pub fn abort(
        mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        kv: &mut OriginalQsaMappedJournal<'ctx>,
        prior: &OriginalQsaMappedPrefix,
    ) -> Result<()> {
        let index = match self.owner.index.as_mut() {
            Some(w) => self.batch.abort(ws, w).map(|_| ()),
            None => Err(Error::ContextPoisoned),
        };
        let mapped = kv.rollback(ws, prior);
        combine(index, mapped)
    }
    /// Full INT8 append, MMA/exp2 attention, literal strided Qf gate, native
    /// FP16 Out. Only actual completed source/causal runtime may publish state.
    pub fn complete(
        mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        mut target: OriginalQsaResidentAppendTarget<'_, 'ctx>,
        attention: &mut crate::qsa_prompt_attention::OriginalQsaResidentAttention<'ctx>,
        out: QsaNativeWeight<'_, 'ctx>,
    ) -> Result<(
        OriginalDeviceBlock<'arena, 'loan, 'ctx>,
        OriginalQsaIndexBatch<'index, 'weights, 'ctx>,
        OriginalQsaMappedAppend,
    )> {
        match self.complete_inner(ws, &mut target, attention, out) {
            Ok(appended) => Ok((self.read.from_completed_block(), self.batch, appended)),
            Err(primary) => {
                let kv_restore = target.kv.rollback(ws, target.prior);
                let index_restore = match self.owner.index.as_mut() {
                    Some(w) => self.batch.abort(ws, w).map(|_| ()),
                    None => Err(Error::ContextPoisoned),
                };
                combine(Err(primary), combine(kv_restore, index_restore))
            }
        }
    }
    pub(super) fn complete_inner(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        target: &mut OriginalQsaResidentAppendTarget<'_, 'ctx>,
        attention: &mut crate::qsa_prompt_attention::OriginalQsaResidentAttention<'ctx>,
        out: QsaNativeWeight<'_, 'ctx>,
    ) -> Result<OriginalQsaMappedAppend> {
        let QsaNativeWeight { buffer: out_weight, kind: out_kind } = out;
        let OriginalQsaResidentAppendTarget { kv, stage, prior } = target;
        self.validate(self.owner.context)?;
        let m = self.owner.widths();
        let bytes = QsaWidths::matrix_bytes(Some(out_kind), m.n, m.attended);
        let weight = self.owner.own(out_weight, bytes, 2)?;
        // Real Out owner admission again; no weight identity is inferred from
        // earlier role bytes or a caller range. Runtime rechecks binding role.
        ws.reject_alias(weight, bytes)?;
        self.reject_weight_overlap(weight, bytes)?;
        let mut mark = crate::command_profile::enabled().then(std::time::Instant::now);
        let appended = kv.append_resident_arena(ws, stage, prior, &self)?;
        lap(&mut mark, 11, "kv append");
        let attended = OriginalQsaAttendedKv { stage, kv, snapshot: appended.final_prefix() };
        attention.attend_resident_arena(ws, attended, &self)?;
        lap(&mut mark, 12, "attend");
        let half = self.run_gate(ws)?;
        lap(&mut mark, 13, "gate");
        self.project_out(ws, (weight, out_kind), half)?;
        lap(&mut mark, 14, "proj out");
        Ok(appended)
    }
    /// The native Out projection of the gated FP16 rows `half` into the block span.
    fn project_out(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        (handle, kind): (ffi::BufferHandle, QsaNativeKind),
        half: ffi::BufferHandle,
    ) -> Result<()> {
        let m = self.owner.widths();
        let block = common(&self.read, S::Block, m.n * 4)?;
        let weight = ProjectionWeight { handle, kind: Some(kind), output_width: m.n, input_width: m.attended };
        self.owner.project(&self.read, ws, weight, ProjectionSpans { input: half, output: block })
    }
    /// The Out weight must not overlap any buffer of the device or the chunk's working spans.
    fn reject_weight_overlap(&self, weight: ffi::BufferHandle, bytes: usize) -> Result<()> {
        let t = self.rows();
        for b in self
            .owner
            .index
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .buffers
            .iter()
            .flatten()
            .chain(self.owner.scratch.iter())
            .chain(self.owner.steps.iter())
        {
            if weight.overlaps(bytes, b.handle.ok_or(Error::ContextPoisoned)?, b.len()) {
                return Err(Error::OutputAliasesInput);
            }
        }
        let m = self.owner.widths();
        for (name, width) in [("attn", m.attended * 4), ("attn_h", m.attended * 2), ("Qf", m.q_full() * 4)] {
            if weight.overlaps(bytes, arena_span(&self.read, name, width)?, t * width) {
                return Err(Error::OutputAliasesInput);
            }
        }
        if weight.overlaps(bytes, common(&self.read, S::Block, m.n * 4)?, t * m.n * 4) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }
    /// The literal strided Qf gate; returns the FP16 half rows it wrote.
    fn run_gate(&mut self, ws: &mut NativeBatchWorkspace<'ctx>) -> Result<ffi::BufferHandle> {
        let t = self.rows();
        let m = self.owner.widths();
        let input = arena_span(&self.read, "attn", m.attended * 4)?;
        let qf = arena_span(&self.read, "Qf", m.q_full() * 4)?;
        let half = arena_span(&self.read, "attn_h", m.attended * 2)?;
        let args = KernelArguments::new(vec![B::Address(input), B::Address(qf), B::Address(half), B::I64(t as i64)]);
        self.launch_gate(ws, args)?;
        Ok(half)
    }
    fn launch_gate(&mut self, ws: &mut NativeBatchWorkspace<'ctx>, mut args: KernelArguments) -> Result<()> {
        let context = self.owner.context;
        let blas = ws.blas()?;
        let guard = context.enter().map_err(|e| {
            context.poison();
            context.retain_driver();
            e
        })?;
        let blocks = (self.rows() * self.owner.widths().attended).div_ceil(256) as u32;
        let op = self.owner.gate.as_ref().ok_or(Error::ContextPoisoned)?.launch(
            0,
            LinearLaunch::new(blocks, 256, blas.stream()),
            &mut args,
        );
        let sync = blas.synchronize();
        let pop = guard.finish();
        self.settle_gate(ws, (op, sync, pop), args)
    }
    /// Poison the context when the gate, its synchronisation or the context pop failed; the arguments are leaked then
    /// when the device may still read them.
    fn settle_gate(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        (op, sync, pop): (Result<()>, Result<()>, Result<()>),
        args: KernelArguments,
    ) -> Result<()> {
        if op.is_err() || sync.is_err() || pop.is_err() {
            self.owner.failed = true;
            self.owner.context.poison();
            self.owner.context.retain_driver()
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget(args)
        }
        let result = combine(combine(op, sync), pop);
        if result.is_err() {
            ws.mark_failed();
        }
        result
    }
}
impl<'ctx> Context<'ctx> {
    pub fn original_qsa_resident_prompt_device(
        &'ctx self,
        capacity: usize,
        packing: QsaNativePacking,
    ) -> Result<OriginalQsaResidentPromptDevice<'ctx>> {
        Ok(OriginalQsaResidentPromptDevice { inner: OriginalQsaPromptDevice::new_resident(self, capacity, packing)? })
    }
}
impl<'ctx> OriginalQsaResidentPromptDevice<'ctx> {
    pub fn device_bytes(geometry: QsaGeometry, capacity: usize) -> Result<usize> {
        OriginalQsaPromptDevice::device_bytes(geometry, capacity)?
            .checked_sub({
                let z = sizes(geometry);
                z[0] + z[1] + z[2] + z[3]
            })
            .and_then(|n| n.checked_add(16))
            .ok_or(Error::BudgetExceeded)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.inner.allocated_bytes()
    }
    pub fn is_failed(&self) -> bool {
        self.inner.is_failed()
    }
    /// Projects the chunk rows of `read` and runs the resident index program over them from `from`.
    pub fn prepare<'lease, 'index, 'weights, 'arena, 'loan>(
        &'lease mut self,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        from: ResidentContinuation<'index, '_, 'ctx>,
        weights: OriginalQsaPromptWeights<'weights, 'ctx>,
    ) -> Result<OriginalQsaResidentSelection<'lease, 'index, 'weights, 'arena, 'loan, 'ctx>> {
        self.inner.prepare_resident(read, ws, from, weights)
    }
    pub fn commit_prefix<'index, 'weights>(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        batch: &mut OriginalQsaIndexBatch<'index, 'weights, 'ctx>,
        accepted: usize,
    ) -> Result<OriginalQsaIndexCheckpoint<'ctx>> {
        if self.inner.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        batch.commit_prefix(ws, self.inner.index.as_mut().ok_or(Error::ContextPoisoned)?, accepted)
    }
    pub fn close(self) -> Result<()> {
        self.inner.close()
    }
}
