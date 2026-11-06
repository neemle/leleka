//! Moved out of the parent module by STRA-338: impl OriginalQsaResidentSelection, impl Context, impl OriginalQsaResidentPromptDevice.

#[allow(unused_imports)]
use super::*;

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
    #[allow(clippy::too_many_arguments)]
    pub fn complete(
        mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        kv: &mut OriginalQsaMappedJournal<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        prior: &OriginalQsaMappedPrefix,
        attention: &mut crate::qsa_prompt_attention::OriginalQsaResidentAttention<'ctx>,
        out_weight: &DeviceBuffer<'ctx>,
        out_kind: QsaNativeKind,
    ) -> Result<(
        OriginalDeviceBlock<'arena, 'loan, 'ctx>,
        OriginalQsaIndexBatch<'index, 'weights, 'ctx>,
        OriginalQsaMappedAppend,
    )> {
        match self.complete_inner(ws, kv, stage, prior, attention, out_weight, out_kind) {
            Ok(appended) => Ok((self.read.from_completed_block(), self.batch, appended)),
            Err(primary) => {
                let kv_restore = kv.rollback(ws, prior);
                let index_restore = match self.owner.index.as_mut() {
                    Some(w) => self.batch.abort(ws, w).map(|_| ()),
                    None => Err(Error::ContextPoisoned),
                };
                combine(Err(primary), combine(kv_restore, index_restore))
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn complete_inner(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        kv: &mut OriginalQsaMappedJournal<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        prior: &OriginalQsaMappedPrefix,
        attention: &mut crate::qsa_prompt_attention::OriginalQsaResidentAttention<'ctx>,
        out_weight: &DeviceBuffer<'ctx>,
        out_kind: QsaNativeKind,
    ) -> Result<OriginalQsaMappedAppend> {
        self.validate(self.owner.context)?;
        let t = self.rows();
        let bytes = 2560 * (6144 / 256) * native_block(out_kind);
        let weight = self.owner.own(out_weight, bytes, 2)?;
        // Real Out owner admission again; no weight identity is inferred from
        // earlier role bytes or a caller range. Runtime rechecks binding role.
        ws.reject_alias(weight, bytes)?;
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
        for (name, width) in [("attn", 24576), ("attn_h", 12288), ("Qf", 49152)] {
            if weight.overlaps(bytes, arena_span(&self.read, name, width)?, t * width) {
                return Err(Error::OutputAliasesInput);
            }
        }
        if weight.overlaps(bytes, common(&self.read, S::Block, 10240)?, t * 10240) {
            return Err(Error::OutputAliasesInput);
        }
        let timed = crate::command_profile::enabled();
        let mut mark = std::time::Instant::now();
        let appended = kv.append_resident_arena(ws, stage, prior, &self)?;
        if timed {
            crate::command_profile::add("qsa", 11, "kv append", mark.elapsed());
            mark = std::time::Instant::now();
        }
        attention.attend_resident_arena(ws, stage, kv, appended.final_prefix(), &self)?;
        if timed {
            crate::command_profile::add("qsa", 12, "attend", mark.elapsed());
            mark = std::time::Instant::now();
        }
        let input = arena_span(&self.read, "attn", 24576)?;
        let qf = arena_span(&self.read, "Qf", 49152)?;
        let half = arena_span(&self.read, "attn_h", 12288)?;
        let mut args =
            KernelArguments::new(vec![B::Address(input), B::Address(qf), B::Address(half), B::I64(t as i64)]);
        let context = self.owner.context;
        let blas = ws.blas()?;
        let guard = context.enter().map_err(|e| {
            context.poison();
            context.retain_driver();
            e
        })?;
        let op = self.owner.gate.as_ref().ok_or(Error::ContextPoisoned)?.launch(
            0,
            (t * 6144).div_ceil(256) as u32,
            256,
            blas.stream(),
            &mut args,
        );
        let sync = blas.synchronize();
        let pop = guard.finish();
        if op.is_err() || sync.is_err() || pop.is_err() {
            self.owner.failed = true;
            context.poison();
            context.retain_driver()
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget(args)
        }
        let result = combine(combine(op, sync), pop);
        if result.is_err() {
            ws.mark_failed();
            return result.map(|()| unreachable!("failed gate"));
        }
        if timed {
            crate::command_profile::add("qsa", 13, "gate", mark.elapsed());
            mark = std::time::Instant::now();
        }
        self.owner.project(
            &self.read,
            ws,
            weight,
            Some(out_kind),
            2560,
            6144,
            half,
            common(&self.read, S::Block, 10240)?,
        )?;
        if timed {
            crate::command_profile::add("qsa", 14, "proj out", mark.elapsed());
        }
        Ok(appended)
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
    pub fn device_bytes(capacity: usize) -> Result<usize> {
        OriginalQsaPromptDevice::device_bytes(capacity)?
            .checked_sub({
                let z = sizes();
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
    #[allow(clippy::too_many_arguments)]
    pub fn prepare<'lease, 'index, 'weights, 'arena, 'loan>(
        &'lease mut self,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        resident: &'index mut OriginalQsaResidentIndex<'ctx>,
        prior: &OriginalQsaIndexCheckpoint<'ctx>,
        weights: OriginalQsaPromptWeights<'weights, 'ctx>,
    ) -> Result<OriginalQsaResidentSelection<'lease, 'index, 'weights, 'arena, 'loan, 'ctx>> {
        self.inner.prepare_resident(read, ws, resident, prior, weights)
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
