//! Moved out of the parent module by STRA-338: impl OriginalQsaPromptDevice (3), impl Drop_for_OriginalQsaPromptDevice, impl OriginalQsaDeviceSelection.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalQsaPromptDevice<'ctx> {
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        for m in [self.dequant.take(), self.pack.take(), self.gate.take()].into_iter().flatten() {
            let r = if self.context.is_poisoned() {
                std::mem::forget(m);
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(g) => combine(m.close(), g.finish()),
                    Err(e) => {
                        std::mem::forget(m);
                        Err(e)
                    }
                }
            };
            if r.is_err() {
                self.context.poison();
                self.context.retain_driver()
            }
            result = combine(result, r)
        }
        for b in [self.scratch.take(), self.steps.take()].into_iter().flatten() {
            let r = if self.context.is_poisoned() {
                std::mem::forget(b);
                Err(Error::ContextPoisoned)
            } else {
                b.release()
            };
            if r.is_err() {
                self.context.poison();
                self.context.retain_driver()
            }
            result = combine(result, r)
        }
        if let Some(i) = self.index.take() {
            let r = if self.context.is_poisoned() {
                std::mem::forget(i);
                Err(Error::ContextPoisoned)
            } else {
                i.close()
            };
            result = combine(result, r)
        }
        result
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
        Ok((arena_span(&self.read, "Kc", 2048)?, arena_span(&self.read, "Vc", 2048)?))
    }
    pub(crate) fn attention_spans(
        &self,
        c: &Context<'_>,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle)> {
        self.validate(c)?;
        let b = self.owner.steps.as_ref().ok_or(Error::ContextPoisoned)?;
        Ok((
            arena_span(&self.read, "q", 24576)?,
            arena_span(&self.read, "sel_ids", CAP * 4)?,
            b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.len(), 0, self.rows() * 16)?,
            arena_span(&self.read, "attn", 24576)?,
        ))
    }
    /// Full INT8 append, MMA/exp2 attention, literal strided Qf gate, native
    /// FP16 Out. Only actual completed source/causal runtime may publish state.
    #[allow(clippy::too_many_arguments)]
    pub fn complete(
        self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        kv: &mut QsaPromptKv<'ctx>,
        stage: &mut QsaPromptStage<'ctx>,
        prior: &QsaKvSnapshot,
        attention: &mut QsaPromptAttention<'ctx>,
        out_weight: &DeviceBuffer<'ctx>,
        out_kind: QsaNativeKind,
    ) -> Result<(OriginalDeviceBlock<'arena, 'loan, 'ctx>, QsaPromptIndexState, CompletedQsaKvAppend)> {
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
        let appended = kv.append_original_arena(ws, stage, prior, &self)?;
        attention.attend_original_arena(ws, stage, kv, appended.final_snapshot(), &self)?;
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
        Ok((self.read.from_completed_block(), self.state, appended))
    }
}
