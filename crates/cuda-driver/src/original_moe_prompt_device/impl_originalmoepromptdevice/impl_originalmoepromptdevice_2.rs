//! Moved out of the parent module by STRA-338: impl OriginalMoePromptDevice.

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalMoePromptDevice<'ctx> {
    pub(in super::super) fn new(context: &'ctx Context<'ctx>, capacity: usize) -> Result<Self> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        let moe = crate::qwen_dispatch::moe_prefill_batch::prefill_asset()?;
        let dq = crate::qwen_dispatch::gdn_native_batch::dequant_asset()?;
        let wanted = SCRATCH + STATUS + RESERVE;
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if context
            .allocated_bytes()
            .checked_add(wanted)
            .is_none_or(|n| n > context.budget_bytes())
            || context.memory_info()?.0 < wanted
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            context,
            capacity,
            status: None,
            scratch: None,
            moe: None,
            dequant: None,
            failed: false,
        };
        let operation = (|| {
            owner.status = Some(context.allocate(STATUS)?);
            owner.scratch = Some(context.allocate(SCRATCH)?);
            let guard = context.enter()?;
            let load = (|| {
                owner.moe = Some(KernelModule::load(moe, MOE_ENTRIES)?);
                owner.dequant = Some(KernelModule::load(dq, DQ_ENTRIES)?);
                Ok(())
            })();
            combine(load, guard.finish())
        })();
        if let Err(primary) = operation {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(owner)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, DeviceBuffer::len)
            + self.scratch.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub(in super::super) fn handle(&self, buffer: &Option<DeviceBuffer<'ctx>>, amount: usize) -> Result<BufferHandle> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let b = buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        if b.bytes < amount || !std::ptr::eq(b.context, self.context) {
            return Err(Error::InvalidQwenShape);
        }
        b.handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(b.bytes, 0, amount)
    }
    pub(in super::super) fn weight(
        &self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        workspace: &NativeBatchWorkspace<'_>,
        buffer: &DeviceBuffer<'_>,
        amount: usize,
    ) -> Result<BufferHandle> {
        if buffer.bytes != amount {
            return Err(Error::ShapeMismatch {
                expected: amount,
                actual: buffer.bytes,
            });
        }
        if !std::ptr::eq(buffer.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        let h = buffer.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(amount, 2)?;
        workspace.reject_alias(h, amount)?;
        for b in [&self.status, &self.scratch].into_iter().flatten() {
            if h.overlaps(amount, b.handle.ok_or(Error::ContextPoisoned)?, b.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        // Every MoE scratch role can alias another phase; actual source weights
        // are separate whole owners and must overlap none of this phase's spans.
        for name in [
            "logits", "w", "ids", "slot_dev", "src_dev", "GU", "Dm", "sgate", "sup", "sh_h",
            "shared", "sg",
        ] {
            let (a, n) = rows.span(PrefillPhase::Moe, name)?;
            if h.overlaps(amount, a, n) {
                return Err(Error::OutputAliasesInput);
            }
        }
        for role in [S::R, S::Mixed, S::MixedHigh, S::MixedHalf, S::Block] {
            let (a, n) = rows.common_span(role)?;
            if h.overlaps(amount, a, n) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(h)
    }
    pub(in super::super) fn scan(
        &self,
        commands: &mut Vec<Command>,
        source: BufferHandle,
        elements: usize,
        half: bool,
        slot: usize,
    ) -> Result<()> {
        let status = self
            .handle(&self.status, STATUS)?
            .checked_subspan(STATUS, slot * 4, 4)?;
        kernel(
            commands,
            false,
            if half { 2 } else { 1 },
            elements,
            vec![
                A::Address(source),
                A::Address(status),
                A::U32(u32::try_from(elements).map_err(|_| Error::InvalidQwenShape)?),
            ],
        )
    }
    pub(in super::super) fn run(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        mut commands: Vec<Command>,
        labels: &[&'static str],
    ) -> Result<()> {
        workspace.validate_context(self.context)?;
        let status = self.handle(&self.status, STATUS)?;
        let zero = blank(STATUS)?;
        let mut got = blank(STATUS)?;
        let blas = workspace.blas()?;
        let guard = self.context.enter()?;
        let mut operation = self.context.driver.api.copy_from(status, &zero);
        if operation.is_ok() {
            operation = self.context.driver.api.synchronize();
        }
        for command in &mut commands {
            if operation.is_err() {
                break;
            }
            operation = match command {
                Command::Kernel {
                    dequant,
                    index,
                    grid,
                    args,
                } => {
                    let module = if *dequant { &self.dequant } else { &self.moe };
                    module.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                        *index,
                        *grid,
                        256,
                        blas.stream(),
                        args,
                    )
                }
                Command::Gemm {
                    bf16,
                    input,
                    weight,
                    output,
                    t,
                    n,
                    k,
                    beta,
                } => {
                    if *bf16 {
                        blas.gemm_bf16(*input, *weight, *output, *t, *n, *k, &1.0, beta)
                    } else {
                        blas.gemm_f16(*input, *weight, *output, *t, *n, *k, &1.0, beta)
                    }
                }
            };
        }
        let wait = blas.synchronize();
        if operation.is_ok() && wait.is_ok() {
            operation = self.context.driver.api.copy_to(status, &mut got);
        }
        let all = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || wait.is_err() || all.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poison();
            workspace.mark_failed();
        }
        if wait.is_err() || all.is_err() || pop.is_err() {
            std::mem::forget((commands, zero, got));
            self.context.retain_driver();
            return combine(combine(combine(operation, wait), all), pop);
        }
        combine(combine(combine(operation, wait), all), pop)?;
        for word in got.as_chunks::<4>().0 {
            if u32::from_le_bytes(*word) > 1 {
                self.failed = true;
                self.context.poison();
                return Err(Error::InvalidDriverValue("Original MoE status"));
            }
        }
        for (slot, label) in labels.iter().enumerate() {
            if u32::from_le_bytes(
                got[slot * 4..slot * 4 + 4]
                    .try_into()
                    .map_err(|_| Error::InvalidSize)?,
            ) != 0
            {
                return Err(Error::NonFiniteMmqOutput(label));
            }
        }
        Ok(())
    }
}
