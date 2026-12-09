//! Construction and command runner of the MoE prompt device: budget check, status and scratch allocation, kernel
//! module loading, weight and span admission, and run, which issues commands and checks the finite-status words.

use super::{
    A, BufferHandle, Command, Context, DQ_ENTRIES, DeviceBuffer, Error, KernelModule, MOE_ENTRIES,
    MoeWidths, NativeBatchWorkspace, OriginalMoePromptDevice, OriginalPromptRows, PrefillPhase, RESERVE, Result, S,
    STATUS, ScanTarget, StatusStaging, blank, combine, kernel,
};
use crate::ple_batch_ffi::{GemmDims, GemmOperands, GemmScalars, LinearLaunch};

impl<'ctx> OriginalMoePromptDevice<'ctx> {
    pub(in super::super) fn new(context: &'ctx Context<'ctx>, capacity: usize) -> Result<Self> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        let moe = crate::qwen_dispatch::moe_prefill_batch::prefill_asset()?;
        let dq = crate::qwen_dispatch::gdn_native_batch::dequant_asset()?;
        let widths = MoeWidths::of(context.dims());
        if !widths.is_trackable() {
            return Err(Error::InvalidQwenShape);
        }
        let wanted = widths.scratch_bytes() + STATUS + RESERVE;
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if context.allocated_bytes().checked_add(wanted).is_none_or(|n| n > context.budget_bytes())
            || context.memory_info()?.0 < wanted
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner =
            Self { context, capacity, widths, status: None, scratch: None, moe: None, dequant: None, failed: false };
        if let Err(primary) = owner.allocate_and_load(moe, dq) {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(owner)
    }
    fn allocate_and_load(&mut self, moe: &'static [u8], dq: &'static [u8]) -> Result<()> {
        self.status = Some(self.context.allocate(STATUS)?);
        self.scratch = Some(self.context.allocate(self.widths.scratch_bytes())?);
        let guard = self.context.enter()?;
        let load = (|| {
            self.moe = Some(KernelModule::load(moe, MOE_ENTRIES)?);
            self.dequant = Some(KernelModule::load(dq, DQ_ENTRIES)?);
            Ok(())
        })();
        combine(load, guard.finish())
    }
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, DeviceBuffer::len) + self.scratch.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub(in super::super) fn handle(&self, buffer: &Option<DeviceBuffer<'ctx>>, amount: usize) -> Result<BufferHandle> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let b = buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        if b.bytes < amount || !std::ptr::eq(b.context, self.context) {
            return Err(Error::InvalidQwenShape);
        }
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.bytes, 0, amount)
    }
    pub(in super::super) fn weight(
        &self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        workspace: &NativeBatchWorkspace<'_>,
        buffer: &DeviceBuffer<'_>,
        amount: usize,
    ) -> Result<BufferHandle> {
        if buffer.bytes != amount {
            return Err(Error::ShapeMismatch { expected: amount, actual: buffer.bytes });
        }
        if !std::ptr::eq(buffer.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        let h = buffer.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(amount, 2)?;
        workspace.reject_alias(h, amount)?;
        self.reject_overlap(rows, h, amount)?;
        Ok(h)
    }
    fn reject_overlap(&self, rows: &OriginalPromptRows<'_, '_, '_>, h: BufferHandle, amount: usize) -> Result<()> {
        for b in [&self.status, &self.scratch].into_iter().flatten() {
            if h.overlaps(amount, b.handle.ok_or(Error::ContextPoisoned)?, b.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        // Every MoE scratch role can alias another phase; actual source weights
        // are separate whole owners and must overlap none of this phase's spans.
        for name in ["logits", "w", "ids", "slot_dev", "src_dev", "GU", "Dm", "sgate", "sup", "sh_h", "shared", "sg"] {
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
        Ok(())
    }
    pub(in super::super) fn scan(&self, commands: &mut Vec<Command>, target: ScanTarget, slot: usize) -> Result<()> {
        let ScanTarget { source, elements, is_half: half } = target;
        let status = self.handle(&self.status, STATUS)?.checked_subspan(STATUS, slot * 4, 4)?;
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
        let staging = StatusStaging { zero: &zero, readback: &mut got };
        let (outcome, retain) = self.run_device(workspace, status, &mut commands, staging)?;
        if retain {
            std::mem::forget((commands, zero, got));
            self.context.retain_driver();
            return outcome;
        }
        outcome?;
        self.check_status(&got, labels)
    }
    /// The device part of `run`: zero the status words, issue the commands, drain, read the status back. Returns the
    /// combined result and whether the driver must be retained (an unconfirmed drain leaves the host buffers
    /// referenced).
    fn run_device(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        status: BufferHandle,
        commands: &mut [Command],
        staging: StatusStaging<'_>,
    ) -> Result<(Result<()>, bool)> {
        let StatusStaging { zero, readback: got } = staging;
        let blas = workspace.blas()?;
        let guard = self.context.enter()?;
        let mut operation = self.issue(blas, status, zero, commands);
        let wait = blas.synchronize();
        if operation.is_ok() && wait.is_ok() {
            operation = self.context.driver.api.copy_to(status, got);
        }
        let all = self.context.driver.api.synchronize();
        let pop = guard.finish();
        let retain = wait.is_err() || all.is_err() || pop.is_err();
        if operation.is_err() || retain {
            self.fail_device(workspace);
        }
        Ok((combine(combine(combine(operation, wait), all), pop), retain))
    }
    fn fail_device(&mut self, workspace: &mut NativeBatchWorkspace<'ctx>) {
        self.failed = true;
        self.context.poison();
        workspace.mark_failed();
    }
    fn issue(
        &self,
        blas: &crate::ple_batch_ffi::Blas,
        status: BufferHandle,
        zero: &[u8],
        commands: &mut [Command],
    ) -> Result<()> {
        let mut operation = self.context.driver.api.copy_from(status, zero);
        if operation.is_ok() {
            operation = self.context.driver.api.synchronize();
        }
        for command in commands {
            if operation.is_err() {
                break;
            }
            operation = self.launch_command(blas, command);
        }
        operation
    }
    fn launch_command(&self, blas: &crate::ple_batch_ffi::Blas, command: &mut Command) -> Result<()> {
        match command {
            Command::Kernel { dequant, index, grid, args } => {
                let module = if *dequant { &self.dequant } else { &self.moe };
                module.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                    *index,
                    LinearLaunch::new(*grid, 256, blas.stream()),
                    args,
                )
            }
            Command::Gemm { bf16, input, weight, output, t, n, k, beta } => {
                let operands = GemmOperands { x: *input, w: *weight, y: *output };
                let dims = GemmDims { tokens: *t, outputs: *n, depth: *k };
                let scalars = GemmScalars { alpha: &1.0, beta };
                if *bf16 { blas.gemm_bf16(operands, dims, scalars) } else { blas.gemm_f16(operands, dims, scalars) }
            }
        }
    }
    fn check_status(&mut self, got: &[u8], labels: &[&'static str]) -> Result<()> {
        for word in got.as_chunks::<4>().0 {
            if u32::from_le_bytes(*word) > 1 {
                self.failed = true;
                self.context.poison();
                return Err(Error::InvalidDriverValue("Original MoE status"));
            }
        }
        for (slot, label) in labels.iter().enumerate() {
            if u32::from_le_bytes(got[slot * 4..slot * 4 + 4].try_into().map_err(|_| Error::InvalidSize)?) != 0 {
                return Err(Error::NonFiniteMmqOutput(label));
            }
        }
        Ok(())
    }
}
