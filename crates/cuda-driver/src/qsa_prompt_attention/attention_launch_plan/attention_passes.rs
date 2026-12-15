//! The launch sequence of QSA prompt attention: chooses the kernel plan, admits the Q/IDs/steps inputs (exact sizes, no
//! aliasing with the stage, workspace or own buffers), then runs guard scan, attention and output scan; also closes it.

use super::{
    Arg, Arguments, AttnPasses, DeviceBuffer, Error, KernelPlan, LaunchGeometry, Module, NativeBatchWorkspace,
    PromptAttnKernel, QsaAttendedKv, QsaAttentionInputs, QsaPromptAttention, QsaPromptAttentionCompletion,
    QsaPromptStage, Result, Runner, checked, combine, guard_grid, reject_mutual_alias,
};

impl<'ctx> QsaPromptAttention<'ctx> {
    pub(in super::super) fn attend_kernel<'loan>(
        &'loan mut self,
        kernel: PromptAttnKernel,
        w: &mut NativeBatchWorkspace<'ctx>,
        attended: QsaAttendedKv<'loan, '_, 'ctx>,
        inputs: &QsaAttentionInputs<'_, '_>,
    ) -> Result<QsaPromptAttentionCompletion<'loan, 'ctx>> {
        let QsaAttendedKv { stage, kv, snapshot } = attended;
        let plan = self.ensure_plan(kernel)?;
        let t = inputs.t;
        self.validate_stage(w, stage)?;
        let [qh, ih, sh] = self.admit_inputs(w, inputs, |b| stage.reject_alias(b))?;
        let (pools, table, end) = stage.completed_addresses(kv, snapshot)?;
        let status = self.zero_status()?;
        let out = self.output_address()?;
        let passes = AttnPasses { addrs: [qh, ih, sh, out, status], pools, table, end, t };
        self.run_passes(w, &plan, &passes, Self::run_in)?;
        Ok(QsaPromptAttentionCompletion { owner: self, _stage: stage, _snapshot: snapshot, t })
    }
    /// The plan of `kernel`, with the variants module loaded when the plan needs it.
    pub(in super::super) fn ensure_plan(&mut self, kernel: PromptAttnKernel) -> Result<KernelPlan> {
        let plan = KernelPlan::of(kernel)?;
        if plan.variants {
            self.ensure_variants()?;
        }
        Ok(plan)
    }
    /// This attention, the workspace and the stage are all usable in this attention's context.
    pub(in super::super) fn validate_stage(
        &self,
        w: &NativeBatchWorkspace<'ctx>,
        stage: &QsaPromptStage<'ctx>,
    ) -> Result<()> {
        self.validate()?;
        w.validate_context(self.context)?;
        stage.validate(self.context)
    }
    /// The device address of the attention output bank.
    fn output_address(&self) -> Result<u64> {
        Ok(self.output.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?.qwen_address())
    }
    /// The 1..=capacity query rows and the Q/IDs/steps owners: exact sizes, no alias with the stage, the workspace,
    /// this attention's own buffers or each other. Returns the three device addresses.
    pub(in super::super) fn admit_inputs(
        &self,
        w: &NativeBatchWorkspace<'ctx>,
        inputs: &QsaAttentionInputs<'_, '_>,
        reject_stage: impl Fn(&DeviceBuffer<'_>) -> Result<()>,
    ) -> Result<[u64; 3]> {
        let (q, ids, steps, t) = (inputs.q, inputs.ids, inputs.steps, inputs.t);
        if !(1..=self.capacity).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let qh = checked(self.context, q, t * 6144 * 4)?;
        let ih = checked(self.context, ids, t * 2051 * 4)?;
        let sh = checked(self.context, steps, t * 4 * 4)?;
        self.reject_input_aliases(w, [q, ids, steps], reject_stage)?;
        reject_mutual_alias([q, ids, steps])?;
        Ok([qh, ih, sh])
    }
    /// Each of the Q/IDs/steps owners overlaps neither the stage, the workspace nor this attention's own buffers.
    fn reject_input_aliases(
        &self,
        w: &NativeBatchWorkspace<'ctx>,
        owners: [&DeviceBuffer<'_>; 3],
        reject_stage: impl Fn(&DeviceBuffer<'_>) -> Result<()>,
    ) -> Result<()> {
        for b in owners {
            reject_stage(b)?;
            w.reject_alias(b.handle.ok_or(Error::ContextPoisoned)?, b.bytes)?;
            self.reject_own_alias(b)?;
        }
        Ok(())
    }
    /// `b` overlaps neither this attention's output nor its status buffer.
    fn reject_own_alias(&self, b: &DeviceBuffer<'_>) -> Result<()> {
        for own in self.output.iter().chain(self.status.iter()) {
            if own.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                own.bytes,
                b.handle.ok_or(Error::ContextPoisoned)?,
                b.bytes,
            ) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    /// The query, IDs, steps and attention spans of the arena do not overlap the stage, the workspace or this
    /// attention's own buffers.
    pub(in super::super) fn reject_span_aliases(
        &self,
        w: &NativeBatchWorkspace<'ctx>,
        t: usize,
        spans: [crate::ffi::BufferHandle; 4],
        reject_stage: impl Fn(crate::ffi::BufferHandle, usize) -> Result<()>,
    ) -> Result<()> {
        let [hq, hi, hs, out_h] = spans;
        for (h, n) in [(hq, t * 6144 * 4), (hi, t * 2051 * 4), (hs, t * 16), (out_h, t * 6144 * 4)] {
            reject_stage(h, n)?;
            w.reject_alias(h, n)?;
            for b in self.output.iter().chain(self.status.iter()) {
                if h.overlaps(n, b.handle.ok_or(Error::ContextPoisoned)?, b.len()) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    /// Zeroes the status word and returns its address.
    pub(in super::super) fn zero_status(&mut self) -> Result<u64> {
        self.status.as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&[0; 4])?;
        checked(self.context, self.status.as_ref().ok_or(Error::ContextPoisoned)?, 4)
    }
    /// The guard scan and fence, the attention kernel and the output finiteness scan, on `run` (`run_in` or
    /// `run_resident`). The output scan covers the floats the kernel writes (`output_words`), not the whole bank row.
    pub(in super::super) fn run_passes(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        plan: &KernelPlan,
        p: &AttnPasses,
        run: Runner<'ctx>,
    ) -> Result<()> {
        let [qh, ih, sh, out, status] = p.addrs;
        let t = p.t;
        self.guard_pass(w, plan, p, run)?;
        let mut args = vec![Arg::U64(qh)];
        args.extend(p.pools.map(Arg::U64));
        args.extend([Arg::U64(p.table), Arg::U64(ih), Arg::U64(sh), Arg::I32(2), Arg::I32(4)]);
        args.extend([Arg::F32(std::f32::consts::LOG2_E / 16.0), Arg::U64(out), Arg::I32(2051)]);
        let attention = LaunchGeometry::new([t as u32, 2, 1], 128, plan.shared);
        run(self, plan.entry(plan.attn_ix), w, attention, Arguments::new(args)?)?;
        let scan = Arguments::new(vec![Arg::U64(out), Arg::I32(self.output_words(t) as i32), Arg::U64(status)])?;
        run(self, plan.entry(plan.scan_ix), w, LaunchGeometry::new([guard_grid(t), 1, 1], 256, 0), scan)?;
        if self.flags()? != 0 {
            return Err(Error::NonFiniteMmqOutput("qsa-prompt-attention"));
        }
        Ok(())
    }
    /// Pre-admission scan and fence are mandatory before selected IDs can address pools.
    pub(super) fn guard_pass(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        plan: &KernelPlan,
        p: &AttnPasses,
        run: Runner<'ctx>,
    ) -> Result<()> {
        let [qh, ih, sh, _, status] = p.addrs;
        let t = p.t;
        let end = Arg::I32(p.end as i32);
        let guard = Arguments::new(vec![
            Arg::U64(qh),
            Arg::U64(ih),
            Arg::U64(sh),
            Arg::I32(t as i32),
            Arg::I32(2051),
            end,
            Arg::U64(status),
        ])?;
        run(self, plan.entry(plan.guard_ix), w, LaunchGeometry::new([guard_grid(t), 1, 1], 256, 0), guard)?;
        let flags = self.flags()?;
        if flags & 2 != 0 {
            return Err(Error::InvalidQwenShape);
        }
        if flags & 1 != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        Ok(())
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    /// Unloads a module inside the context; a poisoned context keeps it (and reports the poison) instead.
    pub(super) fn close_module(&self, m: Module) -> Result<()> {
        if self.context.is_poisoned() {
            std::mem::forget(m);
            return Err(Error::ContextPoisoned);
        }
        match self.context.enter() {
            Ok(g) => combine(m.close(), g.finish()),
            Err(e) => {
                std::mem::forget(m);
                Err(e)
            }
        }
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut r = Ok(());
        if let Some(m) = self.module.take() {
            r = self.close_module(m);
        }
        if let Some(m) = self.variants.take() {
            r = combine(r, self.close_module(m));
        }
        if let Some(b) = self.status.take() {
            r = combine(r, b.release());
        }
        if let Some(b) = self.output.take() {
            r = combine(r, b.release());
        }
        r
    }
}
impl KernelPlan {
    pub(in super::super) fn of(kernel: PromptAttnKernel) -> Result<Self> {
        match kernel {
            PromptAttnKernel::Int8V2 => {
                Ok(Self { variants: false, guard_ix: 0, attn_ix: 1, scan_ix: 2, shared: kernel.smem_bytes() })
            }
            PromptAttnKernel::Int8V1 => {
                Ok(Self { variants: true, guard_ix: 0, attn_ix: 1, scan_ix: 4, shared: kernel.smem_bytes() })
            }
            // the FP16 / hybrid pools have no Rust owner on this resident INT8 stage
            PromptAttnKernel::Fp16 | PromptAttnKernel::HybridK8V4 => Err(Error::UnsupportedQwenOperation),
        }
    }
}
