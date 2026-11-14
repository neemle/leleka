//! The QsaPromptAttention owner: allocation of its output bank and status word under the memory budget, module loading,
//! state accessors and the public attend entries that select the attention kernel for the device.

use super::{
    Arguments, Context, DeviceBuffer, DeviceCaps, Error, KernelEntry, LaunchGeometry, Module, NativeBatchWorkspace,
    PoolPresence, PromptAttnKernel, QWEN_SELECTION, QsaAttendedKv, QsaAttentionInputs, QsaPromptAttention,
    QsaPromptAttentionCompletion, Result, SelectSwitches, Shapes, VARIANT_ENTRIES, admit_budget, checked, combine,
    select,
};

impl<'ctx> QsaPromptAttention<'ctx> {
    pub(in super::super) fn new(c: &'ctx Context<'ctx>) -> Result<Self> {
        Self::new_capacity(c, 64)
    }
    pub(in super::super) fn new_capacity(c: &'ctx Context<'ctx>, capacity: usize) -> Result<Self> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        if c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let output_bytes = capacity.checked_mul(6144 * 4).ok_or(Error::BudgetExceeded)?;
        admit_budget(c, output_bytes)?;
        let ptx = include_bytes!("../../qsa_prompt_attention.ptx");
        let m = crate::qsa_prompt_attention_ffi::load_in_context(
            c,
            ptx,
            &[c"leleka_qsa_prompt_guard", c"leleka_qsa_prompt_attn", c"leleka_qsa_prompt_output_guard"],
        )?;
        let mut o = Self::with_module(c, capacity, m);
        if let Err(e) = o.allocate_buffers(Some(output_bytes)) {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    pub(in super::super) fn with_module(c: &'ctx Context<'ctx>, capacity: usize, module: Module) -> Self {
        Self {
            capacity,
            context: c,
            output: None,
            status: None,
            module: Some(module),
            variants: None,
            switches: SelectSwitches::default(),
            failed: false,
        }
    }
    /// The status word and, when the owner keeps one, the output bank; 128 MiB of device memory must stay free.
    pub(in super::super) fn allocate_buffers(&mut self, output_bytes: Option<usize>) -> Result<()> {
        let c = self.context;
        if let Some(bytes) = output_bytes {
            self.output = Some(c.allocate(bytes)?);
        }
        self.status = Some(c.allocate(4)?);
        if c.memory_info()?.0 < 128 * 1024 * 1024 {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    pub fn prompt_device_bytes(capacity: usize) -> Result<usize> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(capacity * 6144 * 4 + 4)
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn allocated_bytes(&self) -> usize {
        self.output.as_ref().map_or(0, DeviceBuffer::len) + self.status.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub(in super::super) fn validate(&self) -> Result<()> {
        if self.is_failed() || self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        checked(self.context, self.output.as_ref().ok_or(Error::ContextPoisoned)?, self.capacity * 6144 * 4)?;
        checked(self.context, self.status.as_ref().ok_or(Error::ContextPoisoned)?, 4)?;
        Ok(())
    }
    pub(in super::super) fn flags(&self) -> Result<u32> {
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?.copy_to_owned(4)?;
        Ok(u32::from_le_bytes(b.try_into().map_err(|_| Error::InvalidSize)?))
    }
    /// Launches one entry of the default module, or of the variants module, on the workspace's stream.
    pub(in super::super) fn launch_variant(
        &self,
        entry: KernelEntry,
        w: &NativeBatchWorkspace<'ctx>,
        geometry: LaunchGeometry,
        a: &mut Arguments,
    ) -> Result<()> {
        let module = if entry.is_variants_module { self.variants.as_ref() } else { self.module.as_ref() };
        module.ok_or(Error::ContextPoisoned)?.launch(entry.index, geometry, w.blas()?.stream(), a)
    }
    /// Runs one launch of the attention module under the failure bookkeeping of the prompt (non-resident) owner.
    pub(in super::super) fn run_in(
        &mut self,
        entry: KernelEntry,
        w: &mut NativeBatchWorkspace<'ctx>,
        geometry: LaunchGeometry,
        mut a: Arguments,
    ) -> Result<()> {
        self.validate()?;
        w.validate_context(self.context)?;
        let g = self.context.enter()?;
        let dependency = self.context.driver.api.synchronize();
        let op = dependency.and_then(|()| self.launch_variant(entry, w, geometry, &mut a));
        let sync = w.blas()?.synchronize();
        let pop = g.finish();
        if sync.is_err() || pop.is_err() {
            std::mem::forget(a);
        }
        if op.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
            w.mark_failed();
        }
        combine(combine(op, sync), pop)
    }
    /// Q/IDs/steps must be genuine completed full producer buffers. Width is steps[3].
    /// Driver admission is whole shape/Context/alias and exact bounds; Root authenticates
    /// selected provenance/current origin before calling, and consumes only current rows.
    pub fn attend<'loan>(
        &'loan mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        kv: QsaAttendedKv<'loan, '_, 'ctx>,
        inputs: &QsaAttentionInputs<'_, '_>,
    ) -> Result<QsaPromptAttentionCompletion<'loan, 'ctx>> {
        self.attend_kernel(PromptAttnKernel::Int8V2, w, kv, inputs)
    }
    /// The Original's `qsa_prompt_attn_batch` kernel choice over these INT8 pools (v2 cp.async by default; the v1
    /// kernel on a pre-sm_80 card or with `STRATA_PROMPT_ATTN_V1`), decided by [`select`] from the actual device.
    /// A `None` selection (an unsupported card) is a refusal here: the decode-kernel fallback is a different owner.
    pub fn attend_selected<'loan>(
        &'loan mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        kv: QsaAttendedKv<'loan, '_, 'ctx>,
        inputs: &QsaAttentionInputs<'_, '_>,
        switches: SelectSwitches,
    ) -> Result<QsaPromptAttentionCompletion<'loan, 'ctx>> {
        let caps = self.module.as_ref().ok_or(Error::ContextPoisoned)?.caps();
        let device = DeviceCaps { cc_major: caps[0], cc_minor: caps[1], max_shared_optin: caps[2] };
        let kernel = select(PoolPresence::int8(), Shapes::QWEN, QWEN_SELECTION, device, switches)
            .ok_or(Error::UnsupportedQwenOperation)?;
        self.attend_kernel(kernel, w, kv, inputs)
    }
    /// Explicit replacement of the Original's `STRATA_QSA_WARP` / `STRATA_PROMPT_ATTN_V1` environment reads; the
    /// library never reads the environment on its own. The default keeps the v2 kernel on every admitted card.
    pub fn set_switches(&mut self, switches: SelectSwitches) {
        self.switches = switches;
    }
    pub(crate) fn selected_kernel(&self) -> Result<PromptAttnKernel> {
        let caps = self.module.as_ref().ok_or(Error::ContextPoisoned)?.caps();
        let device = DeviceCaps { cc_major: caps[0], cc_minor: caps[1], max_shared_optin: caps[2] };
        select(PoolPresence::int8(), Shapes::QWEN, QWEN_SELECTION, device, self.switches)
            .ok_or(Error::UnsupportedQwenOperation)
    }
    pub(in super::super) fn ensure_variants(&mut self) -> Result<()> {
        if self.variants.is_some() {
            return Ok(());
        }
        let g = self.context.enter()?;
        let load = Module::load(include_bytes!("../../qsa_prompt_attention_variants.ptx"), &VARIANT_ENTRIES);
        let pop = g.finish();
        match load {
            Ok(m) => {
                if let Err(e) = pop {
                    self.context.poisoned.set(true);
                    std::mem::forget(m);
                    return Err(e);
                }
                self.variants = Some(m);
                Ok(())
            }
            Err(e) => combine(Err(e), pop),
        }
    }
}
