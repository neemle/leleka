//! Bring-up of the resident Original QSA prompt device: checks the sealed kernels, sizes the placeholder index image,
//! checks the budget, allocates the buffers and loads the kernel modules.

use super::{
    Context, DECODE_POSTOPS, Error, GATE_PTX, GATE_SHA, INDEX, KernelModule, Module, OriginalQsaPromptDevice,
    OriginalQsaResidentPromptDevice, POSTOPS, QsaNativePacking, QsaPromptIndexWorkspace, RESERVE, Result, SCRATCH,
    SELECT, combine, max_blocks, sizes,
};
use leleka_context::geometry::QsaGeometry;

/// The sealed kernels must be the pinned ones.
fn check_sealed() -> Result<()> {
    if GATE_PTX.len() < 2
        || GATE_PTX.last() != Some(&0)
        || GATE_PTX[..GATE_PTX.len() - 1].contains(&0)
        || crate::qwen_ffi::sha256(&GATE_PTX[..GATE_PTX.len() - 1]) != GATE_SHA
    {
        return Err(Error::UnsupportedQwenOperation);
    }
    if [INDEX, SELECT, POSTOPS, DECODE_POSTOPS].iter().any(|x| x.starts_with(b"// UNSEALED")) {
        return Err(Error::UnsupportedQwenOperation);
    }
    Ok(())
}
/// The index image holds four 4-byte placeholders instead of the canonical image.
fn resident_sizes(geometry: QsaGeometry, capacity: usize) -> [usize; 11] {
    let mut sizes = sizes(geometry);
    for n in &mut sizes[..4] {
        *n = 4;
    }
    for i in [4, 5, 6, 7, 8] {
        sizes[i] = 4
    }
    sizes[9] = capacity.min(256) * max_blocks(geometry) * 4;
    sizes
}
impl<'ctx> OriginalQsaPromptDevice<'ctx> {
    pub(super) fn new_resident(
        context: &'ctx Context<'ctx>,
        capacity: usize,
        packing: QsaNativePacking,
    ) -> Result<Self> {
        let required = OriginalQsaResidentPromptDevice::device_bytes(context.serving_geometry(), capacity)?
            .checked_add(RESERVE)
            .ok_or(Error::BudgetExceeded)?;
        check_sealed()?;
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if context.allocated_bytes().checked_add(required).is_none_or(|x| x > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let sizes = resident_sizes(context.serving_geometry(), capacity);
        let mut owner = Self::unloaded(context, capacity, packing, sizes);
        if let Err(e) = owner.init_resident(sizes) {
            let _ = owner.close();
            return Err(e);
        }
        Ok(owner)
    }
    fn unloaded(context: &'ctx Context<'ctx>, capacity: usize, packing: QsaNativePacking, sizes: [usize; 11]) -> Self {
        let index = QsaPromptIndexWorkspace {
            capacity,
            sizes,
            context,
            buffers: std::array::from_fn(|_| None),
            module: None,
            late: None,
            failed: false,
        };
        Self {
            context,
            capacity,
            packing,
            index: Some(index),
            scratch: None,
            steps: None,
            dequant: None,
            pack: None,
            gate: None,
            failed: false,
        }
    }
    /// Allocate the buffers and load the kernel modules of a fresh resident device; the caller closes it on error.
    fn init_resident(&mut self, sizes: [usize; 11]) -> Result<()> {
        let context = self.context;
        self.allocate_resident(sizes)?;
        let guard = context.enter().map_err(|e| {
            context.poison();
            context.retain_driver();
            e
        })?;
        let load = self.load_resident_modules();
        let pop = guard.finish();
        if pop.is_err() {
            context.poison();
            context.retain_driver()
        }
        combine(load, pop)?;
        if context.memory_info()?.0 < RESERVE {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    fn allocate_resident(&mut self, sizes: [usize; 11]) -> Result<()> {
        for (i, n) in sizes.into_iter().enumerate() {
            self.index.as_mut().ok_or(Error::ContextPoisoned)?.buffers[i] = Some(self.context.allocate(n)?)
        }
        self.scratch = Some(self.context.allocate(SCRATCH)?);
        self.steps = Some(self.context.allocate(self.capacity * 16)?);
        Ok(())
    }
    fn load_resident_modules(&mut self) -> Result<()> {
        self.index.as_mut().ok_or(Error::ContextPoisoned)?.module =
            Some(Module::load(INDEX, SELECT, POSTOPS, DECODE_POSTOPS)?);
        self.dequant = Some(Self::load_dequant()?);
        self.pack = Some(KernelModule::load(
            concat!(include_str!("../../../qsa_native_batch.ptx"), "\0").as_bytes(),
            &[c"qsa_pack", c"qsa_gate_pack", c"qsa_scan_half"],
        )?);
        self.gate = Some(KernelModule::load(GATE_PTX, &[c"qsa_prompt_device_gate"])?);
        Ok(())
    }
    fn load_dequant() -> Result<KernelModule> {
        if crate::prefill_stage::fast_dequant() {
            return KernelModule::load(crate::prefill_stage::PTX, crate::prefill_stage::ENTRIES);
        }
        KernelModule::load(
            concat!(include_str!("../../../offline_native_dequant_f16.ptx"), "\0").as_bytes(),
            &[
                c"leleka_native_dequant_f16_q4_k",
                c"leleka_native_dequant_f16_q5_k",
                c"leleka_native_dequant_f16_q6_k",
                c"leleka_native_dequant_f16_iq4_xs",
            ],
        )
    }
}
