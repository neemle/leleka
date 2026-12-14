//! The OriginalGroupBank: sealed PTX per kernel kind, the eager device-budget charge, module and kernel loading,
//! buffer allocation and bounds-checked buffer/handle access for the original prompt expert groups; Drop frees them.

use super::{
    Context, DeviceBuffer, Error, FORMATS, GroupWidths, MmqFormat, OriginalGroupBank, Result, SEALED, TMP, WIDTHS,
    combine, ffi, kind, served, shared,
};
use leleka_model_format::qwen4exp::{ServedExpertForm, TRELLIS_EXPERT_KIND};

/// The module of the kernels of weight-file experts served in `form`.
const fn weight_file_module(form: ServedExpertForm) -> usize {
    match form {
        ServedExpertForm::Q8 => 6,
        ServedExpertForm::Trellis => 7,
    }
}

/// The indices of the projection and fixup modules of a format kind.
const fn format_modules(kind: u32) -> (usize, usize) {
    match kind {
        8 => (6, 6),
        TRELLIS_EXPERT_KIND => (7, 7),
        16 | 17 => (3, 4),
        _ => (1, 2),
    }
}

pub(crate) fn asset(kind: u32) -> Result<&'static [u8]> {
    let bytes: &[u8] = match kind {
        0 => include_bytes!("../../../mmq_original_group_swiglu.ptx"),
        1 => include_bytes!("../../../mmq_original_group_mul.ptx"),
        2 => include_bytes!("../../../mmq_original_group_fixup.ptx"),
        3..=5 => return lowbit_image(LOWBIT_MODULES[kind as usize - 3]),
        6 => return super::q8_module::image(),
        7 => return super::trellis_module::image(),
        _ => return Err(Error::InvalidProjectionShape),
    };
    let (size, sha) = SEALED[kind as usize].ok_or(Error::InvalidDriverValue("unsealed Original MMQ group"))?;
    if !sealed_intact(bytes, (size, sha)) {
        return Err(Error::InvalidDriverValue("Original MMQ group asset digest"));
    }
    Ok(bytes)
}
/// The image has its sealed length and digest, one terminal NUL and no other.
fn sealed_intact(bytes: &[u8], (size, sha): (usize, [u8; 32])) -> bool {
    let body = &bytes[..bytes.len().saturating_sub(1)];
    let shaped = bytes.len() == size && bytes.last() == Some(&0) && body.is_ascii() && !body.contains(&0);
    shaped && crate::qwen_ffi::sha256(body) == sha
}
/// The modules of kinds 3, 4 and 5: the low-bit Gate/Up multiply and fixup, and the IQ1_M Gate/Up dot.
const LOWBIT_MODULES: [&str; 3] =
    ["mmq_original_group_lowbit_mul", "mmq_original_group_lowbit_fixup", "mmq_original_group_iq1m_gate_up"];
/// The pinned image of one of the three modules of the low-bit formats: only the Qwen4-35B kernel set has them.
fn lowbit_image(name: &str) -> Result<&'static [u8]> {
    crate::arch_ptx::added_image(name).ok_or(Error::InvalidDriverValue("Original MMQ low-bit group module"))
}
pub(super) fn sizes(capacity: u32, sms: u32, weight_files: Option<ServedExpertForm>) -> Result<[usize; 12]> {
    if !(1..=8192).contains(&capacity) || !(1..=4096).contains(&sms) {
        return Err(Error::InvalidProjectionShape);
    }
    let t = capacity as usize;
    let w = GroupWidths::active();
    let pairs = t.checked_mul(w.used() as usize).ok_or(Error::BudgetExceeded)?;
    let gate_up = largest_expert_matrix(false, weight_files)?;
    let down = largest_expert_matrix(true, weight_files)?;
    Ok([
        w.hidden_bytes(t),
        pairs * 4,
        pairs * 4,
        w.bounds_entries() * 4,
        16 * gate_up * 2 + 4096,
        16 * down + 4096,
        w.gate_up_bytes(pairs),
        w.ff_bytes(pairs),
        w.ff_q8_bytes(pairs),
        w.hidden_q8_bytes(pairs),
        w.hidden_bytes(pairs),
        sms as usize * 128 * 128 * 4,
    ])
}
/// The raw bytes of the largest Gate/Up (or Down) matrix of the formats the active kernel set serves.
fn largest_expert_matrix(down: bool, weight_files: Option<ServedExpertForm>) -> Result<usize> {
    let mut largest = 0;
    let dequantized = (!down && served(MmqFormat::Iq1MGateUp, weight_files)).then_some(MmqFormat::Iq1MGateUp);
    let formats = FORMATS.into_iter().chain(dequantized);
    for format in formats.filter(|f| served(*f, weight_files) && f.is_down() == down) {
        largest = largest.max(format.layout(1)?.raw_weight);
    }
    Ok(largest)
}
/// Actual eager group-bank charge; scratch depends on the real SM count, not a
/// guessed device. This excludes unchanged existing workspace/native owners.
pub fn original_mmq_group_bank_bytes(capacity: u32, sms: u32) -> Result<usize> {
    total(sizes(capacity, sms, None)?)
}
fn total(sizes: [usize; 12]) -> Result<usize> {
    sizes.into_iter().try_fold(0usize, |a, b| a.checked_add(b).ok_or(Error::BudgetExceeded))
}
impl<'ctx> OriginalGroupBank<'ctx> {
    pub(super) fn new(
        context: &'ctx Context<'ctx>,
        sms: u32,
        capacity: u32,
        arena_only: bool,
        weight_files: Option<ServedExpertForm>,
    ) -> Result<Self> {
        for k in 0..3 {
            asset(k)?;
        }
        crate::bringup_trace!("PROBE group bank new: sms={sms} capacity={capacity}");
        let sizes = sizes(capacity, sms, weight_files)?;
        let charge = if arena_only { sizes[TMP] } else { total(sizes)? };
        Self::admit_charge(context, charge)?;
        let mut bank = Self::unloaded(context, capacity, (arena_only, weight_files));
        if let Err(e) = bank.init(sizes, charge) {
            return combine(Err(e), bank.close());
        }
        Ok(bank)
    }

    /// A bank with no module, function or buffer yet.
    fn unloaded(
        context: &'ctx Context<'ctx>,
        capacity: u32,
        (arena_only, weight_files): (bool, Option<ServedExpertForm>),
    ) -> Self {
        Self {
            context,
            capacity,
            arena_only,
            weight_files,
            buffers: std::array::from_fn(|_| None),
            modules: [None; 8],
            swiglu: None,
            iq1m_gate_up: None,
            gather: None,
            trellis_gather: None,
            gu_finite: None,
            functions: [[None; 11]; FORMATS.len()],
            fixups: [[None; 11]; FORMATS.len()],
            failed: false,
        }
    }

    /// The charge plus a 128 MiB reserve must fit the context budget and the physical free memory.
    fn admit_charge(context: &'ctx Context<'ctx>, charge: usize) -> Result<()> {
        if context
            .allocated_bytes()
            .checked_add(charge)
            .and_then(|n| n.checked_add(128 * 1024 * 1024))
            .is_none_or(|n| n > context.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        if context.memory_info()?.0 < charge.checked_add(128 * 1024 * 1024).ok_or(Error::BudgetExceeded)? {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }

    /// Loads the modules and functions under one context guard, then allocates the buffers.
    fn init(&mut self, sizes: [usize; 12], charge: usize) -> Result<()> {
        self.load_guarded()?;
        self.allocate_buffers(sizes, charge)
    }

    fn load_guarded(&mut self) -> Result<()> {
        let context = self.context;
        let guard = context.enter()?;
        crate::arch_ptx::latch_stream_k_policy();
        let operation = self.load_functions();
        if let Err(e) = &operation {
            crate::bringup_trace!("PROBE group operation err: {e:?}");
        }
        let pop = guard.finish();
        if operation.is_err() || pop.is_err() {
            context.poisoned.set(true);
        }
        combine(operation, pop)
    }

    fn allocate_buffers(&mut self, sizes: [usize; 12], charge: usize) -> Result<()> {
        let context = self.context;
        // Module residency is not an invented typed charge. Requery actual physical
        // room after the real loads before allocating this complete charged bank.
        let required = charge.checked_add(128 * 1024 * 1024).ok_or(Error::BudgetExceeded)?;
        if context.memory_info()?.0 < required
            || context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        for (i, bytes) in sizes.into_iter().enumerate() {
            if !self.arena_only || i == TMP {
                self.buffers[i] = Some(context.allocate(bytes)?);
            }
        }
        Ok(())
    }

    /// Loads the three modules, the helper kernels and every format/width kernel that fits the shared capacity.
    fn load_functions(&mut self) -> Result<()> {
        let limit = self.load_helpers()?;
        for (i, format) in FORMATS.into_iter().enumerate() {
            if !served(format, self.weight_files) {
                continue;
            }
            for (j, width) in WIDTHS.into_iter().enumerate() {
                self.load_format_function((i, j), (format, width), limit)?;
            }
            if self.functions[i].iter().all(Option::is_none) {
                return Err(Error::UnsupportedProjection);
            }
        }
        Ok(())
    }

    /// The modules of the formats this bank serves.
    fn load_modules(&mut self) -> Result<()> {
        let context = self.context;
        let loaded = if served(MmqFormat::Iq2XxsGateUp, self.weight_files) { 6 } else { 3 };
        for k in 0..loaded {
            self.modules[k] = Some(context.driver.api.load_mmq_original_group(k as u32)?);
        }
        if let Some(k) = self.weight_files.map(weight_file_module) {
            self.modules[k] = Some(context.driver.api.load_mmq_original_group(k as u32)?);
        }
        Ok(())
    }

    /// Loads the modules and the helper kernels; returns the shared-memory limit.
    fn load_helpers(&mut self) -> Result<u32> {
        let context = self.context;
        let limit = context.driver.api.mmq_original_group_shared_limit()?;
        self.load_modules()?;
        let helpers = self.modules[0].ok_or(Error::ContextPoisoned)?;
        self.swiglu = Some(context.driver.api.mmq_original_group_function(helpers, 0, 0, false)?);
        self.gather = Some(context.driver.api.mmq_original_group_function(helpers, 1, 0, false)?);
        self.gu_finite = Some(context.driver.api.mmq_original_group_function(helpers, 2, 0, false)?);
        self.load_iq1m_gate_up()?;
        self.load_trellis_gather()?;
        Ok(limit)
    }

    /// Trellis experts reach the bank in the planes of their weight files and the tile loader reads block pairs, so
    /// their module brings its own gather.
    fn load_trellis_gather(&mut self) -> Result<()> {
        if let Some(form @ ServedExpertForm::Trellis) = self.weight_files {
            self.trellis_gather = Some(self.group_function(weight_file_module(form), (7, 0), false)?);
        }
        Ok(())
    }

    /// The kernel that copies an expert of `format` into the bank.
    pub(super) fn gather_kernel(&self, format: MmqFormat) -> Result<ffi::FunctionHandle> {
        let trellis = format.weight_file_form() == Some(ServedExpertForm::Trellis);
        if trellis { self.trellis_gather } else { self.gather }.ok_or(Error::ContextPoisoned)
    }

    /// The IQ1_M Gate/Up entry, present only where the module is (the Qwen4-35B kernel set).
    fn load_iq1m_gate_up(&mut self) -> Result<()> {
        if let Some(module) = self.modules[5] {
            self.iq1m_gate_up = Some(self.context.driver.api.mmq_original_group_function(module, 5, 0, false)?);
        }
        Ok(())
    }

    fn load_format_function(
        &mut self,
        (i, j): (usize, usize),
        (format, width): (MmqFormat, u32),
        limit: u32,
    ) -> Result<()> {
        let context = self.context;
        let shared = shared(format, width);
        if shared > limit {
            return Ok(());
        }
        let kind = kind(format);
        crate::bringup_trace!("PROBE group i={i} j={j} kind={kind} width={width} shared={shared} limit={limit}");
        let (project, fix) = format_modules(kind);
        let f = self.group_function(project, (kind, width), false)?;
        context.driver.api.mmq_shared(f, shared)?;
        self.functions[i][j] = Some(f);
        self.fixups[i][j] = Some(self.group_function(fix, (kind, width), true)?);
        Ok(())
    }

    /// The entry of a format and tile width in the module at `module`.
    fn group_function(&self, module: usize, (kind, width): (u32, u32), fixup: bool) -> Result<ffi::FunctionHandle> {
        let module = self.modules[module].ok_or(Error::ContextPoisoned)?;
        self.context.driver.api.mmq_original_group_function(module, kind, width, fixup)
    }
    pub(super) fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        self.buffers.get(index).and_then(Option::as_ref).ok_or(Error::ContextPoisoned)
    }
    pub(super) fn handle(&self, index: usize, offset: usize, bytes: usize, align: u64) -> Result<ffi::BufferHandle> {
        let b = self.buffer(index)?;
        if !std::ptr::eq(self.context, b.context) {
            return Err(Error::ContextMismatch);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(b.bytes, align)?;
        let h = h.checked_subspan(b.bytes, offset, bytes)?;
        h.validate_projection_extent(bytes, align)?;
        Ok(h)
    }
    pub(in super::super) fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(|b| b.bytes).sum()
    }
    pub(in super::super) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        for b in &mut self.buffers {
            if let Some(b) = b.take() {
                let step = b.release();
                if step.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, step);
            }
        }
        for m in &mut self.modules {
            if let Some(m) = m.take() {
                let step = match self.context.enter() {
                    Ok(g) => combine(self.context.driver.api.unload(m), g.finish()),
                    Err(e) => Err(e),
                };
                if step.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, step);
            }
        }
        result
    }
}
impl Drop for OriginalGroupBank<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
