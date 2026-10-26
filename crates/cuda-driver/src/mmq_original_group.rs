//! Literal Original prompt Product grouping. Affine layer -> staged group ->
//! finite Down owner; no external ready bit or borrowed fabricated weight view.
use super::*;
const X: usize = 0;
const ROW_IDS: usize = 1;
const IDENTITY: usize = 2;
const BOUNDS: usize = 3;
const WG: usize = 4;
const WD: usize = 5;
const GU: usize = 6;
const H: usize = 7;
const HQ: usize = 8;
const XQ: usize = 9;
const D: usize = 10;
const TMP: usize = 11;
const WIDTHS: [u32; 11] = [8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128];
const FORMATS: [MmqFormat; 7] = [
    MmqFormat::Iq3XxsGateUp,
    MmqFormat::Iq2SGateUp,
    MmqFormat::Iq3SGateUp,
    MmqFormat::Iq4XsGateUp,
    MmqFormat::Iq4NlGateUp,
    MmqFormat::Iq4NlDown,
    MmqFormat::Q2Down,
];
// ROOT seals actual compiled bytes; None is an intentional fail-closed source donor.
const SEALED: [Option<(usize, [u8; 32])>; 3] = [
    Some((6091, [169, 19, 153, 54, 0, 135, 140, 237, 209, 40, 190, 224, 247, 118, 137, 81, 25, 229, 86, 227, 63, 42, 215, 13, 173, 240, 142, 158, 26, 126, 185, 189])),
    Some((13083404, [234, 13, 183, 133, 5, 40, 158, 142, 116, 58, 85, 46, 242, 61, 237, 152, 214, 104, 164, 137, 198, 121, 160, 228, 72, 147, 176, 0, 68, 91, 72, 199])),
    Some((1455509, [168, 199, 81, 145, 186, 142, 247, 164, 87, 32, 130, 72, 80, 214, 76, 244, 67, 69, 155, 48, 188, 83, 121, 171, 128, 126, 184, 62, 38, 20, 136, 63])),
];
pub(crate) fn asset(kind: u32) -> Result<&'static [u8]> {
    let bytes: &[u8] = match kind {
        0 => include_bytes!("mmq_original_group_swiglu.ptx"),
        1 => include_bytes!("mmq_original_group_mul.ptx"),
        2 => include_bytes!("mmq_original_group_fixup.ptx"),
        _ => return Err(Error::InvalidProjectionShape),
    };
    let (size, sha) =
        SEALED[kind as usize].ok_or(Error::InvalidDriverValue("unsealed Original MMQ group"))?;
    if bytes.len() != size
        || bytes.last() != Some(&0)
        || !bytes[..bytes.len() - 1].is_ascii()
        || bytes[..bytes.len() - 1].contains(&0)
        || crate::qwen_ffi::sha256(&bytes[..bytes.len() - 1]) != sha
    {
        return Err(Error::InvalidDriverValue("Original MMQ group asset digest"));
    }
    Ok(bytes)
}
/// EXPERIMENTAL diagnostic (STRA-235): `LELEKA_MMQ_NO_STREAMK=1`, or the existence of the file named by
/// `LELEKA_MMQ_NO_STREAMK_FILE` (checked at every launch, so an A/B can switch arms inside one engine), launches the group MMQ
/// with one block per tile (`grid = tiles`, no stream-K split and no fixup kernel) instead of the stream-K grid of `sms`
/// blocks used when a wave of tiles would be less than 90 % full. Same kernels, same per-tile arithmetic; off by default.
fn no_stream_k() -> bool {
    static FIXED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static FILE: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    static CHECKED: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    static PRESENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    use std::sync::atomic::Ordering::Relaxed;
    if *FIXED.get_or_init(|| std::env::var_os("LELEKA_MMQ_NO_STREAMK").is_some_and(|v| v != "0")) {
        return true;
    }
    let Some(path) = FILE.get_or_init(|| std::env::var_os("LELEKA_MMQ_NO_STREAMK_FILE").map(std::path::PathBuf::from)).as_ref() else {
        return false;
    };
    // the file is looked at most every 250 ms: a stat per launch would slow the launching thread
    let now = CHECKED.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let last = LAST_MS.load(Relaxed);
    if last == u64::MAX || now.saturating_sub(last) >= 250 {
        LAST_MS.store(now, Relaxed);
        PRESENT.store(path.exists(), Relaxed);
    }
    PRESENT.load(Relaxed)
}
/// STRA-235: on an sm_86-class device (not a native sm_120) the group MMQ uses one block per tile unless `LELEKA_MMQ_STREAMK=1`.
/// Needs the owner context current. The stream-K grid of `sms` blocks stays in force on the 5090, bit-identical to before.
fn device_avoids_stream_k() -> bool {
    if std::env::var_os("LELEKA_MMQ_STREAMK").is_some_and(|v| v != "0") {
        return false;
    }
    #[cfg(feature = "sm86")]
    {
        !crate::arch_ptx::native_sm120()
    }
    #[cfg(not(feature = "sm86"))]
    {
        false
    }
}
fn sizes(capacity: u32, sms: u32) -> Result<[usize; 12]> {
    if !(1..=8192).contains(&capacity) || !(1..=4096).contains(&sms) {
        return Err(Error::InvalidProjectionShape);
    }
    let t = capacity as usize;
    let pairs = t.checked_mul(10).ok_or(Error::BudgetExceeded)?;
    Ok([
        t * 10240,
        pairs * 4,
        pairs * 4,
        1057 * 4,
        16 * 1843200 + 4096,
        16 * 921600 + 4096,
        pairs * 1280 * 4,
        pairs * 640 * 4,
        pairs * 8 * 144 + 128 * 144,
        pairs * 20 * 144 + 128 * 144,
        pairs * 2560 * 4,
        sms as usize * 128 * 128 * 4,
    ])
}
/// Actual eager group-bank charge; scratch depends on the real SM count, not a
/// guessed device. This excludes unchanged existing workspace/native owners.
pub fn original_mmq_group_bank_bytes(capacity: u32, sms: u32) -> Result<usize> {
    sizes(capacity, sms)?
        .into_iter()
        .try_fold(0usize, |a, b| a.checked_add(b).ok_or(Error::BudgetExceeded))
}
pub(crate) struct OriginalGroupBank<'ctx> {
    context: &'ctx Context<'ctx>,
    capacity: u32,
    arena_only: bool,
    buffers: [Option<DeviceBuffer<'ctx>>; 12],
    modules: [Option<ffi::ModuleHandle>; 3],
    swiglu: Option<ffi::FunctionHandle>,
    gather: Option<ffi::FunctionHandle>,
    gu_finite: Option<ffi::FunctionHandle>,
    functions: [[Option<ffi::FunctionHandle>; 11]; 7],
    fixups: [[Option<ffi::FunctionHandle>; 11]; 7],
    failed: bool,
    /// sm_86-class device (the sealed sm_120 PTX runs as retargeted companions): launch one block per tile, never the stream-K grid
    /// (STRA-235); `LELEKA_MMQ_STREAMK=1` restores the stream-K grid. Always false on a native sm_120 device.
    avoid_stream_k: bool,
}
impl<'ctx> OriginalGroupBank<'ctx> {
    fn new(
        context: &'ctx Context<'ctx>,
        sms: u32,
        capacity: u32,
        arena_only: bool,
    ) -> Result<Self> {
        for k in 0..3 {
            asset(k)?;
        }
        crate::bringup_trace!("PROBE group bank new: sms={sms} capacity={capacity}");
        let sizes = sizes(capacity, sms)?;
        let charge = if arena_only {
            sizes[TMP]
        } else {
            original_mmq_group_bank_bytes(capacity, sms)?
        };
        if context
            .allocated_bytes()
            .checked_add(charge)
            .and_then(|n| n.checked_add(128 * 1024 * 1024))
            .is_none_or(|n| n > context.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        if context.memory_info()?.0
            < charge
                .checked_add(128 * 1024 * 1024)
                .ok_or(Error::BudgetExceeded)?
        {
            return Err(Error::BudgetExceeded);
        }
        let mut bank = Self {
            context,
            capacity,
            arena_only,
            buffers: std::array::from_fn(|_| None),
            modules: [None; 3],
            swiglu: None,
            gather: None,
            gu_finite: None,
            functions: [[None; 11]; 7],
            fixups: [[None; 11]; 7],
            failed: false,
            avoid_stream_k: false,
        };
        let result = (|| {
            let guard = context.enter()?;
            bank.avoid_stream_k = device_avoids_stream_k();
            let operation = (|| {
                let limit = context.driver.api.mmq_original_group_shared_limit()?;
                for k in 0..3 {
                    bank.modules[k] = Some(context.driver.api.load_mmq_original_group(k as u32)?);
                }
                bank.swiglu = Some(context.driver.api.mmq_original_group_function(
                    bank.modules[0].ok_or(Error::ContextPoisoned)?,
                    0,
                    0,
                    false,
                )?);
                bank.gather = Some(context.driver.api.mmq_original_group_function(
                    bank.modules[0].ok_or(Error::ContextPoisoned)?,
                    1,
                    0,
                    false,
                )?);
                bank.gu_finite = Some(context.driver.api.mmq_original_group_function(
                    bank.modules[0].ok_or(Error::ContextPoisoned)?,
                    2,
                    0,
                    false,
                )?);
                for (i, format) in FORMATS.into_iter().enumerate() {
                    for (j, width) in WIDTHS.into_iter().enumerate() {
                        let shared = shared(format, width);
                        if shared > limit {
                            continue;
                        }
                        let kind = kind(format);
                        crate::bringup_trace!("PROBE group i={i} j={j} kind={kind} width={width} shared={shared} limit={limit}");
                        let f = context.driver.api.mmq_original_group_function(
                            bank.modules[1].ok_or(Error::ContextPoisoned)?,
                            kind,
                            width,
                            false,
                        )?;
                        context.driver.api.mmq_shared(f, shared)?;
                        bank.functions[i][j] = Some(f);
                        bank.fixups[i][j] = Some(context.driver.api.mmq_original_group_function(
                            bank.modules[2].ok_or(Error::ContextPoisoned)?,
                            kind,
                            width,
                            true,
                        )?);
                    }
                    if bank.functions[i].iter().all(Option::is_none) {
                        return Err(Error::UnsupportedProjection);
                    }
                }
                Ok(())
            })();
            if let Err(e) = &operation { crate::bringup_trace!("PROBE group operation err: {e:?}"); }
            let pop = guard.finish();
            if operation.is_err() || pop.is_err() {
                context.poisoned.set(true);
            }
            combine(operation, pop)?;
            // Module residency is not an invented typed charge. Requery actual physical
            // room after the real loads before allocating this complete charged bank.
            let required = charge
                .checked_add(128 * 1024 * 1024)
                .ok_or(Error::BudgetExceeded)?;
            if context.memory_info()?.0 < required
                || context
                    .allocated_bytes()
                    .checked_add(required)
                    .is_none_or(|n| n > context.budget)
            {
                return Err(Error::BudgetExceeded);
            }
            for (i, bytes) in sizes.into_iter().enumerate() {
                if !arena_only || i == TMP {
                    bank.buffers[i] = Some(context.allocate(bytes)?);
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            return combine(Err(e), bank.close());
        }
        Ok(bank)
    }
    fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        self.buffers
            .get(index)
            .and_then(Option::as_ref)
            .ok_or(Error::ContextPoisoned)
    }
    fn handle(
        &self,
        index: usize,
        offset: usize,
        bytes: usize,
        align: u64,
    ) -> Result<ffi::BufferHandle> {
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
    pub(super) fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(|b| b.bytes).sum()
    }
    pub(super) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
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
fn kind(f: MmqFormat) -> u32 {
    match f {
        MmqFormat::Iq3XxsGateUp => 18,
        MmqFormat::Iq2SGateUp => 22,
        MmqFormat::Iq3SGateUp => 21,
        MmqFormat::Iq4XsGateUp => 23,
        MmqFormat::Iq4NlGateUp | MmqFormat::Iq4NlDown => 20,
        MmqFormat::Q2Down => 42,
    }
}
fn shared(f: MmqFormat, j: u32) -> u32 {
    128 * if f == MmqFormat::Iq2SGateUp { 84 } else { 76 } * 4
        + j * 4
        + (j * 144).div_ceil(1024) * 1024
}
fn format_index(f: MmqFormat) -> Result<usize> {
    FORMATS
        .iter()
        .position(|x| *x == f)
        .ok_or(Error::UnsupportedProjection)
}
fn layout(f: MmqFormat, rows: u32, tokens: u32, width: u32) -> Result<Layout> {
    let mut l = f.layout(1)?;
    l.rows = rows;
    l.tokens = tokens;
    l.input = l.columns as usize * tokens as usize * 4;
    l.payload = l.padded_columns as usize / 128 * tokens as usize * 144;
    l.packed = l.payload + 128 * 144;
    l.output = rows as usize * tokens as usize * 4;
    l.raw_weight = rows as usize * l.columns as usize / l.qk as usize * l.block_bytes;
    l.weight = l.raw_weight + 4096;
    l.shared = shared(f, width);
    Ok(l)
}
impl Context<'_> {
    /// Selected Original prompt grouping; old native/verification constructors are unchanged.
    pub fn native_integer_iq3_mmq_original_grouped_workspace(
        &self,
        capacity: u32,
    ) -> Result<MmqWorkspace<'_>> {
        for k in 0..3 {
            asset(k)?;
        }
        let mut owner = self.native_integer_iq3_mmq_original_formats_workspace()?;
        let result = (|| {
            let sms = owner.experiment.as_ref().ok_or(Error::ContextPoisoned)?.sms;
            owner.original_group = Some(OriginalGroupBank::new(self, sms, capacity, false)?);
            Ok(())
        })();
        if let Err(e) = result {
            return combine(Err(e), owner.close());
        }
        Ok(owner)
    }
}
/// A closed borrow of the genuine affine GR product keeps all arena spans
/// alive until the last group drain. No public raw address can implement it.
trait GroupArena {
    fn span(&self, index: usize) -> Result<(ffi::BufferHandle, usize)>;
}
impl GroupArena for crate::OriginalDeviceGrRead<'_, '_, '_> {
    fn span(&self, index: usize) -> Result<(ffi::BufferHandle, usize)> {
        use crate::PrefillPhase as P;
        match index {
            X => self
                .lease()
                .common_span(crate::original_prefill_arena::OriginalPromptSpan::Mixed),
            ROW_IDS => self.lease().span(P::Moe, "src_dev"),
            IDENTITY => self.lease().span(P::Common, "ids_identity"),
            BOUNDS => self.lease().span(P::Common, "bounds_dev"),
            WG => self.lease().span(P::Common, "grp_gu"),
            WD => self.lease().span(P::Common, "grp_d"),
            GU => self.lease().span(P::Moe, "GU"),
            H => self.lease().span(P::Moe, "H"),
            HQ => self.lease().span(P::Moe, "Hq"),
            XQ => self.lease().span(P::Moe, "Xq"),
            D => self.lease().span(P::Moe, "Dm"),
            _ => Err(Error::InvalidProjectionShape),
        }
    }
}
/// Owns the genuine sorted repeated source row IDs and all expert bounds.
/// Every group must stage all actual whole G/U/D owners before numerical use.
pub struct OriginalMmqLayer<'lease, 'ctx> {
    workspace: &'lease mut MmqWorkspace<'ctx>,
    arena: Option<&'lease dyn GroupArena>,
    counts: Vec<u32>,
    bounds: Vec<u32>,
    total: u32,
    next: usize,
    staged: usize,
    formats: Option<[MmqFormat; 3]>,
    completed: bool,
}
impl<'ctx> MmqWorkspace<'ctx> {
    /// Explicit eager selected-factory admission; never silently replaces a bank.
    pub fn enable_original_expert_groups(&mut self, capacity: u32) -> Result<()> {
        self.check()?;
        if self.original_group.is_some() {
            return Err(Error::InvalidProjectionShape);
        }
        let e = self.experiment.as_ref().ok_or(Error::ContextPoisoned)?;
        if e.original_functions.is_none() || e.original_fixups.is_none() {
            return Err(Error::UnsupportedProjection);
        }
        let bank = OriginalGroupBank::new(self.context, e.sms, capacity, false)?;
        self.original_group = Some(bank);
        Ok(())
    }
    /// The physical prefill arena supplies every X/ID/weight/GU/H/Q8/Down span.
    /// Only the actual SM-sized stream-K fixup workspace is separately owned.
    pub fn enable_original_expert_group_arena(&mut self, capacity: u32) -> Result<()> {
        self.check()?;
        if self.original_group.is_some() {
            return Err(Error::InvalidProjectionShape);
        }
        let e = self.experiment.as_ref().ok_or(Error::ContextPoisoned)?;
        if e.original_functions.is_none() || e.original_fixups.is_none() {
            return Err(Error::UnsupportedProjection);
        }
        self.original_group = Some(OriginalGroupBank::new(self.context, e.sms, capacity, true)?);
        Ok(())
    }
    pub fn original_expert_metadata_bytes(&self) -> Result<usize> {
        self.check()?;
        if self.original_group.is_none() {
            return Err(Error::UnsupportedProjection);
        }
        Ok(std::mem::size_of::<OriginalGroupBank<'ctx>>())
    }
    pub fn original_expert_capacity(&self) -> Result<u32> {
        self.check()?;
        Ok(self
            .original_group
            .as_ref()
            .ok_or(Error::UnsupportedProjection)?
            .capacity)
    }
    pub fn prepare_original_expert_layer<'lease>(
        &'lease mut self,
        values: &[f32],
        tokens: u32,
        counts: &[u32],
        sorted_source_rows: &[u32],
    ) -> Result<OriginalMmqLayer<'lease, 'ctx>> {
        self.check()?;
        let bank = self
            .original_group
            .as_ref()
            .ok_or(Error::UnsupportedProjection)?;
        if bank.arena_only
            || tokens == 0
            || tokens > bank.capacity
            || values.len() != tokens as usize * 2560
            || counts.is_empty()
            || counts.len() > 512
            || counts.iter().any(|n| *n == 0 || *n > tokens)
        {
            return Err(Error::InvalidProjectionShape);
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidQ8Activation);
        }
        let total = counts.iter().try_fold(0u32, |a, b| {
            a.checked_add(*b).ok_or(Error::InvalidProjectionShape)
        })?;
        if total
            != tokens
                .checked_mul(10)
                .ok_or(Error::InvalidProjectionShape)?
            || sorted_source_rows.len() != total as usize
            || sorted_source_rows.iter().any(|r| *r >= tokens)
        {
            return Err(Error::InvalidProjectionShape);
        }
        // Every actual source row appears exactly10 times; each expert's columns are
        // strictly increasing. This is transport geometry, not a route certificate.
        let mut uses = Vec::new();
        uses.try_reserve_exact(tokens as usize)
            .map_err(|_| Error::HostAllocation)?;
        uses.resize(tokens as usize, 0u8);
        let mut at = 0;
        for count in counts {
            let rows = &sorted_source_rows[at..at + *count as usize];
            if rows.windows(2).any(|w| w[0] >= w[1]) {
                return Err(Error::InvalidProjectionShape);
            }
            for r in rows {
                uses[*r as usize] = uses[*r as usize]
                    .checked_add(1)
                    .ok_or(Error::InvalidProjectionShape)?;
            }
            at += *count as usize;
        }
        if uses.iter().any(|n| *n != 10) {
            return Err(Error::InvalidProjectionShape);
        }
        let mut owned_counts = Vec::new();
        owned_counts
            .try_reserve_exact(counts.len())
            .map_err(|_| Error::HostAllocation)?;
        owned_counts.extend_from_slice(counts);
        let mut bounds = Vec::new();
        bounds
            .try_reserve_exact(counts.len() + 1)
            .map_err(|_| Error::HostAllocation)?;
        bounds.push(0u32);
        for n in counts {
            bounds.push(
                bounds
                    .last()
                    .copied()
                    .ok_or(Error::InvalidProjectionShape)?
                    + n,
            );
        }
        let mut bound_bytes = bytes((counts.len() + 1 + counts.len().div_ceil(16) * 17) * 4)?;
        for (i, n) in bounds.iter().enumerate() {
            bound_bytes[i * 4..i * 4 + 4].copy_from_slice(&n.to_le_bytes());
        }
        for g in 0..counts.len().div_ceil(16) {
            for i in 0..=16 {
                let n = bounds[(g * 16 + i).min(counts.len())] - bounds[g * 16];
                let at = (counts.len() + 1 + g * 17 + i) * 4;
                bound_bytes[at..at + 4].copy_from_slice(&n.to_le_bytes());
            }
        }
        let mut input = bytes(values.len() * 4)?;
        for (v, d) in values.iter().zip(input.as_chunks_mut::<4>().0) {
            *d = v.to_le_bytes();
        }
        let mut row_ids = bytes(sorted_source_rows.len() * 4)?;
        let mut identity = bytes(sorted_source_rows.len() * 4)?;
        for (i, r) in sorted_source_rows.iter().enumerate() {
            row_ids[i * 4..i * 4 + 4].copy_from_slice(&r.to_le_bytes());
            identity[i * 4..i * 4 + 4].copy_from_slice(&(i as u32).to_le_bytes());
        }
        let bank = self
            .original_group
            .as_mut()
            .ok_or(Error::UnsupportedProjection)?;
        for (index, src) in [
            (X, &input),
            (ROW_IDS, &row_ids),
            (IDENTITY, &identity),
            (BOUNDS, &bound_bytes),
        ] {
            bank.buffers[index]
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .copy_from_range(0, src)?;
        }
        // Actual indexed non-scatter quantization once for T*10 expert-order columns.
        let mut layer = OriginalMmqLayer {
            workspace: self,
            arena: None,
            counts: owned_counts,
            bounds,
            total,
            next: 0,
            staged: 0,
            formats: None,
            completed: false,
        };
        layer.quantize(X, XQ, total, 2560, Some(ROW_IDS))?;
        Ok(layer)
    }
    /// Quantize the real arena Mixed producer directly; no F32 host payload or
    /// per-row upload stands between GR and the indexed Q8 matrix.
    pub fn prepare_original_expert_layer_device<'lease>(
        &'lease mut self,
        read: &'lease crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        counts: &[u32],
        sorted_source_rows: &[u32],
    ) -> Result<OriginalMmqLayer<'lease, 'ctx>> {
        if !read.context_matches(self.context) || read.lease().is_failed() {
            return Err(Error::ContextMismatch);
        }
        let tokens = u32::try_from(read.rows()).map_err(|_| Error::InvalidProjectionShape)?;
        self.check()?;
        let bank = self
            .original_group
            .as_ref()
            .ok_or(Error::UnsupportedProjection)?;
        if !bank.arena_only
            || tokens == 0
            || tokens > bank.capacity
            || counts.is_empty()
            || counts.len() > 512
            || counts.iter().any(|n| *n == 0 || *n > tokens)
        {
            return Err(Error::InvalidProjectionShape);
        }
        let total = counts.iter().try_fold(0u32, |a, b| {
            a.checked_add(*b).ok_or(Error::InvalidProjectionShape)
        })?;
        if total
            != tokens
                .checked_mul(10)
                .ok_or(Error::InvalidProjectionShape)?
            || sorted_source_rows.len() != total as usize
            || sorted_source_rows.iter().any(|r| *r >= tokens)
        {
            return Err(Error::InvalidProjectionShape);
        }
        // Every actual source row appears exactly10 times; each expert's columns are
        // strictly increasing. This is transport geometry, not a route certificate.
        let mut uses = Vec::new();
        uses.try_reserve_exact(tokens as usize)
            .map_err(|_| Error::HostAllocation)?;
        uses.resize(tokens as usize, 0u8);
        let mut at = 0;
        for count in counts {
            let rows = &sorted_source_rows[at..at + *count as usize];
            if rows.windows(2).any(|w| w[0] >= w[1]) {
                return Err(Error::InvalidProjectionShape);
            }
            for r in rows {
                uses[*r as usize] = uses[*r as usize]
                    .checked_add(1)
                    .ok_or(Error::InvalidProjectionShape)?;
            }
            at += *count as usize;
        }
        if uses.iter().any(|n| *n != 10) {
            return Err(Error::InvalidProjectionShape);
        }
        let mut owned_counts = Vec::new();
        owned_counts
            .try_reserve_exact(counts.len())
            .map_err(|_| Error::HostAllocation)?;
        owned_counts.extend_from_slice(counts);
        let mut bounds = Vec::new();
        bounds
            .try_reserve_exact(counts.len() + 1)
            .map_err(|_| Error::HostAllocation)?;
        bounds.push(0u32);
        for n in counts {
            bounds.push(
                bounds
                    .last()
                    .copied()
                    .ok_or(Error::InvalidProjectionShape)?
                    + n,
            );
        }
        let mut bound_bytes = bytes((counts.len() + 1 + counts.len().div_ceil(16) * 17) * 4)?;
        for (i, n) in bounds.iter().enumerate() {
            bound_bytes[i * 4..i * 4 + 4].copy_from_slice(&n.to_le_bytes());
        }
        for g in 0..counts.len().div_ceil(16) {
            for i in 0..=16 {
                let n = bounds[(g * 16 + i).min(counts.len())] - bounds[g * 16];
                let at = (counts.len() + 1 + g * 17 + i) * 4;
                bound_bytes[at..at + 4].copy_from_slice(&n.to_le_bytes());
            }
        }
        let mut row_ids = bytes(sorted_source_rows.len() * 4)?;
        let mut identity = bytes(sorted_source_rows.len() * 4)?;
        for (i, r) in sorted_source_rows.iter().enumerate() {
            row_ids[i * 4..i * 4 + 4].copy_from_slice(&r.to_le_bytes());
            identity[i * 4..i * 4 + 4].copy_from_slice(&(i as u32).to_le_bytes());
        }
        // Every genuine destination span is admitted before the first metadata
        // upload. Source vectors remain alive through the one successful drain.
        let mut destinations = Vec::new();
        destinations
            .try_reserve_exact(3)
            .map_err(|_| Error::HostAllocation)?;
        for (index, src) in [
            (ROW_IDS, &row_ids),
            (IDENTITY, &identity),
            (BOUNDS, &bound_bytes),
        ] {
            let (h, n) = GroupArena::span(read, index)?;
            let h = h.checked_subspan(n, 0, src.len())?;
            h.validate_projection_extent(src.len(), 4)?;
            destinations.push((h, src.as_slice()));
        }
        let guard = self.context.enter()?;
        let mut copy = Ok(());
        for (h, src) in &destinations {
            copy = self.context.driver.api.copy_from(*h, src);
            if copy.is_err() {
                break;
            }
        }
        drop(destinations);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.is_err() || sync.is_err() || pop.is_err() {
            self.context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((row_ids, identity, bound_bytes));
        }
        combine(combine(copy, sync), pop)?;
        // Actual indexed non-scatter quantization once for T*10 expert-order columns.
        let mut layer = OriginalMmqLayer {
            workspace: self,
            arena: Some(read),
            counts: owned_counts,
            bounds,
            total,
            next: 0,
            staged: 0,
            formats: None,
            completed: false,
        };
        let (input, extent) = read
            .lease()
            .common_span(crate::original_prefill_arena::OriginalPromptSpan::Mixed)?;
        let amount = read
            .rows()
            .checked_mul(10240)
            .ok_or(Error::InvalidProjectionShape)?;
        let input = input.checked_subspan(extent, 0, amount)?;
        layer.quantize_device_mixed(input)?;
        Ok(layer)
    }
}
impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {
    fn bank(&self) -> Result<&OriginalGroupBank<'ctx>> {
        self.workspace.check()?;
        self.workspace
            .original_group
            .as_ref()
            .ok_or(Error::UnsupportedProjection)
    }
    fn span(&self, index: usize) -> Result<(ffi::BufferHandle, usize)> {
        let b = self.bank()?;
        if index != TMP {
            if let Some(arena) = self.arena {
                return arena.span(index);
            }
        }
        let owner = b.buffer(index)?;
        Ok((owner.handle.ok_or(Error::ContextPoisoned)?, owner.bytes))
    }
    fn handle(
        &self,
        index: usize,
        offset: usize,
        bytes: usize,
        align: u64,
    ) -> Result<ffi::BufferHandle> {
        let (h, n) = self.span(index)?;
        let group = if self.arena.is_some() && matches!(index, H | D) {
            (self.bounds[self.next] as usize)
                .checked_mul(if index == H { 640 * 4 } else { 2560 * 4 })
                .ok_or(Error::InvalidProjectionShape)?
        } else {
            0
        };
        let h = h.checked_subspan(
            n,
            group
                .checked_add(offset)
                .ok_or(Error::InvalidProjectionShape)?,
            bytes,
        )?;
        h.validate_projection_extent(bytes, align)?;
        Ok(h)
    }
    fn reject_arena_alias(&self, h: ffi::BufferHandle, bytes: usize) -> Result<()> {
        if let Some(arena) = self.arena {
            for index in 0..TMP {
                let (a, n) = arena.span(index)?;
                if h.overlaps(bytes, a, n) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    fn finite(
        &self,
        commands: Vec<QueuedCommand>,
        source: ffi::BufferHandle,
        amount: usize,
        q8: bool,
        label: &'static str,
    ) -> Result<()> {
        let w = &*self.workspace;
        let status = w.handle(STATUS, 4, 4)?;
        let tail = if q8 { 128 * 144 } else { 0 };
        let mut cmds = commands;
        if cmds.len() > 3 {
            return Err(Error::InvalidProjectionShape);
        }
        cmds.push(w.zero_command(STATUS, 4)?);
        cmds.push(QueuedCommand::OriginalHelper(
            w.kernel(1)?,
            ((if q8 { amount * 144 + tail } else { amount * 4 }) / 4) as u32,
            ffi::MmqResidentArguments::finite(
                source,
                status,
                u32::from(q8),
                amount as u32,
                tail as u32,
            ),
        ));
        match w.run_queued(cmds, Some(status))? {
            0 => Ok(()),
            1 | 3 if q8 => Err(Error::InvalidQ8Activation),
            2 if q8 => Err(Error::InvalidDriverValue("Original grouped Q8 tail")),
            1 => Err(Error::NonFiniteMmqOutput(label)),
            _ => Err(Error::InvalidDriverValue("Original grouped finite status")),
        }
    }
    fn quantize(
        &self,
        input: usize,
        packed: usize,
        tokens: u32,
        columns: u32,
        ids: Option<usize>,
    ) -> Result<()> {
        let b = self.bank()?;
        let f = if columns == 2560 {
            MmqFormat::Iq3XxsGateUp
        } else {
            MmqFormat::Iq4NlDown
        };
        let l = layout(f, if columns == 2560 { 1280 } else { 2560 }, tokens, 64)?;
        let ih = self.handle(
            input,
            0,
            if ids.is_some() {
                b.capacity as usize * 10240
            } else {
                l.input
            },
            16,
        )?;
        let qh = self.handle(packed, 0, l.packed, 16)?;
        let mut cmds = commands()?;
        cmds.push(QueuedCommand::OriginalHelper(
            self.workspace.kernel(0)?,
            (l.packed / 4) as u32,
            ffi::MmqResidentArguments::zero(qh, (l.packed / 4) as u32),
        ));
        let id_handle = ids
            .map(|i| self.handle(i, 0, tokens as usize * 4, 4))
            .transpose()?;
        let args = ffi::MmqQuantArguments::original_indexed(ih, id_handle, qh, l);
        cmds.push(QueuedCommand::Quantize(
            self.workspace
                .experiment
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .quantizer
                .ok_or(Error::ContextPoisoned)?,
            l,
            args,
        ));
        self.finite(cmds, qh, l.payload / 144, true, "Q8")
    }
    fn quantize_device_mixed(&self, input: ffi::BufferHandle) -> Result<()> {
        let b = self.bank()?;
        let l = layout(MmqFormat::Iq3XxsGateUp, 1280, self.total, 64)?;
        let qh = self.handle(XQ, 0, l.packed, 16)?;
        let ids = self.handle(ROW_IDS, 0, self.total as usize * 4, 4)?;
        let mut cmds = commands()?;
        cmds.push(QueuedCommand::OriginalHelper(
            self.workspace.kernel(0)?,
            (l.packed / 4) as u32,
            ffi::MmqResidentArguments::zero(qh, (l.packed / 4) as u32),
        ));
        cmds.push(QueuedCommand::Quantize(
            self.workspace
                .experiment
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .quantizer
                .ok_or(Error::ContextPoisoned)?,
            l,
            ffi::MmqQuantArguments::original_indexed(input, Some(ids), qh, l),
        ));
        self.finite(cmds, qh, l.payload / 144, true, "Q8")
    }
    pub fn stage_expert(
        &mut self,
        formats: [MmqFormat; 3],
        raw: [&DeviceBuffer<'_>; 3],
    ) -> Result<()> {
        let n = (self.counts.len() - self.next).min(16);
        if self.completed || self.staged >= n {
            return Err(Error::InvalidProjectionShape);
        }
        if formats[0] != formats[1]
            || !FORMATS[..5].contains(&formats[0])
            || !FORMATS[5..].contains(&formats[2])
            || self.formats.is_some_and(|f| f != formats)
        {
            return Err(Error::UnsupportedProjection);
        }
        let b = self.bank()?;
        let gu = formats[0].layout(1)?;
        let down = formats[2].layout(1)?;
        let wh = self.handle(WG, self.staged * gu.raw_weight * 2, gu.raw_weight * 2, 4)?;
        let dh = self.handle(WD, self.staged * down.raw_weight, down.raw_weight, 4)?;
        let mut handles = [None; 3];
        for (i, source) in raw.into_iter().enumerate() {
            let expected = if i < 2 {
                gu.raw_weight
            } else {
                down.raw_weight
            };
            let alignment = if formats[i] == MmqFormat::Iq4XsGateUp {
                4
            } else {
                2
            };
            if source.bytes != expected {
                return Err(Error::InvalidProjectionShape);
            }
            if !std::ptr::eq(b.context, source.context) {
                return Err(Error::ContextMismatch);
            }
            let h = source.handle.ok_or(Error::ContextPoisoned)?;
            h.validate_projection_extent(expected, alignment)?;
            for prior in raw.iter().take(i) {
                if h.overlaps(
                    expected,
                    prior.handle.ok_or(Error::ContextPoisoned)?,
                    prior.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for owner in b
                .buffers
                .iter()
                .chain(self.workspace.buffers.iter())
                .flatten()
            {
                if h.overlaps(
                    expected,
                    owner.handle.ok_or(Error::ContextPoisoned)?,
                    owner.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            self.reject_arena_alias(h, expected)?;
            handles[i] = Some(h);
        }
        let raw = [
            handles[0].ok_or(Error::ContextPoisoned)?,
            handles[1].ok_or(Error::ContextPoisoned)?,
            handles[2].ok_or(Error::ContextPoisoned)?,
        ];
        self.stage_raw(formats, raw)
    }

    fn stage_raw(&mut self, formats: [MmqFormat; 3], raw: [ffi::BufferHandle; 3]) -> Result<()> {
        let n = (self.counts.len() - self.next).min(16);
        if self.completed || self.staged >= n {
            return Err(Error::InvalidProjectionShape);
        }
        if formats[0] != formats[1]
            || !FORMATS[..5].contains(&formats[0])
            || !FORMATS[5..].contains(&formats[2])
            || self.formats.is_some_and(|f| f != formats)
        {
            return Err(Error::UnsupportedProjection);
        }
        let b = self.bank()?;
        let gu = formats[0].layout(1)?;
        let down = formats[2].layout(1)?;
        let wh = self.handle(WG, self.staged * gu.raw_weight * 2, gu.raw_weight * 2, 4)?;
        let dh = self.handle(WD, self.staged * down.raw_weight, down.raw_weight, 4)?;
        for (i, h) in raw.iter().enumerate() {
            let amount = if i < 2 {
                gu.raw_weight
            } else {
                down.raw_weight
            };
            h.validate_projection_extent(amount, 16)?;
            for (j, prior) in raw.iter().take(i).enumerate() {
                let prior_amount = if j < 2 {
                    gu.raw_weight
                } else {
                    down.raw_weight
                };
                if h.overlaps(amount, *prior, prior_amount) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for owner in b
                .buffers
                .iter()
                .chain(self.workspace.buffers.iter())
                .flatten()
            {
                if h.overlaps(
                    amount,
                    owner.handle.ok_or(Error::ContextPoisoned)?,
                    owner.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        for (i, h) in raw.iter().enumerate() {
            self.reject_arena_alias(
                *h,
                if i < 2 {
                    gu.raw_weight
                } else {
                    down.raw_weight
                },
            )?;
        }
        // All admitted formats have real 16-byte-aligned lengths/owners. This is
        // exactly Original gather_native's copy16 branch, not three host-staged copies.
        wh.validate_projection_extent(gu.raw_weight * 2, 16)?;
        dh.validate_projection_extent(down.raw_weight, 16)?;
        for (h, bytes) in [
            (raw[0], gu.raw_weight),
            (raw[1], gu.raw_weight),
            (raw[2], down.raw_weight),
        ] {
            h.validate_projection_extent(bytes, 16)?;
        }
        let mut commands = commands()?;
        commands.push(QueuedCommand::OriginalGather(
            b.gather.ok_or(Error::ContextPoisoned)?,
            ((gu.raw_weight * 2 + down.raw_weight) / 16) as u32,
            ffi::MmqOriginalGatherArguments::new(raw, wh, dh, gu.raw_weight, down.raw_weight),
        ));
        self.workspace.run_queued(commands, None)?;
        self.formats = Some(formats);
        self.staged += 1;
        Ok(())
    }
    /// Gather actual registered immutable source slices. No raw address or
    /// fabricated DeviceBuffer can be supplied by the runtime caller.
    pub fn stage_expert_retained(
        &mut self,
        formats: [MmqFormat; 3],
        bank: &crate::MappedExpertBank<'ctx>,
        spans: &[leleka_model_format::qwen4exp::ResidentExpertBankSpan; 3],
    ) -> Result<()> {
        if !bank.cache_context_matches(self.workspace.context) || !bank.eligible(spans) {
            return Err(Error::ContextMismatch);
        }
        let gu = formats[0].layout(1)?;
        let down = formats[2].layout(1)?;
        for (i, span) in spans.iter().enumerate() {
            if span.raw_kind() != kind(formats[i])
                || span.bytes().len()
                    != if i < 2 {
                        gu.raw_weight
                    } else {
                        down.raw_weight
                    }
            {
                return Err(Error::InvalidProjectionShape);
            }
        }
        let handles = [
            bank.retained_span_handle(&spans[0])?,
            bank.retained_span_handle(&spans[1])?,
            bank.retained_span_handle(&spans[2])?,
        ];
        // stage_raw performs an actual full gather drain before releasing this bank borrow.
        self.stage_raw(formats, handles)
    }
    /// Only a completed real cache prefix inside this affine prompt arena is
    /// eligible. Lent/scratch bytes remain misses; the cache owner cannot refill
    /// them while the prompt rows hold its allocation's mutable tail loan.
    pub fn stage_expert_from_prompt_cache(
        &mut self,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        layer: usize,
        expert: usize,
        formats: [MmqFormat; 3],
    ) -> Result<bool> {
        if !read.context_matches(self.workspace.context) {
            return Err(Error::ContextMismatch);
        }
        let Some((blob, extent)) = read.lease().cache_expert_span(layer, expert)? else {
            return Ok(false);
        };
        let gu = formats[0].layout(1)?;
        let down = formats[2].layout(1)?;
        let amount = gu
            .raw_weight
            .checked_mul(2)
            .and_then(|n| n.checked_add(down.raw_weight))
            .ok_or(Error::InvalidProjectionShape)?;
        if amount > extent {
            return Err(Error::InvalidProjectionShape);
        }
        self.stage_raw(
            formats,
            [
                blob.checked_subspan(extent, 0, gu.raw_weight)?,
                blob.checked_subspan(extent, gu.raw_weight, gu.raw_weight)?,
                blob.checked_subspan(extent, gu.raw_weight * 2, down.raw_weight)?,
            ],
        )?;
        Ok(true)
    }

    fn project(
        &self,
        format: MmqFormat,
        weights: usize,
        packed: usize,
        out: usize,
        down: bool,
        width: u32,
    ) -> Result<()> {
        let b = self.bank()?;
        let experts = self.staged as u32;
        let nr = self.bounds[self.next + self.staged] - self.bounds[self.next];
        let rows = if down { 2560 } else { 1280 };
        let tokens = if down { nr } else { self.total };
        let l = layout(format, rows, tokens, width)?;
        let fi = format_index(format)?;
        let ti = WIDTHS
            .iter()
            .position(|j| *j == width)
            .ok_or(Error::UnsupportedProjection)?;
        let f = b.functions[fi][ti].ok_or(Error::UnsupportedProjection)?;
        let fix = b.fixups[fi][ti].ok_or(Error::UnsupportedProjection)?;
        let maxr = self.counts[self.next..self.next + self.staged]
            .iter()
            .copied()
            .max()
            .ok_or(Error::InvalidProjectionShape)?;
        let ntx = maxr.div_ceil(width);
        let tiles = (rows / 128)
            .checked_mul(ntx)
            .and_then(|n| n.checked_mul(experts))
            .ok_or(Error::InvalidProjectionShape)?;
        if tiles
            .checked_mul(l.columns / l.qk)
            .is_none_or(|n| n >= 1 << 30)
        {
            return Err(Error::InvalidProjectionShape);
        }
        let sms = self
            .workspace
            .experiment
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .sms;
        let efficiency = 100 * tiles / (sms * tiles.div_ceil(sms));
        let grid = if efficiency >= 90 || no_stream_k() || b.avoid_stream_k { tiles } else { sms };
        let needs_fix = !tiles.is_multiple_of(grid);
        let wh = self.handle(weights, 0, l.raw_weight * experts as usize + 4096, 4)?;
        let ph = self.handle(packed, 0, l.packed, 16)?;
        let oh = self.handle(out, 0, l.output, 4)?;
        let ids = self.handle(IDENTITY, 0, tokens as usize * 4, 4)?;
        let offset = if down {
            self.counts.len() + 1 + (self.next / 16) * 17
        } else {
            self.next
        };
        let bounds = self.handle(BOUNDS, offset * 4, (experts as usize + 1) * 4, 4)?;
        let tmp = if needs_fix {
            Some(self.handle(TMP, 0, grid as usize * width as usize * 128 * 4, 4)?)
        } else {
            None
        };
        let mut cmds = commands()?;
        cmds.push(QueuedCommand::Project(
            f,
            l,
            grid,
            ffi::MmqArguments::original_group(
                wh, ph, ids, bounds, oh, tmp, l, experts, maxr, width,
            ),
        ));
        if let Some(tmp) = tmp {
            cmds.push(QueuedCommand::Fixup(
                fix,
                grid,
                ffi::MmqFixupArguments::original_group(
                    ids, bounds, oh, tmp, l, experts, maxr, width,
                ),
            ));
        }
        let source = if down {
            oh
        } else {
            self.handle(
                out,
                self.bounds[self.next] as usize * 1280 * 4,
                nr as usize * 1280 * 4,
                4,
            )?
        };
        if down {
            self.finite(cmds, source, nr as usize * 2560, false, "Down")
        } else {
            // Same complete exponent scan with separate role bits. Gate outranks Up
            // after the one successful GU/fixup drain, without introducing a D2H failure
            // during numerical arbitration. All nr*1280 real words are inspected.
            let status = self.workspace.handle(STATUS, 4, 4)?;
            cmds.push(self.workspace.zero_command(STATUS, 4)?);
            cmds.push(QueuedCommand::OriginalHelper(
                b.gu_finite.ok_or(Error::ContextPoisoned)?,
                nr * 1280,
                ffi::MmqResidentArguments::finite(source, status, 0, nr * 1280, 0),
            ));
            match self.workspace.run_queued(cmds, Some(status))? {
                0 => Ok(()),
                1 | 3 => Err(Error::NonFiniteMmqOutput("Gate")),
                2 => Err(Error::NonFiniteMmqOutput("Up")),
                _ => Err(Error::InvalidDriverValue("Original GU finite witness")),
            }
        }
    }
    fn width(&self, format: MmqFormat) -> Result<u32> {
        let maxr = self.counts[self.next..self.next + self.staged]
            .iter()
            .copied()
            .max()
            .ok_or(Error::InvalidProjectionShape)?;
        let i = format_index(format)?;
        let b = self.bank()?;
        let mut best = None;
        let mut tiles = u32::MAX;
        for (j, width) in WIDTHS.into_iter().enumerate() {
            if tiles <= 1 {
                break;
            }
            if b.functions[i][j].is_none() {
                continue;
            }
            let n = maxr.div_ceil(width);
            if n < tiles {
                best = Some(width);
                tiles = n;
            }
        }
        best.ok_or(Error::UnsupportedProjection)
    }
    pub fn run_group<'a>(&'a mut self) -> Result<OriginalMmqOutput<'a, 'layer, 'ctx>> {
        if self.completed
            || self.staged == 0
            || self.staged != (self.counts.len() - self.next).min(16)
        {
            return Err(Error::InvalidProjectionShape);
        }
        let formats = self.formats.ok_or(Error::InvalidProjectionShape)?;
        let nr = self.bounds[self.next + self.staged] - self.bounds[self.next];
        let b = self.bank()?;
        let mut zeros = commands()?;
        for (index, bytes) in [
            (WG, formats[0].layout(1)?.raw_weight * 2 * self.staged),
            (WD, formats[2].layout(1)?.raw_weight * self.staged),
        ] {
            let h = self.handle(index, bytes, 4096, 4)?;
            zeros.push(QueuedCommand::OriginalHelper(
                self.workspace.kernel(0)?,
                1024,
                ffi::MmqResidentArguments::zero(h, 1024),
            ));
        }
        self.workspace.run_queued(zeros, None)?;
        self.project(formats[0], WG, XQ, GU, false, self.width(formats[0])?)?;
        let b = self.bank()?;
        let gu = self.handle(
            GU,
            self.bounds[self.next] as usize * 1280 * 4,
            nr as usize * 1280 * 4,
            4,
        )?;
        let h = self.handle(H, 0, nr as usize * 640 * 4, 4)?;
        let mut cmds = commands()?;
        cmds.push(QueuedCommand::OriginalSwiglu(
            b.swiglu.ok_or(Error::ContextPoisoned)?,
            nr,
            ffi::MmqOriginalSwigluArguments::new(gu, h, nr),
        ));
        self.finite(cmds, h, nr as usize * 640, false, "SwiGLU")?;
        self.quantize(H, HQ, nr, 640, None)?;
        self.project(formats[2], WD, HQ, D, true, self.width(formats[2])?)?;
        self.completed = true;
        Ok(OriginalMmqOutput { layer: self })
    }
    pub fn finish_group(&mut self) -> Result<()> {
        if !self.completed
            || self.staged != (self.counts.len() - self.next).min(16)
            || self.staged == 0
        {
            return Err(Error::InvalidProjectionShape);
        }
        // Called only after the affine output loan drops. Numerical outputs cannot
        // survive the next staged group through an external ready handle.
        self.next += self.staged;
        self.staged = 0;
        self.formats = None;
        self.completed = false;
        Ok(())
    }
    pub fn finish(self) -> Result<()> {
        if self.next != self.counts.len() || self.staged != 0 {
            Err(Error::InvalidProjectionShape)
        } else {
            Ok(())
        }
    }
}
pub struct OriginalMmqOutput<'lease, 'layer, 'ctx> {
    layer: &'lease mut OriginalMmqLayer<'layer, 'ctx>,
}
impl OriginalMmqOutput<'_, '_, '_> {
    /// Copy the complete finite group contiguously into Original's expert-order
    /// Dm arena. The later literal slot_dev combine follows the authentic route.
    pub fn copy_group_down_to_prompt(
        &self,
        read: &crate::OriginalDeviceGrRead<'_, '_, '_>,
    ) -> Result<()> {
        let layer = &*self.layer;
        let bank = layer.bank()?;
        if !read.context_matches(bank.context) || read.rows() as u32 != layer.total / 10 {
            return Err(Error::ContextMismatch);
        }
        let (dm, extent) = read.lease().span(crate::PrefillPhase::Moe, "Dm")?;
        let start = layer.bounds[layer.next] as usize;
        let count = (layer.bounds[layer.next + layer.staged] - layer.bounds[layer.next]) as usize;
        let bytes = count
            .checked_mul(10240)
            .ok_or(Error::InvalidProjectionShape)?;
        let source = layer.handle(D, 0, bytes, 4)?;
        let destination = dm.checked_subspan(
            extent,
            start
                .checked_mul(10240)
                .ok_or(Error::InvalidProjectionShape)?,
            bytes,
        )?;
        if layer.arena.is_some() {
            // The grouped Down kernel already wrote the genuine expert-order Dm span.
            // Exact address equality is checked; no redundant DtoD copy is introduced.
            if source.qwen_address() != destination.qwen_address() {
                return Err(Error::InvalidProjectionShape);
            }
            return Ok(());
        }
        if source.overlaps(bytes, destination, bytes) {
            return Err(Error::OutputAliasesInput);
        }
        let guard = bank.context.enter()?;
        let copy = bank
            .context
            .driver
            .api
            .copy_original_down_group(destination, source, bytes);
        let sync = bank.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.is_err() || sync.is_err() || pop.is_err() {
            bank.context.poisoned.set(true);
        }
        combine(combine(copy, sync), pop)
    }

    pub fn copy_expert_down_columns_to_slots(
        &self,
        expert: usize,
        copies: &mut [(u32, &mut DeviceBuffer<'_>, u32)],
    ) -> Result<()> {
        let layer = &*self.layer;
        let b = layer.bank()?;
        if expert >= layer.staged || copies.is_empty() {
            return Err(Error::InvalidProjectionShape);
        }
        let start = layer.bounds[layer.next + expert] - layer.bounds[layer.next];
        let count = layer.counts[layer.next + expert];
        let source = layer.handle(
            D,
            0,
            (layer.bounds[layer.next + layer.staged] - layer.bounds[layer.next]) as usize * 10240,
            4,
        )?;
        let mut handles = Vec::new();
        handles
            .try_reserve_exact(copies.len())
            .map_err(|_| Error::HostAllocation)?;
        for (column, dest, slot) in copies.iter() {
            if *column >= count || *slot >= 10 || dest.bytes != 102400 {
                return Err(Error::InvalidProjectionShape);
            }
            if !std::ptr::eq(b.context, dest.context) {
                return Err(Error::ContextMismatch);
            }
            let dh = dest.handle.ok_or(Error::ContextPoisoned)?;
            dh.validate_projection_extent(dest.bytes, 4)?;
            for prior in &handles {
                let (whole, _, _): &(ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle) =
                    prior;
                if whole.overlaps(102400, dh, 102400) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for owner in b
                .buffers
                .iter()
                .chain(layer.workspace.buffers.iter())
                .flatten()
            {
                if dh.overlaps(
                    dest.bytes,
                    owner.handle.ok_or(Error::ContextPoisoned)?,
                    owner.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            handles.push((
                dh,
                dh.moe_down_slot(*slot)?,
                source.checked_subspan(
                    (layer.bounds[layer.next + layer.staged] - layer.bounds[layer.next]) as usize
                        * 10240,
                    (start + column) as usize * 10240,
                    10240,
                )?,
            ));
        }
        if copies.windows(2).any(|w| w[0].0 >= w[1].0) {
            return Err(Error::InvalidProjectionShape);
        }
        let guard = b.context.enter()?;
        let mut copy = Ok(());
        for (_, target, source) in &handles {
            copy = b.context.driver.api.copy_moe_down(*target, *source);
            if copy.is_err() {
                break;
            }
        }
        let sync = b.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.is_err() || sync.is_err() || pop.is_err() {
            b.context.poisoned.set(true);
        }
        combine(combine(copy, sync), pop)
    }
}

// Additive literal Original stream/event adapter. Old synchronous APIs above
// remain whole-byte unchanged, including their original default finite errors.
#[path = "mmq_original_ring.rs"]
mod copy_ring;
pub use copy_ring::OriginalMmqCopySchedule;
pub(crate) use copy_ring::prefetch_point;
impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {
    /// Execute the actual ascending expert layer through Original's copy ring.
    /// The actual read/arena and registered bank remain retained until BOTH stream
    /// drains; no Down product is published before every whole numerical guard.
    pub fn execute_original_copy_ring(
        &mut self,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        layer: usize,
        schedule: &mut OriginalMmqCopySchedule<'ctx>,
        bank: std::rc::Rc<crate::MappedExpertBank<'ctx>>,
        formats: [MmqFormat; 3],
        sources: &[[leleka_model_format::qwen4exp::ResidentExpertBankSpan; 3]],
    ) -> Result<()> {
        use crate::ffi::original_enqueue::Command;
        if self.next != 0
            || self.staged != 0
            || self.completed
            || self.formats.is_some()
            || sources.len() != self.counts.len()
            || self.arena.is_none()
            || !read.context_matches(self.workspace.context)
            || read.rows() as u32 != self.total / 10
        {
            return Err(Error::InvalidProjectionShape);
        }
        // Require the SAME genuine producer's group spans. A different arena with
        // identical shapes is not a substitute for this layer's affine Mixed source.
        for index in 0..TMP {
            let (a, n) = self.span(index)?;
            let (b, m) = GroupArena::span(read, index)?;
            if n != m || a.qwen_address() != b.qwen_address() {
                return Err(Error::ContextMismatch);
            }
        }
        let groups = self.counts.len().div_ceil(16);
        let mut ring = copy_ring::Ring::new(
            self.workspace.context,
            read,
            layer,
            schedule,
            bank,
            formats,
            sources,
            groups,
        )?;
        let operation = (|| {
            // The actual carved ring size determines the literal STAGE-1 lookahead.
            let stages = read.lease().copy_ring_slots()?;
            let lookahead = stages - 1;
            let mut staged = 0usize;
            for j in 0..sources.len() {
                while staged < sources.len() && staged <= j + lookahead {
                    ring.stage_one(staged, formats)?;
                    staged += 1;
                }
                let b = self.bank()?;
                let gu = formats[0].layout(1)?.raw_weight;
                let down = formats[2].layout(1)?.raw_weight;
                let wh = self.handle(WG, self.staged * gu * 2, gu * 2, 16)?;
                let dh = self.handle(WD, self.staged * down, down, 16)?;
                ring.gather(j, formats, b.gather.ok_or(Error::ContextPoisoned)?, wh, dh)?;
                self.formats = Some(formats);
                self.staged += 1;
                if self.staged < 16 && j + 1 < sources.len() {
                    continue;
                }
                let group = self.next / 16;
                let nr = self.bounds[self.next + self.staged] - self.bounds[self.next];
                for stage in 0..4 {
                    let flag = ring.flag(group, stage)?;
                    ring.enqueue(Command::Helper(
                        self.workspace.kernel(0)?,
                        1,
                        ffi::MmqResidentArguments::zero(flag, 1),
                    ))?;
                }
                for (index, bytes) in [(WG, gu * 2 * self.staged), (WD, down * self.staged)] {
                    let h = self.handle(index, bytes, 4096, 4)?;
                    ring.enqueue(Command::Helper(
                        self.workspace.kernel(0)?,
                        1024,
                        ffi::MmqResidentArguments::zero(h, 1024),
                    ))?;
                }
                self.enqueue_ring_project(
                    &mut ring,
                    formats[0],
                    WG,
                    XQ,
                    GU,
                    false,
                    self.width(formats[0])?,
                )?;
                let b = self.bank()?;
                let gu_source = self.handle(
                    GU,
                    self.bounds[self.next] as usize * 1280 * 4,
                    nr as usize * 1280 * 4,
                    4,
                )?;
                let gu_flag = ring.flag(group, 0)?;
                ring.enqueue(Command::Helper(
                    b.gu_finite.ok_or(Error::ContextPoisoned)?,
                    nr * 1280,
                    ffi::MmqResidentArguments::finite(gu_source, gu_flag, 0, nr * 1280, 0),
                ))?;
                let h = self.handle(H, 0, nr as usize * 640 * 4, 4)?;
                ring.enqueue(Command::Swiglu(
                    b.swiglu.ok_or(Error::ContextPoisoned)?,
                    nr,
                    ffi::MmqOriginalSwigluArguments::new(gu_source, h, nr),
                ))?;
                let h_flag = ring.flag(group, 1)?;
                ring.enqueue(Command::Helper(
                    self.workspace.kernel(1)?,
                    nr * 640,
                    ffi::MmqResidentArguments::finite(h, h_flag, 0, nr * 640, 0),
                ))?;
                let ql = layout(MmqFormat::Iq4NlDown, 2560, nr, 64)?;
                let q = self.handle(HQ, 0, ql.packed, 16)?;
                ring.enqueue(Command::Helper(
                    self.workspace.kernel(0)?,
                    (ql.packed / 4) as u32,
                    ffi::MmqResidentArguments::zero(q, (ql.packed / 4) as u32),
                ))?;
                ring.enqueue(Command::Quantize(
                    self.workspace
                        .experiment
                        .as_ref()
                        .ok_or(Error::ContextPoisoned)?
                        .quantizer
                        .ok_or(Error::ContextPoisoned)?,
                    ql,
                    ffi::MmqQuantArguments::original_indexed(h, None, q, ql),
                ))?;
                let q_flag = ring.flag(group, 2)?;
                ring.enqueue(Command::Helper(
                    self.workspace.kernel(1)?,
                    (ql.packed / 4) as u32,
                    ffi::MmqResidentArguments::finite(
                        q,
                        q_flag,
                        1,
                        (ql.payload / 144) as u32,
                        (128 * 144) as u32,
                    ),
                ))?;
                self.enqueue_ring_project(
                    &mut ring,
                    formats[2],
                    WD,
                    HQ,
                    D,
                    true,
                    self.width(formats[2])?,
                )?;
                let d = self.handle(D, 0, nr as usize * 2560 * 4, 4)?;
                let d_flag = ring.flag(group, 3)?;
                ring.enqueue(Command::Helper(
                    self.workspace.kernel(1)?,
                    nr * 2560,
                    ffi::MmqResidentArguments::finite(d, d_flag, 0, nr * 2560, 0),
                ))?;
                // These are private enqueue cursors, NOT ready/finite publication. All
                // group flags remain independently owned until the final genuine drain.
                self.next += self.staged;
                self.staged = 0;
                self.formats = None;
            }
            let flags = ring.finish_statuses()?;
            for group in flags.chunks_exact(16) {
                let words = group.as_chunks::<4>().0;
                let gu = u32::from_le_bytes(words[0]);
                let h = u32::from_le_bytes(words[1]);
                let q = u32::from_le_bytes(words[2]);
                let down = u32::from_le_bytes(words[3]);
                match gu {
                    0 => {}
                    1 | 3 => return Err(Error::NonFiniteMmqOutput("Gate")),
                    2 => return Err(Error::NonFiniteMmqOutput("Up")),
                    _ => return Err(Error::InvalidDriverValue("Original GU finite witness")),
                }
                match h {
                    0 => {}
                    1 => return Err(Error::NonFiniteMmqOutput("SwiGLU")),
                    _ => return Err(Error::InvalidDriverValue("Original grouped finite status")),
                }
                match q {
                    0 => {}
                    1 | 3 => return Err(Error::InvalidQ8Activation),
                    2 => return Err(Error::InvalidDriverValue("Original grouped Q8 tail")),
                    _ => return Err(Error::InvalidDriverValue("Original grouped finite status")),
                }
                match down {
                    0 => {}
                    1 => return Err(Error::NonFiniteMmqOutput("Down")),
                    _ => return Err(Error::InvalidDriverValue("Original grouped finite status")),
                }
            }
            Ok(())
        })();
        let close = ring.close();
        if operation.is_err() || close.is_err() {
            // A failed layer cannot masquerade as a completed output or resume midway.
            // Numeric refusal does not poison Context; caller must discard this lease.
            self.next = 0;
            self.completed = true;
        }
        combine(operation, close)
    }
    fn enqueue_ring_project(
        &self,
        ring: &mut copy_ring::Ring<'_, 'ctx>,
        format: MmqFormat,
        weights: usize,
        packed: usize,
        out: usize,
        down: bool,
        width: u32,
    ) -> Result<()> {
        use crate::ffi::original_enqueue::Command;
        let b = self.bank()?;
        let experts = self.staged as u32;
        let nr = self.bounds[self.next + self.staged] - self.bounds[self.next];
        let rows = if down { 2560 } else { 1280 };
        let tokens = if down { nr } else { self.total };
        let l = layout(format, rows, tokens, width)?;
        let fi = format_index(format)?;
        let ti = WIDTHS
            .iter()
            .position(|j| *j == width)
            .ok_or(Error::UnsupportedProjection)?;
        let f = b.functions[fi][ti].ok_or(Error::UnsupportedProjection)?;
        let fix = b.fixups[fi][ti].ok_or(Error::UnsupportedProjection)?;
        let maxr = self.counts[self.next..self.next + self.staged]
            .iter()
            .copied()
            .max()
            .ok_or(Error::InvalidProjectionShape)?;
        let ntx = maxr.div_ceil(width);
        let tiles = (rows / 128)
            .checked_mul(ntx)
            .and_then(|n| n.checked_mul(experts))
            .ok_or(Error::InvalidProjectionShape)?;
        if tiles
            .checked_mul(l.columns / l.qk)
            .is_none_or(|n| n >= 1 << 30)
        {
            return Err(Error::InvalidProjectionShape);
        }
        let sms = self
            .workspace
            .experiment
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .sms;
        let efficiency = 100 * tiles / (sms * tiles.div_ceil(sms));
        let grid = if efficiency >= 90 || no_stream_k() || b.avoid_stream_k { tiles } else { sms };
        let needs_fix = !tiles.is_multiple_of(grid);
        let wh = self.handle(weights, 0, l.raw_weight * experts as usize + 4096, 4)?;
        let ph = self.handle(packed, 0, l.packed, 16)?;
        let oh = self.handle(out, 0, l.output, 4)?;
        let ids = self.handle(IDENTITY, 0, tokens as usize * 4, 4)?;
        let offset = if down {
            self.counts.len() + 1 + (self.next / 16) * 17
        } else {
            self.next
        };
        let bounds = self.handle(BOUNDS, offset * 4, (experts as usize + 1) * 4, 4)?;
        let tmp = if needs_fix {
            Some(self.handle(TMP, 0, grid as usize * width as usize * 128 * 4, 4)?)
        } else {
            None
        };
        ring.enqueue(Command::Project(
            f,
            l,
            grid,
            ffi::MmqArguments::original_group(
                wh, ph, ids, bounds, oh, tmp, l, experts, maxr, width,
            ),
        ))?;
        if let Some(tmp) = tmp {
            ring.enqueue(Command::Fixup(
                fix,
                grid,
                ffi::MmqFixupArguments::original_group(
                    ids, bounds, oh, tmp, l, experts, maxr, width,
                ),
            ))?;
        }
        Ok(())
    }
}

// Closed global issuer consumer. Old per-layer/synchronous producers unchanged.
#[path = "mmq_original_stream_all.rs"]
mod stream_all_mmq;

#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[path = "mmq_original_group_stress_gpu.rs"]
mod stress_gpu;
