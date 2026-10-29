//! Literal MtpDrafter::record_forward(full=false), groups <= actual max_t.
//! Private child of Original prefill. K/V, Q8 scratch and mapped host are the
//! actual MtpOriginalInt8 owner; no half-cache or batch-GEMM substitution.
use super::*;
#[allow(unsafe_code)]
#[path = "mtp_original_scalar_ffi.rs"]
mod scalar_abi;
use crate::{
    OriginalGpuStream, OriginalGraphKey, OriginalGraphRegistry, OriginalGraphResources,
    OriginalStreamKind,
};
use scalar_abi::{Arg, Arguments, Module};
#[path = "mtp_original_scalar_weights.rs"]
mod retained_weights;
pub use retained_weights::OriginalMtpRetainedScalarWeights;
#[allow(unsafe_code)]
#[path = "mtp_original_scalar_mapped.rs"]
mod mapped_records;
use std::cell::RefCell;
#[allow(unsafe_code)]
#[path = "mtp_original_physical_layout.rs"]
mod physical_layout;
struct OriginalLayoutSetup<'ctx> {
    layout: physical_layout::Layout,
    bank: Rc<DeviceBuffer<'ctx>>,
    mapped: Rc<RefCell<physical_layout::Records>>,
}
struct GraphResources<'ctx> {
    context: &'ctx Context<'ctx>,
    modules: [Rc<Module>; 6],
    scratch: Rc<DeviceBuffer<'ctx>>,
    records: Rc<DeviceBuffer<'ctx>>,
    status: Rc<DeviceBuffer<'ctx>>,
    mapped: Rc<RefCell<Option<mapped_records::MappedOwner>>>,
    ring: MtpOriginalRingResources<'ctx>,
    weights: Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
    commands: Vec<ScalarCommand>,
}
impl crate::original_gpu_schedule::resources::Sealed for GraphResources<'_> {}
impl OriginalGraphResources for GraphResources<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.ring.validate_context(c)?;
        self.weights.validate_context(c)?;
        for b in [&self.scratch, &self.records, &self.status] {
            checked(c, b, b.bytes)?;
        }
        if self
            .mapped
            .try_borrow()
            .map_err(|_| Error::InvalidQwenShape)?
            .is_none()
        {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
}

const MAX_PROMPT: usize = 8192;
const SCALAR_FLAGS: usize = 16;
const GR_ENTRIES: &[&CStr] = &[
    c"mtp_scalar_gr_norm",
    c"mtp_scalar_gr_split",
    c"mtp_scalar_gr_staged",
    c"mtp_scalar_gr_up",
    c"mtp_scalar_gr_down1280",
    c"mtp_scalar_gr_down2560",
];
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OriginalMtpGrVariant {
    Plain,
    Split,
    Staged,
}
/// Actual Original policy result, not an attestation about inputs/weights.
/// GR_V3 is deliberately a separate producer, not substituted here.
pub struct OriginalMtpScalarPolicy {
    pub gr: OriginalMtpGrVariant,
    pub per_group_sync: bool,
    pub kv: DraftKvPolicy,
}
pub struct OriginalMtpScalarWeights<'a, 'ctx> {
    pub input: OriginalMtpPrefillWeights<'a, 'ctx>,
    pub gr_inject: &'a DeviceBuffer<'ctx>,
}
// Actual first twelve Original input/read roles plus token,step,position. One
// whole physical owner, each closed range derives from this exact carve.
struct Scratch {
    sizes: [usize; 16],
    offsets: [usize; 16],
    bytes: usize,
}
impl Scratch {
    fn new(t: usize) -> Result<Self> {
        if !(1..=8).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let sizes = [
            t * 40960,
            t * 40960,
            t * 10240,
            t * 10240,
            t * 10240,
            t * 40960,
            t * 40960,
            t * 40960,
            t * 1280,
            t * 16,
            t * 16,
            t * 10240,
            t * 4,
            t * 16,
            t * 96,
            8 * 80 * 36,
        ];
        let mut offsets = [0; 16];
        let mut bytes = 0usize;
        for (i, n) in sizes.into_iter().enumerate() {
            offsets[i] = bytes;
            bytes = bytes.checked_add(aligned(n)?).ok_or(Error::InvalidSize)?;
        }
        Ok(Self {
            sizes,
            offsets,
            bytes,
        })
    }
}

#[path = "mtp_original_full_forward.rs"]
mod full_forward;
pub use full_forward::{
    CompletedOriginalMtpDraft, OriginalMtpDraftProgram, OriginalMtpDrafter,
    OriginalMtpForwardProgram, OriginalMtpFullForward, OriginalMtpFullPolicy,
    OriginalMtpRetainedFullWeights, OriginalMtpRetainedPrefix, OriginalMtpStepOutput,
};
pub(crate) use full_forward::session_assets_sealed;
enum ScalarCommand {
    Kernel {
        asset: usize,
        index: usize,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        args: Arguments,
    },
    Copy {
        dst: u64,
        src: u64,
        bytes: usize,
    },
}
/// Real affine scalar producer. Cached Original capture must retain this owner
/// AND genuine model-lifetime whole weights (see the explicit graph handoff).
pub struct OriginalMtpScalarPrefill<'ctx> {
    context: &'ctx Context<'ctx>,
    max_t: usize,
    prompt_cap: usize,
    modules: [Option<Rc<Module>>; 6],
    scratch: Option<Rc<DeviceBuffer<'ctx>>>,
    records: Option<Rc<DeviceBuffer<'ctx>>>,
    status: Option<Rc<DeviceBuffer<'ctx>>>,
    layout: Scratch,
    original_layout: Option<physical_layout::Layout>,
    shared_limit: usize,
    plain_tile: usize,
    stream: Option<OriginalGpuStream<'ctx>>,
    failed: bool,
    graphs: Option<OriginalGraphRegistry<'ctx, GraphResources<'ctx>>>,
    mapped: Rc<RefCell<Option<mapped_records::MappedOwner>>>,
    retained: Option<Rc<OriginalMtpRetainedScalarWeights<'ctx>>>,
    ring_id: Option<MtpInt8OwnerId>,
    policy_key: Option<[u32; 9]>,
    pending_host: Vec<Vec<u8>>,
    graph_metadata_bytes: usize,
    has_pending: bool,
}
impl<'ctx> Context<'ctx> {
    pub fn original_mtp_scalar_prefill(
        &'ctx self,
        max_t: usize,
        prompt_cap: usize,
    ) -> Result<OriginalMtpScalarPrefill<'ctx>> {
        OriginalMtpScalarPrefill::new(self, max_t, prompt_cap)
    }
}
impl<'ctx> OriginalMtpScalarPrefill<'ctx> {
    fn assets_ready() -> Result<()> {
        let assets = [
            include_bytes!("mtp_original_prefill.ptx").as_slice(),
            include_bytes!("mtp_original_prefill_embedding.ptx").as_slice(),
            include_bytes!("mtp_original_tail.ptx").as_slice(),
            include_bytes!("mtp_original_scalar_norm.ptx").as_slice(),
            include_bytes!("mtp_original_scalar_gr.ptx").as_slice(),
            include_bytes!("mtp_original_kv.ptx").as_slice(),
        ];
        if assets
            .iter()
            .any(|p| p.windows(8).any(|w| w == b"UNSEALED"))
        {
            Err(Error::UnsupportedQwenOperation)
        } else {
            Ok(())
        }
    }
    pub fn planned_device_bytes(max_t: usize, prompt_cap: usize) -> Result<usize> {
        if !(1..=MAX_PROMPT).contains(&prompt_cap) {
            return Err(Error::InvalidQwenShape);
        }
        Scratch::new(max_t)?
            .bytes
            .checked_add(prompt_cap.checked_mul(29 * 4).ok_or(Error::InvalidSize)?)
            .and_then(|n| n.checked_add((prompt_cap.div_ceil(max_t) + 1) * SCALAR_FLAGS * 4))
            .ok_or(Error::InvalidSize)
    }
    pub fn planned_host_bytes(max_t: usize, prompt_cap: usize) -> Result<usize> {
        Self::planned_device_bytes(max_t, prompt_cap)?;
        let timeline = (prompt_cap.div_ceil(max_t) + 1) * SCALAR_FLAGS * 4;
        // New per-call immutable host snapshot may include absent pruned-prefix pages;
        // charge its real worst-case payload+catalog separately from the existing
        // physical mapped ring. Cached graph metadata is bounded per actual T/key.
        let snapshot = MTP_ORIGINAL_MAX_CELLS
            .div_ceil(4)
            .checked_mul(4224 + 128)
            .ok_or(Error::BudgetExceeded)?;
        (2 * max_t)
            .checked_mul(512 * 1024)
            .and_then(|n| {
                n.checked_add(prompt_cap * 29 * 4 + max_t * 29 * 4 + 2 * timeline + 64 * 1024)
            })
            .and_then(|n| n.checked_add(snapshot))
            .ok_or(Error::BudgetExceeded)
    }
    pub fn host_metadata_bytes(&self) -> usize {
        self.graphs
            .as_ref()
            .map_or(0, OriginalGraphRegistry::metadata_bytes)
            + self.graph_metadata_bytes
            + std::mem::size_of::<Self>()
            + self.pending_host.capacity() * std::mem::size_of::<Vec<u8>>()
    }
    pub fn pinned_host_bytes(&self) -> usize {
        if self.original_layout.is_some() {
            self.max_t * 236 + 384
        } else {
            self.max_t * 29 * 4
        }
    }
    fn new(c: &'ctx Context<'ctx>, max_t: usize, prompt_cap: usize) -> Result<Self> {
        Self::new_internal(c, max_t, prompt_cap, None)
    }
    fn new_internal(
        c: &'ctx Context<'ctx>,
        max_t: usize,
        prompt_cap: usize,
        exact: Option<OriginalLayoutSetup<'ctx>>,
    ) -> Result<Self> {
        let legacy_charge = Self::planned_device_bytes(max_t, prompt_cap)?;
        let charge = if exact.is_some() {
            legacy_charge
                .checked_sub(Scratch::new(max_t)?.bytes)
                .ok_or(Error::InvalidSize)?
        } else {
            legacy_charge
        };
        if let Some(e) = &exact {
            if e.layout.t != max_t {
                return Err(Error::InvalidQwenShape);
            }
            checked(c, &e.bank, e.layout.bytes)?;
        }
        let assets = [
            include_bytes!("mtp_original_prefill.ptx").as_slice(),
            include_bytes!("mtp_original_prefill_embedding.ptx").as_slice(),
            include_bytes!("mtp_original_tail.ptx").as_slice(),
            include_bytes!("mtp_original_scalar_norm.ptx").as_slice(),
            include_bytes!("mtp_original_scalar_gr.ptx").as_slice(),
            include_bytes!("mtp_original_kv.ptx").as_slice(),
        ];
        if assets
            .iter()
            .any(|p| p.windows(8).any(|w| w == b"UNSEALED"))
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        let required = charge
            .checked_add(RESERVE_BYTES)
            .ok_or(Error::BudgetExceeded)?;
        if c.is_poisoned() || c.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if c.allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > c.budget_bytes())
            || c.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut o = Self {
            context: c,
            max_t,
            prompt_cap,
            modules: std::array::from_fn(|_| None),
            scratch: None,
            records: None,
            status: None,
            layout: match &exact {
                Some(e) => e.layout.scalar(),
                None => Scratch::new(max_t)?,
            },
            original_layout: exact.as_ref().map(|e| e.layout.clone()),
            shared_limit: 0,
            plain_tile: 0,
            stream: None,
            failed: false,
            graphs: None,
            mapped: Rc::new(RefCell::new(None)),
            retained: None,
            ring_id: None,
            policy_key: None,
            pending_host: Vec::new(),
            graph_metadata_bytes: 0,
            has_pending: false,
        };
        let operation = (|| {
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            let load = (|| {
                o.modules[0] = Some(Rc::new(Module::load(assets[0], ENTRIES)?));
                o.modules[1] = Some(Rc::new(Module::load(
                    assets[1],
                    &[c"mtp_prefill_native_embedding"],
                )?));
                o.modules[2] = Some(Rc::new(Module::load(assets[2], TAIL_ENTRIES)?));
                o.modules[3] = Some(Rc::new(Module::load(
                    assets[3],
                    &[
                        c"mtp_scalar_norm1024",
                        c"mtp_scalar_rope",
                        c"mtp_scalar_copy_i32",
                        c"mtp_scalar_encoded",
                    ],
                )?));
                o.modules[4] = Some(Rc::new(Module::load(assets[4], GR_ENTRIES)?));
                o.modules[5] = Some(Rc::new(Module::load(assets[5], KV_ENTRIES)?));
                let (shared, tile) = o.module(4)?.configure_gr()?;
                o.shared_limit = shared;
                o.plain_tile = tile;
                Ok(())
            })();
            let pop = g.finish();
            if load.is_err() || pop.is_err() {
                o.poison();
            }
            combine(load, pop)?;
            o.scratch = Some(match &exact {
                Some(e) => Rc::clone(&e.bank),
                None => Rc::new(c.allocate(o.layout.bytes)?),
            });
            o.records = Some(Rc::new(c.allocate(prompt_cap * 29 * 4)?));
            o.status = Some(Rc::new(
                c.allocate((prompt_cap.div_ceil(max_t) + 1) * SCALAR_FLAGS * 4)?,
            ));
            o.stream = Some(c.original_gpu_stream(OriginalStreamKind::NonBlocking)?);
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            let allocation = match &exact {
                Some(e) => Ok(mapped_records::MappedOwner::original(
                    max_t,
                    Rc::clone(&e.mapped),
                )),
                None => mapped_records::MappedOwner::new(max_t),
            };
            let pop = g.finish();
            if pop.is_err() {
                o.poison();
                let original = match allocation {
                    Ok(owner) => {
                        std::mem::forget(owner);
                        Ok(())
                    }
                    Err(e) => Err(e),
                };
                return combine(original, pop);
            }
            if allocation.is_err() {
                o.poison();
            }
            *o.mapped.borrow_mut() = Some(allocation?);
            o.graphs = Some(OriginalGraphRegistry::new(c, 2 * max_t)?);
            o.pending_host
                .try_reserve_exact(2)
                .map_err(|_| Error::HostAllocation)?;
            if c.memory_info()?.0 < RESERVE_BYTES {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(e) = operation {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    pub fn allocated_bytes(&self) -> usize {
        [&self.scratch, &self.records, &self.status]
            .into_iter()
            .map(|s| s.as_ref().map_or(0, |b| b.len()))
            .sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.validate()
    }
    fn validate(&self) -> Result<()> {
        if self.is_failed()
            || self.modules.iter().any(Option::is_none)
            || self
                .stream
                .as_ref()
                .is_none_or(OriginalGpuStream::is_failed)
        {
            return Err(Error::ContextPoisoned);
        }
        for (b, n) in [
            (&self.scratch, self.layout.bytes),
            (&self.records, self.prompt_cap * 29 * 4),
            (
                &self.status,
                (self.prompt_cap.div_ceil(self.max_t) + 1) * SCALAR_FLAGS * 4,
            ),
        ] {
            let b = b.as_ref().ok_or(Error::ContextPoisoned)?;
            checked(self.context, b, n)?;
        }
        Ok(())
    }
    fn poison(&mut self) {
        self.failed = true;
        self.context.poison();
        self.context.retain_driver();
    }
    fn module(&self, i: usize) -> Result<&Module> {
        self.modules
            .get(i)
            .and_then(Option::as_ref)
            .map(Rc::as_ref)
            .ok_or(Error::ContextPoisoned)
    }
    fn scratch(&self, i: usize, n: usize) -> Result<BufferHandle> {
        let b = self.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        if n == 0 || n > self.layout.sizes[i] {
            return Err(Error::InvalidSize);
        }
        b.handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(b.bytes, self.layout.offsets[i], n)
    }
    fn address(&self, i: usize, n: usize) -> Result<u64> {
        Ok(self.scratch(i, n)?.qwen_address())
    }
    fn current_kv(&self, ring: &MtpOriginalInt8<'ctx>) -> Result<(u64, u64)> {
        match &self.original_layout {
            Some(l) => {
                let b = self.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
                Ok((
                    l.span(b, 22, 0, self.max_t * 2048)?.qwen_address(),
                    l.span(b, 23, 0, self.max_t * 2048)?.qwen_address(),
                ))
            }
            None => Ok((ring.address(6)?, ring.address(7)?)),
        }
    }
    fn flag(&self, group: usize, stage: usize) -> Result<u64> {
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        if stage >= SCALAR_FLAGS {
            return Err(Error::InvalidSize);
        }
        Ok(b.handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(b.bytes, (group * SCALAR_FLAGS + stage) * 4, 4)?
            .qwen_address())
    }
    #[allow(clippy::too_many_arguments)]
    fn kernel(
        cmds: &mut Vec<ScalarCommand>,
        asset: usize,
        index: usize,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        args: Vec<Arg>,
    ) -> Result<()> {
        cmds.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        cmds.push(ScalarCommand::Kernel {
            asset,
            index,
            grid,
            block,
            shared,
            args: Arguments::new(args)?,
        });
        Ok(())
    }
    fn finite(
        &self,
        cmds: &mut Vec<ScalarCommand>,
        data: u64,
        n: usize,
        _g: usize,
        s: usize,
    ) -> Result<()> {
        Self::kernel(
            cmds,
            2,
            11,
            [n.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![
                Arg::U64(data),
                Arg::I32(n as i32),
                Arg::U64(self.flag(0, s)?),
            ],
        )
    }
    fn q8_guard(
        &self,
        cmds: &mut Vec<ScalarCommand>,
        q: u64,
        rows: usize,
        _g: usize,
        s: usize,
    ) -> Result<()> {
        Self::kernel(
            cmds,
            2,
            12,
            [(rows * 80).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![
                Arg::U64(q),
                Arg::I32((rows * 80) as i32),
                Arg::U64(self.flag(0, s)?),
            ],
        )
    }
    fn quant(cmds: &mut Vec<ScalarCommand>, x: u64, q: u64, rows: usize) -> Result<()> {
        Self::kernel(
            cmds,
            2,
            0,
            [(rows * 2560).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![Arg::U64(x), Arg::U64(q), Arg::I32((rows * 2560) as i32)],
        )
    }
    fn project(
        cmds: &mut Vec<ScalarCommand>,
        w: u64,
        q: u64,
        y: u64,
        rows: usize,
        out: usize,
    ) -> Result<()> {
        if !(1..=8).contains(&rows) || !matches!(out, 512 | 2560) {
            return Err(Error::InvalidProjectionShape);
        }
        Self::kernel(
            cmds,
            2,
            rows,
            [out as u32, 1, 1],
            [32, 4, 1],
            0,
            vec![
                Arg::U64(w),
                Arg::U64(q),
                Arg::U64(y),
                Arg::I32(2560),
                Arg::I32(out as i32),
            ],
        )
    }
    fn external(
        &self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        w: &NativeBatchWorkspace<'_>,
        ring: &MtpOriginalInt8<'_>,
        b: &DeviceBuffer<'_>,
        n: usize,
    ) -> Result<BufferHandle> {
        checked(self.context, b, n)?;
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        w.reject_alias(h, n)?;
        let (r, rn) = rows.common_span(OriginalPromptSpan::R)?;
        if h.overlaps(n, r, rn) {
            return Err(Error::OutputAliasesInput);
        }
        for own in [&self.scratch, &self.records, &self.status]
            .into_iter()
            .flatten()
        {
            if h.overlaps(n, own.handle.ok_or(Error::ContextPoisoned)?, own.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        for own in ring.buffers()?.iter().flatten() {
            if h.overlaps(n, own.handle.ok_or(Error::ContextPoisoned)?, own.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        ring.reject_state_alias(b)?;
        if !ring.fully_resident()? {
            let mapped = ring.mapped()?;
            let host = mapped.address(0, MTP_ORIGINAL_PINNED_HOST_BYTES)?;
            if h.qwen_address() < host + MTP_ORIGINAL_PINNED_HOST_BYTES as u64
                && host < h.qwen_address() + n as u64
            {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(h)
    }
    // Exact FusedGrArgs/GrMulti by-value ABI (static assertions in source asset).
    #[allow(clippy::too_many_arguments)]
    fn gr_args(&self, start: usize, t: usize, wh: &[BufferHandle; 11], xn: u64) -> Result<Arg> {
        let mut words = Box::new([0u64; 114]);
        for i in 0..t {
            let row = start + i;
            let a = &mut words[i * 14..i * 14 + 14];
            a[0] = self.address(1, self.max_t * 40960)? + (row * 40960) as u64;
            a[1] = a[0];
            a[2] = 0; // apply=false, exact null previous writers
            a[5] = wh[4].qwen_address();
            a[6] = wh[5].qwen_address();
            a[7] = wh[6].qwen_address();
            a[8] = wh[10].qwen_address();
            a[9] = u64::from(1e-6f32.to_bits());
            a[10] = self.address(8, self.max_t * 1280)? + (row * 1280) as u64;
            a[11] = self.address(9, self.max_t * 16)? + (row * 16) as u64;
            a[12] = self.address(10, self.max_t * 16)? + (row * 16) as u64;
            a[13] = self.address(11, self.max_t * 10240)? + (row * 10240) as u64;
        }
        words[112] = xn;
        words[113] = t as u64;
        Ok(Arg::GrMulti(words))
    }
    fn gr(
        &self,
        cmds: &mut Vec<ScalarCommand>,
        t: usize,
        wh: &[BufferHandle; 11],
        policy: &OriginalMtpScalarPolicy,
    ) -> Result<()> {
        let xn = self.address(7, t * 40960)?;
        Self::kernel(
            cmds,
            4,
            if policy.gr == OriginalMtpGrVariant::Plain {
                0
            } else {
                1
            },
            [
                t as u32,
                if policy.gr == OriginalMtpGrVariant::Plain {
                    1
                } else {
                    4
                },
                1,
            ],
            [256, 1, 1],
            0,
            vec![self.gr_args(0, t, wh, xn)?],
        )?;
        let per_token = if policy.gr == OriginalMtpGrVariant::Staged {
            2 * 1280 * 4
        } else {
            self.plain_tile * 4
        };
        let capacity = (self.shared_limit / per_token).clamp(1, 8);
        for c in (0..t).step_by(capacity) {
            let ct = capacity.min(t - c);
            Self::kernel(
                cmds,
                4,
                if policy.gr == OriginalMtpGrVariant::Staged {
                    2
                } else if self.plain_tile == 1280 {
                    4
                } else {
                    5
                },
                [41, 1, 1],
                [256, 1, 1],
                (ct * per_token) as u32,
                vec![self.gr_args(c, ct, wh, xn + (c * 40960) as u64)?],
            )?;
        }
        Self::kernel(
            cmds,
            4,
            3,
            [160, 1, 1],
            [256, 1, 1],
            0,
            vec![self.gr_args(0, t, wh, xn)?],
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn record<'arena, 'loan>(
        &mut self,
        residual: &mut OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        tokens: &[i32],
        cell0: usize,
        first_needed: usize,
        retained: Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
        policy: &OriginalMtpScalarPolicy,
        cancelled: impl FnMut() -> bool,
    ) -> Result<DraftKvOutcome> {
        let result = self.record_impl(
            residual,
            workspace,
            ring,
            prior,
            tokens,
            cell0,
            first_needed,
            retained,
            policy,
            cancelled,
        );
        if self.has_pending {
            let drained = self.drain_graphs(residual.lease_mut(), workspace);
            return combine(result, drained);
        }
        result
    }
    /// Literal cached device-input or mapped-input per-T graph scheduling.
    /// Unsupported storage/math branches return explicit fallback, never completion.
    #[allow(clippy::too_many_arguments)]
    fn record_impl<'arena, 'loan>(
        &mut self,
        residual: &mut OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        tokens: &[i32],
        cell0: usize,
        first_needed: usize,
        retained: Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
        policy: &OriginalMtpScalarPolicy,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<DraftKvOutcome> {
        let kv = &policy.kv;
        if kv.disabled {
            return Ok(DraftKvOutcome::Fallback(DraftKvFallback::Disabled));
        }
        if tokens.is_empty() {
            return Ok(DraftKvOutcome::Fallback(DraftKvFallback::Empty));
        }
        if kv.mode != 0 || kv.hybrid || kv.rotated || kv.q4 {
            return Ok(DraftKvOutcome::Fallback(
                DraftKvFallback::UnsupportedStorage,
            ));
        }
        if kv.alternate_f16 {
            return Ok(DraftKvOutcome::Fallback(DraftKvFallback::AlternateF16));
        }
        if kv.rope_table_enabled || kv.multimodal_positions {
            return Ok(DraftKvOutcome::Fallback(
                DraftKvFallback::UnsupportedRopeTable,
            ));
        }
        if [
            kv.theta_scale,
            kv.freq_scale,
            kv.corr_low,
            kv.corr_high,
            kv.ext_factor,
            kv.mscale,
        ]
        .iter()
        .any(|x| !x.is_finite())
            || kv.theta_scale <= 0.0
            || kv.freq_scale <= 0.0
            || kv.mscale <= 0.0
        {
            return Err(Error::InvalidProjectionShape);
        }
        let (weights, embedding) = retained.loans(self.context)?;
        self.validate()?;
        ring.validate_original_main(self.scratch.as_ref().ok_or(Error::ContextPoisoned)?)?;
        ring.validate_snapshot(prior)?;
        workspace.validate_context(self.context)?;
        ring.validate_context(self.context)?;
        if !residual.context_matches(self.context)
            || tokens.len() != residual.rows()
            || tokens.len() > self.prompt_cap
            || cell0
                .checked_add(tokens.len())
                .is_none_or(|n| n > MTP_ORIGINAL_MAX_CELLS)
            || ring.max_t < self.max_t
        {
            return Err(Error::InvalidProjectionShape);
        }
        if tokens
            .iter()
            .any(|t| *t < 0 || *t as usize >= embedding.vocab())
        {
            return Err(Error::InvalidProjectionShape);
        }
        // Original skips WHOLE groups whose end<=first_needed, not individual rows.
        let first_group = (0..tokens.len())
            .step_by(self.max_t)
            .find(|c| cell0 + *c + self.max_t.min(tokens.len() - *c) > first_needed);
        let Some(first_group) = first_group else {
            return Ok(DraftKvOutcome::Skipped);
        };
        let first = cell0 + first_group;
        let end = cell0 + tokens.len();
        let rows = residual.lease_mut();
        let (rh, rbytes) = rows.common_span(OriginalPromptSpan::R)?;
        for own in [&self.scratch, &self.records, &self.status]
            .into_iter()
            .flatten()
        {
            if rh.overlaps(rbytes, own.handle.ok_or(Error::ContextPoisoned)?, own.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        for own in [&self.scratch, &self.records, &self.status]
            .into_iter()
            .flatten()
        {
            ring.reject_state_alias(own)?;
            let h = own.handle.ok_or(Error::ContextPoisoned)?;
            workspace.reject_alias(h, own.bytes)?;
            for other in ring.buffers()?.iter().flatten() {
                if h.overlaps(
                    own.bytes,
                    other.handle.ok_or(Error::ContextPoisoned)?,
                    other.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let wr = [
            weights.input.embedding_norm,
            weights.input.embedding_fc,
            weights.input.hidden_norm,
            weights.input.hidden_fc,
            weights.input.gr_norm,
            weights.input.gr_down,
            weights.input.gr_up,
            weights.input.key,
            weights.input.value,
            weights.input.key_norm,
            weights.gr_inject,
        ];
        let extents = [
            10240,
            2560 * 80 * 34,
            40960,
            2560 * 80 * 34,
            40960,
            320 * 10240 * 2,
            10240 * 320 * 2,
            512 * 80 * 34,
            512 * 80 * 34,
            1024,
            4 * 10240 * 2,
        ];
        let mut wh = [rh; 11];
        for i in 0..11 {
            wh[i] = self.external(rows, workspace, ring, wr[i], extents[i])?;
        }
        let eh = self.external(
            rows,
            workspace,
            ring,
            embedding.table,
            embedding.table.bytes,
        )?;
        for i in 0..wr.len() {
            for j in 0..i {
                if wh[i].overlaps(extents[i], wh[j], extents[j])
                    && !(wh[i].qwen_address() == wh[j].qwen_address() && extents[i] == extents[j])
                {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let key = [
            policy.gr as u32,
            policy.per_group_sync as u32,
            kv.theta_scale.to_bits(),
            kv.freq_scale.to_bits(),
            kv.corr_low.to_bits(),
            kv.corr_high.to_bits(),
            kv.ext_factor.to_bits(),
            kv.mscale.to_bits(),
            0,
        ];
        if self
            .retained
            .as_ref()
            .is_some_and(|old| !Rc::ptr_eq(old, &retained))
            || self
                .ring_id
                .as_ref()
                .is_some_and(|id| !id.same_owner(&prior.owner_id()))
            || self.policy_key.is_some_and(|old| old != key)
        {
            return Err(Error::InvalidProjectionShape);
        }
        self.retained = Some(retained.clone());
        self.ring_id = Some(prior.owner_id());
        self.policy_key = Some(key);
        let generation = ring
            .generation
            .checked_add(1)
            .ok_or(Error::InvalidQwenShape)?;
        let first_page = first / 4;
        let count = end.div_ceil(4);
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(count)
            .map_err(|_| Error::HostAllocation)?;
        let mut changed = Vec::new();
        changed
            .try_reserve_exact(count - first_page)
            .map_err(|_| Error::HostAllocation)?;
        for p in 0..count {
            if p < first_page {
                if let Some(old) = prior.0.pages.get(p) {
                    pages.push(old.clone());
                    continue;
                }
            }
            let mut runs: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::new());
            for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                runs[i] = zero_bytes(n)?;
            }
            if p < first_page {
                pages.push(Rc::new(Page {
                    runs: runs.map(Vec::into_boxed_slice),
                }));
            } else {
                changed.push(runs);
            }
        }
        // Literal prefill records [tokens n][steps4*n][positions24*n], one upload.
        let mut rec = zero_bytes(tokens.len() * 29 * 4)?;
        let n = tokens.len();
        for (i, token) in tokens.iter().enumerate() {
            let cell = cell0 + i;
            rec[i * 4..i * 4 + 4].copy_from_slice(&token.to_le_bytes());
            for (j, v) in [cell, cell + 1, (cell + 1) / 4, cell + 1]
                .into_iter()
                .enumerate()
            {
                let off = (n + i * 4 + j) * 4;
                rec[off..off + 4].copy_from_slice(&(v as i32).to_le_bytes());
            }
            for h in 0..24 {
                let off = (n * 5 + i * 24 + h) * 4;
                rec[off..off + 4].copy_from_slice(&(cell as i32).to_le_bytes());
            }
        }
        let rb = self.records.as_ref().ok_or(Error::ContextPoisoned)?;
        let rec_h =
            rb.handle
                .ok_or(Error::ContextPoisoned)?
                .checked_subspan(rb.bytes, 0, rec.len())?;
        let mut staging = vec![(rec_h, rec)];
        let mut cmds = Vec::new();
        cmds.try_reserve(128).map_err(|_| Error::HostAllocation)?;
        if cancelled() {
            return Ok(DraftKvOutcome::Cancelled);
        }
        ring.execute(workspace, Vec::new())?;
        ring.restore(workspace, prior)?;
        ring.current = None;
        if !policy.per_group_sync {
            self.upload_records(&mut staging)?;
        } else {
            self.upload_records(&mut Vec::new())?;
        }
        staging.clear();
        for (group, c) in (0..n).step_by(self.max_t).enumerate() {
            let t = self.max_t.min(n - c);
            if cell0 + c + t <= first_needed {
                continue;
            }
            let rin = self.address(0, t * 40960)?;
            let emb = self.address(2, t * 10240)?;
            let en = self.address(3, t * 10240)?;
            let e2 = self.address(4, t * 10240)?;
            let hn = self.address(5, t * 40960)?;
            let h2 = self.address(6, t * 40960)?;
            let r = self.address(1, t * 40960)?;
            let mixed = self.address(11, t * 10240)?;
            let tok = self.address(12, t * 4)?;
            let step = self.address(13, t * 16)?;
            let pos = self.address(14, t * 96)?;
            let mut copies = [
                (tok, rec_h.qwen_address() + (c * 4) as u64, t * 4),
                (
                    step,
                    rec_h.qwen_address() + ((n + c * 4) * 4) as u64,
                    t * 16,
                ),
                (
                    pos,
                    rec_h.qwen_address() + ((n * 5 + c * 24) * 4) as u64,
                    t * 96,
                ),
                (
                    rin,
                    rh.checked_subspan(rbytes, c * 40960, t * 40960)?
                        .qwen_address(),
                    t * 40960,
                ),
            ]
            .map(|(dst, src, bytes)| ScalarCommand::Copy { dst, src, bytes });
            let needs_capture = self
                .graphs
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .find_mut(OriginalGraphKey::MtpPrefill {
                    rows: t as u8,
                    device_inputs: !policy.per_group_sync,
                })?
                .is_none();
            if needs_capture {
                // Captured per-T forward owns fixed whole scratch/status and stable arguments.
                Self::kernel(
                    &mut cmds,
                    0,
                    11,
                    [1, 1, 1],
                    [256, 1, 1],
                    0,
                    vec![Arg::U64(self.flag(0, 0)?), Arg::I32(64)],
                )?;
                if policy.per_group_sync {
                    let mapped = self
                        .mapped
                        .try_borrow()
                        .map_err(|_| Error::InvalidQwenShape)?;
                    let m = mapped.as_ref().ok_or(Error::ContextPoisoned)?;
                    for (dst, offset, count) in [
                        (tok, 0, t),
                        (step, self.max_t * 4, t * 4),
                        (pos, self.max_t * 20, t * 24),
                    ] {
                        Self::kernel(
                            &mut cmds,
                            3,
                            2,
                            [1, 1, 1],
                            [128, 1, 1],
                            0,
                            vec![
                                Arg::U64(dst),
                                Arg::U64(m.address(offset, count * 4)?),
                                Arg::I32(count as i32),
                            ],
                        )?;
                    }
                }
                match embedding.kind {
                    EmbeddingKind::Native {
                        kind, row_bytes, ..
                    } => Self::kernel(
                        &mut cmds,
                        1,
                        0,
                        [10, t as u32, 1],
                        [32, 1, 1],
                        0,
                        vec![
                            Arg::I32(kind),
                            Arg::U64(eh.qwen_address()),
                            Arg::U64(row_bytes as u64),
                            Arg::U64(tok),
                            Arg::I64(2560),
                            Arg::U64(emb),
                        ],
                    )?,
                    EmbeddingKind::Compressed {
                        bits,
                        bias,
                        group,
                        codes,
                        scales,
                        offsets,
                        ..
                    } => Self::kernel(
                        &mut cmds,
                        0,
                        5,
                        [10, t as u32, 1],
                        [256, 1, 1],
                        0,
                        vec![
                            Arg::U64(eh.qwen_address()),
                            Arg::U64(eh.qwen_address() + codes as u64),
                            Arg::U64(if offsets {
                                eh.qwen_address() + (codes + scales) as u64
                            } else {
                                0
                            }),
                            Arg::U64(tok),
                            Arg::I64(2560),
                            Arg::I32(bits),
                            Arg::I32(bias),
                            Arg::I32(group as i32),
                            Arg::U64((2560 / (8 / bits)) as u64),
                            Arg::U64((2560 / group) as u64),
                            Arg::U64(emb),
                        ],
                    )?,
                }
                self.finite(&mut cmds, emb, t * 2560, group, 0)?;
                Self::kernel(
                    &mut cmds,
                    3,
                    0,
                    [t as u32, 1, 1],
                    [1024, 1, 1],
                    0,
                    vec![
                        Arg::U64(emb),
                        Arg::U64(wh[0].qwen_address()),
                        Arg::U64(en),
                        Arg::I32(2560),
                        Arg::F32(1e-6),
                    ],
                )?;
                self.finite(&mut cmds, en, t * 2560, group, 1)?;
                let q = self.address(15, 8 * 80 * 36)?;
                Self::quant(&mut cmds, en, q, t)?;
                self.q8_guard(&mut cmds, q, t, group, 2)?;
                Self::project(&mut cmds, wh[1].qwen_address(), q, e2, t, 2560)?;
                self.finite(&mut cmds, e2, t * 2560, group, 2)?;
                Self::kernel(
                    &mut cmds,
                    3,
                    0,
                    [t as u32, 1, 1],
                    [1024, 1, 1],
                    0,
                    vec![
                        Arg::U64(rin),
                        Arg::U64(wh[2].qwen_address()),
                        Arg::U64(hn),
                        Arg::I32(10240),
                        Arg::F32(1e-6),
                    ],
                )?;
                self.finite(&mut cmds, hn, t * 10240, group, 3)?;
                for hc in (0..t * 4).step_by(8) {
                    let cols = 8.min(t * 4 - hc);
                    Self::quant(&mut cmds, hn + (hc * 10240) as u64, q, cols)?;
                    self.q8_guard(&mut cmds, q, cols, group, 4)?;
                    Self::project(
                        &mut cmds,
                        wh[3].qwen_address(),
                        q,
                        h2 + (hc * 10240) as u64,
                        cols,
                        2560,
                    )?;
                }
                self.finite(&mut cmds, h2, t * 10240, group, 4)?;
                Self::kernel(
                    &mut cmds,
                    0,
                    4,
                    [40, t as u32, 1],
                    [256, 1, 1],
                    0,
                    vec![
                        Arg::U64(h2),
                        Arg::U64(e2),
                        Arg::U64(r),
                        Arg::I64(2560),
                        Arg::I32(4),
                    ],
                )?;
                self.finite(&mut cmds, r, t * 10240, group, 5)?;
                self.gr(&mut cmds, t, &wh, policy)?;
                self.finite(&mut cmds, self.address(9, t * 16)?, t * 4, group, 6)?;
                self.finite(&mut cmds, self.address(7, t * 40960)?, t * 10240, group, 6)?;
                self.finite(&mut cmds, self.address(8, t * 1280)?, t * 320, group, 7)?;
                self.finite(&mut cmds, self.address(10, t * 16)?, t * 4, group, 7)?;
                self.finite(&mut cmds, mixed, t * 2560, group, 8)?;
                Self::quant(&mut cmds, mixed, q, t)?;
                self.q8_guard(&mut cmds, q, t, group, 9)?;
                let (kc, vc) = self.current_kv(ring)?;
                Self::project(&mut cmds, wh[7].qwen_address(), q, kc, t, 512)?;
                self.finite(&mut cmds, kc, t * 512, group, 10)?;
                Self::project(&mut cmds, wh[8].qwen_address(), q, vc, t, 512)?;
                self.finite(&mut cmds, vc, t * 512, group, 11)?;
                for row in 0..t {
                    let k = kc + (row * 2048) as u64;
                    Self::kernel(
                        &mut cmds,
                        2,
                        9,
                        [2, 1, 1],
                        [256, 1, 1],
                        0,
                        vec![
                            Arg::U64(k),
                            Arg::U64(wh[9].qwen_address()),
                            Arg::U64(k),
                            Arg::I32(256),
                            Arg::F32(1e-6),
                        ],
                    )?;
                    self.finite(&mut cmds, k, 512, group, 12)?;
                    Self::kernel(
                        &mut cmds,
                        3,
                        1,
                        [4, 2, 1],
                        [32, 1, 1],
                        0,
                        vec![
                            Arg::U64(k),
                            Arg::U64(k),
                            Arg::I32(2),
                            Arg::I32(256),
                            Arg::I32(64),
                            Arg::F32(kv.theta_scale),
                            Arg::F32(kv.freq_scale),
                            Arg::F32(kv.corr_low),
                            Arg::F32(kv.corr_high),
                            Arg::F32(kv.ext_factor),
                            Arg::F32(kv.mscale),
                            Arg::U64(pos + (row * 96) as u64),
                            Arg::U64(0),
                            Arg::Words3([0; 3]),
                        ],
                    )?;
                    self.finite(&mut cmds, k, 512, group, 13)?;
                    let mut host = [0u64; 8];
                    host[2..6].copy_from_slice(&ring.host_addresses()?);
                    // Literal step append kernel and actual private step record, not batched prompt arithmetic.
                    Self::kernel(
                        &mut cmds,
                        5,
                        0,
                        [2, 4, 2],
                        [64, 1, 1],
                        0,
                        vec![
                            Arg::U64(ring.address(0)?),
                            Arg::U64(ring.address(1)?),
                            Arg::U64(ring.address(2)?),
                            Arg::U64(ring.address(3)?),
                            Arg::U64(ring.address(4)?),
                            Arg::U64(step + (row * 16) as u64),
                            Arg::U64(k),
                            Arg::U64(vc + (row * 2048) as u64),
                            Arg::I32(2),
                            Arg::I32(256),
                            Arg::I32(4),
                            Arg::U64(host[2]),
                            Arg::U64(host[3]),
                            Arg::U64(host[4]),
                            Arg::U64(host[5]),
                        ],
                    )?;
                }
                Self::kernel(
                    &mut cmds,
                    3,
                    3,
                    [64, 1, 1],
                    [256, 1, 1],
                    0,
                    vec![
                        Arg::U64(ring.address(2)?),
                        Arg::U64(ring.address(3)?),
                        Arg::U64(ring.address(4)?),
                        Arg::U64(step),
                        Arg::I32(t as i32),
                        Arg::U64(self.flag(0, 14)?),
                    ],
                )?;
            }
            if cancelled() {
                self.drain_graphs(rows, workspace)?;
                return Ok(DraftKvOutcome::Cancelled);
            }
            if let Err(primary) = self.enqueue_group(
                t,
                group,
                policy.per_group_sync,
                &retained,
                ring,
                &mut cmds,
                if policy.per_group_sync {
                    &mut copies[3..]
                } else {
                    &mut copies[..]
                },
                &tokens[c..c + t],
                cell0 + c,
            ) {
                let drained = self.drain_graphs(rows, workspace);
                return combine(Err(primary), drained);
            }
            cmds.clear();
            if policy.per_group_sync {
                self.drain_graphs(rows, workspace)?;
            }
        }
        if !policy.per_group_sync {
            self.drain_graphs(rows, workspace)?;
        }
        if cancelled() {
            return Ok(DraftKvOutcome::Cancelled);
        }
        for (p, runs) in changed.iter_mut().enumerate() {
            ring.read_encoded_page(first_page + p, runs)?;
        }
        for runs in changed {
            pages.push(Rc::new(Page {
                runs: runs.map(Vec::into_boxed_slice),
            }));
        }
        let snapshot = MtpInt8Snapshot(Rc::new(Snapshot {
            origin: ring.origin.clone(),
            pages: Rc::new(pages.into_boxed_slice()),
            end,
            checked: std::cell::Cell::new(false),
        }));
        ring.current = Some(snapshot.clone());
        ring.generation = generation;
        Ok(DraftKvOutcome::Completed(CompletedDraftKv {
            snapshot,
            first_materialized: first,
            end,
            generation,
        }))
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut primary = Ok(());
        if let Some(graphs) = self.graphs.take() {
            primary = combine(primary, graphs.close());
        }
        if let Some(stream) = self.stream.take() {
            let r = stream.close();
            if r.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            primary = combine(primary, r);
        }
        for module in &mut self.modules {
            if let Some(m) = module.take() {
                let r = if self.context.is_poisoned() {
                    std::mem::forget(m);
                    Err(Error::ContextPoisoned)
                } else {
                    match self.context.enter() {
                        Ok(g) => combine(
                            Rc::try_unwrap(m)
                                .map_err(|_| Error::InvalidQwenShape)
                                .and_then(Module::close),
                            g.finish(),
                        ),
                        Err(e) => {
                            self.context.poison();
                            std::mem::forget(m);
                            Err(e)
                        }
                    }
                };
                if r.is_err() {
                    self.context.poison();
                    self.context.retain_driver();
                }
                primary = combine(primary, r);
            }
        }
        for b in [&mut self.scratch, &mut self.records, &mut self.status] {
            if let Some(b) = b.take() {
                primary = combine(
                    primary,
                    if self.context.is_poisoned() {
                        std::mem::forget(b);
                        Err(Error::ContextPoisoned)
                    } else {
                        match Rc::try_unwrap(b) {
                            Ok(b) => b.release(),
                            Err(b) => {
                                if self.original_layout.is_some() {
                                    drop(b);
                                    Ok(())
                                } else {
                                    Err(Error::InvalidQwenShape)
                                }
                            }
                        }
                    },
                );
            }
        }
        if let Some(mut m) = self.mapped.borrow_mut().take() {
            let result = if self.context.is_poisoned() {
                std::mem::forget(m);
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(g) => combine(m.close(), g.finish()),
                    Err(e) => {
                        self.context.poison();
                        std::mem::forget(m);
                        Err(e)
                    }
                }
            };
            if result.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            primary = combine(primary, result);
        }
        self.retained = None;
        if self.context.is_poisoned() {
            std::mem::forget(std::mem::take(&mut self.pending_host));
        } else {
            self.pending_host.clear();
        }
        if self.context.is_poisoned() {
            self.context.retain_driver();
        }
        primary
    }
}
impl Drop for OriginalMtpScalarPrefill<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

#[path = "mtp_original_scalar_graph.rs"]
mod graph;

#[cfg(test)]
#[path = "mtp_original_scalar_short_gpu.rs"]
mod short_prompt_gpu;
