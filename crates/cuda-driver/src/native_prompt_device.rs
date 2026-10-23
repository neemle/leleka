//! Original physical prompt R/PLE/GR phases. Every product holds the same
//! exclusive arena lease. No per-row payload download or history snapshot bank.
//! Runtime alone authenticates source/row/prior and commits canonical state.
use crate::original_prefill_arena::{
    OriginalPleSpan as P, OriginalPromptRows, OriginalPromptSpan as S,
};
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};
use crate::{
    Context, DeviceBuffer, Error, GrNativeProfile, NativeBatchWorkspace, PleBf16Mode,
    PleClosedWeights, Result, combine, ffi::BufferHandle,
};
use std::ffi::CStr;
const RESERVE: usize = 128 << 20;
#[path = "native_prompt_device_stage.rs"]
mod stage_impl;
pub use stage_impl::PromptInputStage;
const PLE_PTX: &[u8] = concat!(include_str!("ple_prompt_device.ptx"), "\0").as_bytes();
const PLE_SHA: [u8; 32] = [
    0x41, 0x2e, 0xd1, 0xdc, 0xcd, 0x1f, 0xc6, 0x2c, 0x5c, 0xf6, 0xc7, 0x50, 0xad, 0x8d, 0x2f, 0x45,
    0x20, 0x5f, 0x6d, 0x19, 0xfa, 0xfc, 0x00, 0x23, 0xd6, 0x4a, 0x33, 0xd3, 0x12, 0x95, 0x09, 0x34,
];
const PLE_ENTRIES: &[&CStr] = &[
    c"ple_rms",
    c"ple_gate",
    c"ple_broadcast",
    c"ple_conv",
    c"ple_history",
    c"ple_finite",
];
const PACK_PTX: &[u8] = concat!(include_str!("ple_bf16_pack.ptx"), "\0").as_bytes();
const GR_PTX: &[u8] = concat!(include_str!("gr_prompt_device.ptx"), "\0").as_bytes();
const GR_SHA: [u8; 32] = [
    0x39, 0xc4, 0xea, 0xcc, 0x21, 0x1f, 0xa4, 0x5f, 0xe3, 0x68, 0xee, 0x50, 0x2d, 0x3d, 0x3f, 0xf2,
    0x12, 0x41, 0xe6, 0xfe, 0x24, 0xd5, 0xd1, 0x21, 0x1c, 0x6e, 0x18, 0xef, 0x0d, 0x37, 0x28, 0x70,
];
const GR_ENTRIES: &[&CStr] = &[
    c"gr_norm_rs_kernel",
    c"gr_silu_kernel",
    c"gr_mix_r_kernel",
    c"gr_write_kernel",
    c"gr_scan",
    c"gr_norm_scan",
    c"gr_silu_scan",
    c"gr_product_scan",
    c"gr_write_norm_rs_kernel",
];

pub struct OriginalPromptDevice<'ctx> {
    context: &'ctx Context<'ctx>,
    capacity: usize,
    mode: PleBf16Mode,
    profile: GrNativeProfile,
    status: Option<DeviceBuffer<'ctx>>,
    pack: Option<KernelModule>,
    ple: Option<KernelModule>,
    gr: Option<KernelModule>,
    /// Batched input staging (`prefill_stage.cu`): the chunk's PLE rows decoded and the embedding rows broadcast.
    stage: Option<KernelModule>,
    /// Device landing area of `initialize_staged` (PLE slot indices, embedding row indices, cache updates);
    /// allocated at its first use, sized by the capacity.
    stage_scratch: Option<DeviceBuffer<'ctx>>,
    /// Which public operation the next `run` belongs to (per-command profile key only).
    profile_tag: &'static str,
    failed: bool,
}
pub struct OriginalDeviceResidual<'arena, 'loan, 'ctx> {
    lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
}
pub struct OriginalDeviceNormedResidual<'weight, 'arena, 'loan, 'ctx> {
    residual: OriginalDeviceResidual<'arena, 'loan, 'ctx>,
    gamma: &'weight DeviceBuffer<'ctx>,
    epsilon: f32,
}
pub struct OriginalDeviceGrRead<'arena, 'loan, 'ctx> {
    lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
}
/// Only a genuine driver block producer may move a read phase into this type.
/// No public constructor from host values, pointers, spans or a caller bool.
pub struct OriginalDeviceBlock<'arena, 'loan, 'ctx> {
    read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
}
impl OriginalDeviceBlock<'_, '_, '_> {
    pub fn lease_identity(&self) -> crate::OriginalPromptLeaseIdentity {
        self.read.lease_identity()
    }
}
/// Private candidate history, initialized from the authentic canonical prior
/// by runtime. Updating it never mutates the original host canonical state.
pub struct OriginalPleHistory<'ctx> {
    context: &'ctx Context<'ctx>,
    buffer: Option<DeviceBuffer<'ctx>>,
    failed: bool,
}

impl<'ctx> Context<'ctx> {
    pub fn original_prompt_device(
        &'ctx self,
        capacity: usize,
        mode: PleBf16Mode,
        profile: GrNativeProfile,
    ) -> Result<OriginalPromptDevice<'ctx>> {
        OriginalPromptDevice::new(self, capacity, mode, profile)
    }
    pub fn original_ple_history(&'ctx self, prior: &[f32]) -> Result<OriginalPleHistory<'ctx>> {
        if prior.len() != 92160 {
            return Err(Error::InvalidQwenShape);
        }
        if prior.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("PLE prior"));
        }
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let required = 368640usize
            .checked_add(RESERVE)
            .ok_or(Error::BudgetExceeded)?;
        if self
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|x| x > self.budget_bytes())
            || self.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let staging = encode(prior)?;
        let mut buffer = self.allocate(368640)?;
        if let Err(e) = buffer.copy_from_owned(staging) {
            let _ = buffer.release();
            return Err(e);
        }
        Ok(OriginalPleHistory {
            context: self,
            buffer: Some(buffer),
            failed: false,
        })
    }
}
impl<'arena, 'loan, 'ctx> OriginalDeviceResidual<'arena, 'loan, 'ctx> {
    /// Test-only: a residual over a bare row lease (the GPU short-prompt probe has no model rows).
    #[cfg(test)]
    pub(crate) fn for_probe(lease: OriginalPromptRows<'arena, 'loan, 'ctx>) -> Self {
        Self { lease }
    }
    pub(crate) fn lease(&self) -> &OriginalPromptRows<'arena, 'loan, 'ctx> {
        &self.lease
    }
    pub fn rows(&self) -> usize {
        self.lease.rows()
    }
    pub fn context_matches(&self, c: &Context<'_>) -> bool {
        std::ptr::eq(c, self.lease.context())
    }
    pub(crate) fn lease_mut(&mut self) -> &mut OriginalPromptRows<'arena, 'loan, 'ctx> {
        &mut self.lease
    }
    pub fn lease_identity(&self) -> crate::original_prefill_arena::OriginalPromptLeaseIdentity {
        self.lease.lease_identity()
    }
    /// Consume the actual retained lease only after Root validated the genuine
    /// preview identity and draft receipt. No second host row read occurs.
    /// Look at every deferred guard status now (LELEKA_PREFILL_DEFER_GUARDS; a no-op when nothing is deferred). The runtime calls it
    /// before it seals a phase whose rows stay on the device.
    pub fn resolve_guards(&self) -> Result<()> {
        crate::deferred_status::resolve(self.lease.context())
    }
    pub fn finish_after_preview(mut self) -> Result<()> {
        if self.lease.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        self.lease.drain()
    }
    /// Return this same genuine parent loan to a closed global-stream scope.
    /// The scope still owns its issuer join and final copy/compute drain; this
    /// local fence does not certify that those independent streams completed.
    pub fn into_rows_after_preview(mut self) -> Result<OriginalPromptRows<'arena, 'loan, 'ctx>> {
        if self.lease.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        self.lease.drain()?;
        Ok(self.lease)
    }
    /// Nonconsuming true device read; Root authenticates Final phase + lease.
    pub fn read_prompt_row(&mut self, index: usize) -> Result<Box<[f32]>> {
        if index >= self.lease.rows() || self.lease.is_failed() {
            return Err(Error::InvalidQwenShape);
        }
        self.lease.drain()?;
        let context = self.lease.context();
        let (handle, span_bytes) = self.lease.common_span(S::R)?;
        let row = handle.checked_subspan(
            span_bytes,
            index.checked_mul(40960).ok_or(Error::InvalidSize)?,
            40960,
        )?;
        let mut raw = bytes(40960)?;
        let guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.lease.mark_failed();
                context.retain_driver();
                return Err(error);
            }
        };
        let operation = context.driver.api.copy_to(row, &mut raw);
        let drain = context.driver.api.synchronize();
        let restore = guard.finish();
        if operation.is_err() || drain.is_err() || restore.is_err() {
            self.lease.mark_failed();
        }
        if drain.is_err() || restore.is_err() {
            std::mem::forget(raw);
            context.retain_driver();
            return combine(combine(operation, drain), restore)
                .map(|()| unreachable!("failed final row drain"));
        }
        combine(combine(operation, drain), restore)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(10240)
            .map_err(|_| Error::HostAllocation)?;
        values.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word)),
        );
        if values.iter().any(|value| !value.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("Original final prompt row"));
        }
        Ok(values.into_boxed_slice())
    }
    /// Actual final prompt row at a canonical host handoff. This consumes the
    /// physical lease; it cannot be used as an intermediate layer certificate.
    /// The runtime authenticates the final phase and requested row separately.
    pub fn finish_prompt_row(mut self, index: usize) -> Result<Box<[f32]>> {
        if index >= self.lease.rows() || self.lease.is_failed() {
            return Err(Error::InvalidQwenShape);
        }
        self.lease.drain()?;
        let context = self.lease.context();
        let (handle, span_bytes) = self.lease.common_span(S::R)?;
        let row = handle.checked_subspan(
            span_bytes,
            index.checked_mul(40960).ok_or(Error::InvalidSize)?,
            40960,
        )?;
        let mut raw = bytes(40960)?;
        let guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.lease.mark_failed();
                context.retain_driver();
                return Err(error);
            }
        };
        let operation = context.driver.api.copy_to(row, &mut raw);
        let drain = context.driver.api.synchronize();
        let restore = guard.finish();
        if operation.is_err() || drain.is_err() || restore.is_err() {
            self.lease.mark_failed();
        }
        if drain.is_err() || restore.is_err() {
            std::mem::forget(raw);
            context.retain_driver();
            return combine(combine(operation, drain), restore)
                .map(|()| unreachable!("failed final row drain"));
        }
        combine(combine(operation, drain), restore)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(10240)
            .map_err(|_| Error::HostAllocation)?;
        values.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word)),
        );
        if values.iter().any(|value| !value.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("Original final prompt row"));
        }
        Ok(values.into_boxed_slice())
    }
}
impl<'arena, 'loan, 'ctx> OriginalDeviceGrRead<'arena, 'loan, 'ctx> {
    pub fn rows(&self) -> usize {
        self.lease.rows()
    }
    pub fn context_matches(&self, c: &Context<'_>) -> bool {
        std::ptr::eq(c, self.lease.context())
    }
    pub fn lease_identity(&self) -> crate::OriginalPromptLeaseIdentity {
        self.lease.lease_identity()
    }
    pub(crate) fn lease(&self) -> &OriginalPromptRows<'arena, 'loan, 'ctx> {
        &self.lease
    }
}
impl<'arena, 'loan, 'ctx> OriginalDeviceGrRead<'arena, 'loan, 'ctx> {
    // Called only after an actual producer wrote Block and drained its complete
    // finite guards. Root's GDN/QSA/MoE adapters retain source/causal provenance.
    pub(crate) fn from_completed_block(self) -> OriginalDeviceBlock<'arena, 'loan, 'ctx> {
        OriginalDeviceBlock { read: self }
    }
}
impl OriginalPleHistory<'_> {
    /// The verifier may retain this exact device history across a captured
    /// window.  It receives the original allocation, never a readback or a
    /// reconstructed buffer; the owner remains responsible for its lifetime.
    pub fn device(&self) -> Result<&DeviceBuffer<'_>> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let buffer = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(buffer.context, self.context) || buffer.len() != 368640 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(buffer)
    }
    /// ONE final layer history read at canonical commit, not per-row snapshots.
    pub fn final_values(&self) -> Result<Box<[f32]>> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let b = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        let raw = b.copy_to_owned(368640)?;
        let mut out = Vec::new();
        out.try_reserve_exact(92160)
            .map_err(|_| Error::HostAllocation)?;
        out.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|x| f32::from_le_bytes(*x)),
        );
        if out.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("PLE history"));
        }
        Ok(out.into_boxed_slice())
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffer.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        if let Some(b) = self.buffer.take() {
            if self.context.is_poisoned() {
                std::mem::forget(b);
                self.context.retain_driver();
                Err(Error::ContextPoisoned)
            } else {
                b.release()
            }
        } else {
            Ok(())
        }
    }
}
impl Drop for OriginalPleHistory<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

enum C {
    Kernel {
        family: u8,
        index: usize,
        grid: u32,
        block: u32,
        args: KernelArguments,
    },
    Gemm {
        input: BufferHandle,
        weight: BufferHandle,
        output: BufferHandle,
        t: i32,
        n: i32,
        k: i32,
        alpha: f32,
        beta: f32,
    },
}
fn kernel(v: &mut Vec<C>, family: u8, index: usize, grid: usize, block: u32, args: Vec<A>) {
    v.push(C::Kernel {
        family,
        index,
        grid: grid as u32,
        block,
        args: KernelArguments::new(args),
    })
}
fn scan_ple(
    v: &mut Vec<C>,
    data: BufferHandle,
    status: BufferHandle,
    width: usize,
    t: usize,
    role: i32,
) {
    kernel(
        v,
        1,
        5,
        (width * t).div_ceil(256),
        256,
        vec![
            A::Address(data),
            A::Address(status),
            A::I32(width as i32),
            A::I32(t as i32),
            A::I32(role),
        ],
    )
}
fn scan_gr(
    v: &mut Vec<C>,
    data: BufferHandle,
    status: BufferHandle,
    width: usize,
    t: usize,
    role: u32,
) {
    kernel(
        v,
        2,
        4,
        (width * t).div_ceil(256),
        256,
        vec![
            A::Address(data),
            A::Address(status),
            A::I64(width as i64),
            A::I64(t as i64),
            A::U32(role),
        ],
    )
}
use crate::prefill_stage::fused_scans;
fn bytes(n: usize) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::HostAllocation)?;
    v.resize(n, 0);
    Ok(v)
}
fn encode(x: &[f32]) -> Result<Vec<u8>> {
    let mut v = bytes(x.len().checked_mul(4).ok_or(Error::InvalidSize)?)?;
    for (a, b) in x.iter().zip(v.as_chunks_mut::<4>().0) {
        b.copy_from_slice(&a.to_le_bytes())
    }
    Ok(v)
}

impl<'ctx> OriginalPromptDevice<'ctx> {
    pub fn device_bytes(capacity: usize) -> Result<usize> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        capacity.checked_mul(40).ok_or(Error::BudgetExceeded)
    }
    fn new(
        context: &'ctx Context<'ctx>,
        capacity: usize,
        mode: PleBf16Mode,
        profile: GrNativeProfile,
    ) -> Result<Self> {
        let count = Self::device_bytes(capacity)?;
        // Separate new precise PLE arithmetic asset must be genuinely sealed.
        if PLE_PTX.len() < 2
            || PLE_PTX.last() != Some(&0)
            || PLE_PTX[..PLE_PTX.len() - 1].contains(&0)
            || crate::qwen_ffi::sha256(&PLE_PTX[..PLE_PTX.len() - 1]) != PLE_SHA
            || GR_PTX.len() < 2
            || GR_PTX.last() != Some(&0)
            || GR_PTX[..GR_PTX.len() - 1].contains(&0)
            || crate::qwen_ffi::sha256(&GR_PTX[..GR_PTX.len() - 1]) != GR_SHA
            || crate::prefill_stage::admit().is_err()
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let required = count.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|x| x > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            context,
            capacity,
            mode,
            profile,
            status: None,
            pack: None,
            ple: None,
            gr: None,
            stage: None,
            stage_scratch: None,
            profile_tag: "prompt",
            failed: false,
        };
        let operation = (|| -> Result<()> {
            owner.status = Some(context.allocate(count)?);
            let guard = match context.enter() {
                Ok(g) => g,
                Err(e) => {
                    context.poison();
                    context.retain_driver();
                    return Err(e);
                }
            };
            let load = (|| -> Result<()> {
                owner.pack = Some(KernelModule::load(PACK_PTX, &[c"ple_pack"])?);
                owner.ple = Some(KernelModule::load(PLE_PTX, PLE_ENTRIES)?);
                owner.gr = Some(KernelModule::load(GR_PTX, GR_ENTRIES)?);
                owner.stage = Some(KernelModule::load(
                    crate::prefill_stage::PTX,
                    crate::prefill_stage::ENTRIES,
                )?);
                Ok(())
            })();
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
        })();
        if let Err(e) = operation {
            let _ = owner.close();
            return Err(e);
        }
        Ok(owner)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    fn status(&self) -> Result<BufferHandle> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        if b.len() != self.capacity * 40 || !std::ptr::eq(b.context, self.context) {
            return Err(Error::InvalidQwenShape);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(b.len(), 4)?;
        Ok(h)
    }
    fn validate(
        &self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        workspace: &NativeBatchWorkspace<'_>,
    ) -> Result<()> {
        if self.is_failed() || rows.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if !std::ptr::eq(self.context, rows.context()) {
            return Err(Error::ContextMismatch);
        }
        if rows.rows() > self.capacity {
            return Err(Error::InvalidQwenShape);
        }
        workspace.validate_context(self.context)?;
        workspace.reject_alias(self.status()?, self.capacity * 40)?;
        // All whole common spans used by this owner must be actual disjoint
        // arena spans, not fresh handles minted from addresses.
        for role in [
            S::R,
            S::PleEmbedding,
            S::GrRS,
            S::XHigh,
            S::Lo,
            S::LoHigh,
            S::Gated,
            S::Mixed,
            S::MixedHigh,
            S::MixedHalf,
            S::Inject,
            S::Block,
        ] {
            let (h, n) = rows.common_span(role)?;
            workspace.reject_alias(h, n)?;
            if h.overlaps(n, self.status()?, self.capacity * 40) {
                return Err(Error::OutputAliasesInput);
            }
        }
        for enabled_roles in [
            (
                self.profile == GrNativeProfile::HighAndLow,
                [S::XLow, S::LoLow],
            ),
            (
                self.profile == GrNativeProfile::HighAndLow,
                [S::MixedLow, S::MixedLow],
            ),
        ] {
            if enabled_roles.0 {
                for role in enabled_roles.1 {
                    let (h, n) = rows.common_span(role)?;
                    workspace.reject_alias(h, n)?;
                    if h.overlaps(n, self.status()?, self.capacity * 40) {
                        return Err(Error::OutputAliasesInput);
                    }
                }
            }
        }
        Ok(())
    }
    fn span(rows: &OriginalPromptRows<'_, '_, '_>, role: S, width: usize) -> Result<BufferHandle> {
        let (h, n) = rows.common_span(role)?;
        h.checked_subspan(
            n,
            0,
            rows.rows().checked_mul(width).ok_or(Error::InvalidSize)?,
        )
    }
    fn weight(
        &self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        workspace: &NativeBatchWorkspace<'_>,
        b: &DeviceBuffer<'_>,
        size: usize,
        alignment: u64,
    ) -> Result<BufferHandle> {
        if !std::ptr::eq(self.context, b.context) {
            return Err(Error::ContextMismatch);
        }
        if b.bytes != size {
            return Err(Error::InvalidQwenShape);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(size, alignment)?;
        workspace.reject_alias(h, size)?;
        if h.overlaps(size, self.status()?, self.capacity * 40) {
            return Err(Error::OutputAliasesInput);
        }
        for role in [
            S::R,
            S::PleEmbedding,
            S::GrRS,
            S::XHigh,
            S::Lo,
            S::LoHigh,
            S::Gated,
            S::Mixed,
            S::MixedHigh,
            S::MixedHalf,
            S::Inject,
            S::Block,
        ] {
            let (a, n) = rows.common_span(role)?;
            if h.overlaps(size, a, n) {
                return Err(Error::OutputAliasesInput);
            }
        }
        if self.profile == GrNativeProfile::HighAndLow {
            for role in [S::XLow, S::LoLow, S::MixedLow] {
                let (a, n) = rows.common_span(role)?;
                if h.overlaps(size, a, n) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(h)
    }
    /// Initial authentic prompt staging only. Later phases never download R.
    pub fn initialize<'arena, 'loan>(
        &mut self,
        lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        streams: &[f32],
        embedding: &[f32],
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        self.validate(&lease, workspace)?;
        let t = lease.rows();
        if streams.len() != t * 10240 || embedding.len() != t * 2560 {
            return Err(Error::InvalidQwenShape);
        }
        if streams.iter().chain(embedding).any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("Original prompt input"));
        }
        let s = encode(streams)?;
        let e = encode(embedding)?;
        self.upload_initial(lease, workspace, s, e)
    }
    /// `initialize` over the rows in place: each row's 10240 residual-stream values and 2560 PLE embedding
    /// values, in row order. The same finite refusal and the same device bytes, staged in one pass per buffer
    /// instead of a caller concatenation, a finite scan and a byte conversion.
    pub fn initialize_rows<'arena, 'loan>(
        &mut self,
        lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        rows: &[(&[f32], &[f32])],
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        self.validate(&lease, workspace)?;
        let t = lease.rows();
        if rows.len() != t || rows.iter().any(|(s, e)| s.len() != 10240 || e.len() != 2560) {
            return Err(Error::InvalidQwenShape);
        }
        let mut s = Vec::new();
        s.try_reserve_exact(t * 10240 * 4).map_err(|_| Error::HostAllocation)?;
        let mut e = Vec::new();
        e.try_reserve_exact(t * 2560 * 4).map_err(|_| Error::HostAllocation)?;
        let mut finite = true;
        for (streams, embedding) in rows {
            for x in streams.iter() {
                finite &= x.is_finite();
                s.extend_from_slice(&x.to_le_bytes());
            }
            for x in embedding.iter() {
                finite &= x.is_finite();
                e.extend_from_slice(&x.to_le_bytes());
            }
        }
        if !finite {
            return Err(Error::NonFiniteMmqOutput("Original prompt input"));
        }
        self.upload_initial(lease, workspace, s, e)
    }
    fn upload_initial<'arena, 'loan>(
        &mut self,
        mut lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        s: Vec<u8>,
        e: Vec<u8>,
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        let rh = Self::span(&lease, S::R, 40960)?;
        let eh = Self::span(&lease, S::PleEmbedding, 10240)?;
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(err) => {
                lease.mark_failed();
                workspace.mark_failed();
                self.context.retain_driver();
                return Err(err);
            }
        };
        let op = self
            .context
            .driver
            .api
            .copy_from(rh, &s)
            .and_then(|()| self.context.driver.api.copy_from(eh, &e));
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if op.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            lease.mark_failed();
            workspace.mark_failed()
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((s, e));
            self.context.retain_driver()
        }
        combine(combine(op, sync), pop)?;
        Ok(OriginalDeviceResidual { lease })
    }
    // Own every actual ABI argument until the vendor stream and readback drain.
    fn run(
        &mut self,
        lease: &mut OriginalPromptRows<'_, '_, '_>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        mut commands: Vec<C>,
        t: usize,
        stride: usize,
        order: &[usize],
        labels: &[&'static str],
    ) -> Result<()> {
        let status = self.status()?;
        let zero = bytes(t * stride * 4)?;
        let mut readback = bytes(t * stride * 4)?;
        let blas = workspace.blas()?;
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(e) => {
                self.failed = true;
                lease.mark_failed();
                self.context.retain_driver();
                return Err(e);
            }
        };
        // LELEKA_PREFILL_DEFER_GUARDS (experimental, deferred_status.rs): the status words are zeroed and read back on the stream and
        // looked at later (ring full, or before results leave the device); PLE (stride 10) and the profiling mode stay immediate.
        let defer = crate::deferred_status::enabled() && stride != 10 && !crate::command_profile::enabled();
        let status_bytes = t * stride * 4;
        let mut op = if defer {
            crate::deferred_status::begin(self.context, status, status_bytes, blas.stream(), self.capacity * 40)
        } else {
            self.context.driver.api.copy_from(status, &zero)
        };
        if op.is_ok() && !defer {
            op = self.context.driver.api.synchronize()
        }
        // LELEKA_PREFILL_PROFILE_SYNC: each command drained on its own and charged to (tag, position)
        let timed = crate::command_profile::enabled();
        for (position, cmd) in commands.iter_mut().enumerate() {
            if op.is_err() {
                break;
            }
            let started = std::time::Instant::now();
            let mut label = "gemm";
            op = match cmd {
                C::Kernel {
                    family,
                    index,
                    grid,
                    block,
                    args,
                } => {
                    let module = match family {
                        0 => self.pack.as_ref(),
                        1 => self.ple.as_ref(),
                        3 => self.stage.as_ref(),
                        _ => self.gr.as_ref(),
                    }
                    .ok_or(Error::ContextPoisoned)?;
                    if timed {
                        let entries = match family {
                            1 => PLE_ENTRIES,
                            3 => crate::prefill_stage::ENTRIES,
                            _ => GR_ENTRIES,
                        };
                        label = entries.get(*index).and_then(|e| e.to_str().ok()).unwrap_or("kernel");
                    }
                    module.launch(*index, *grid, *block, blas.stream(), args)
                }
                C::Gemm {
                    input,
                    weight,
                    output,
                    t,
                    n,
                    k,
                    alpha,
                    beta,
                } => blas.gemm_bf16(*input, *weight, *output, *t, *n, *k, alpha, beta),
            };
            if timed && op.is_ok() {
                op = blas.synchronize();
                crate::command_profile::add(self.profile_tag, position + 1, label, started.elapsed());
            }
        }
        if defer {
            // no host wait: the words and the cross-stream ordering are queued on the stream (deferred_status.rs)
            let queued = if op.is_ok() {
                crate::deferred_status::finish(self.context, status, status_bytes, blas.stream(), stride, order, labels)
            } else {
                op
            };
            let pop = guard.finish();
            if queued.is_err() || pop.is_err() {
                self.failed = true;
                lease.mark_failed();
                workspace.mark_failed();
                std::mem::forget((commands, zero, readback));
                self.context.retain_driver();
                return combine(queued, pop);
            }
            // cuLaunchKernel copies its parameter values at the call and cuBLAS (host pointer mode) reads alpha/beta at the
            // call, so the argument vectors need not outlive the enqueue (the immediate path keeps them until its drain
            // as a conservative audit rule; the failure path above still leaks them)
            drop(commands);
            return Ok(());
        }
        let sync = blas.synchronize();
        if op.is_ok() && sync.is_ok() {
            op = self.context.driver.api.copy_to(status, &mut readback)
        }
        let all = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if op.is_err() || sync.is_err() || all.is_err() || pop.is_err() {
            self.failed = true;
            lease.mark_failed();
            workspace.mark_failed()
        }
        if sync.is_err() || all.is_err() || pop.is_err() {
            std::mem::forget((commands, zero, readback));
            self.context.retain_driver();
            return combine(combine(combine(op, sync), all), pop);
        }
        combine(combine(combine(op, sync), all), pop)?;
        // Unknown status is never a usable finite product, including a later word after an earlier numerical flag. All actual
        // kernels write 0/1. The evaluation is shared with the deferred path (deferred_status::evaluate).
        if let Err(e) = crate::deferred_status::evaluate(&readback, stride, order, labels) {
            if matches!(e, Error::InvalidDriverValue(_)) {
                self.failed = true;
                lease.mark_failed();
                self.context.retain_driver();
            }
            return Err(e);
        }
        Ok(())
    }
    pub fn apply_ple<'arena, 'loan>(
        &mut self,
        mut residual: OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: PleClosedWeights<'_, '_>,
        history: &mut OriginalPleHistory<'ctx>,
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        self.profile_tag = "ple";
        let lease = &mut residual.lease;
        self.validate(lease, workspace)?;
        if history.failed || !std::ptr::eq(history.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        let hb = history.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        if hb.len() != 368640 {
            return Err(Error::InvalidQwenShape);
        }
        let hist = hb.handle.ok_or(Error::ContextPoisoned)?;
        hist.validate_projection_extent(368640, 4)?;
        workspace.reject_alias(hist, 368640)?;
        let key = self.weight(lease, workspace, weights.key, 52428800, 2)?;
        let value = self.weight(lease, workspace, weights.value, 13107200, 2)?;
        let mut aux = [key; 4];
        for (i, w) in weights.aux.iter().enumerate() {
            aux[i] = self.weight(
                lease,
                workspace,
                w,
                if i == 3 { 81920 } else { 40960 },
                if i == 3 { 2 } else { 4 },
            )?;
        }
        let sb = lease.ple_subbatch_capacity()?;
        let total = lease.rows();
        for first in (0..total).step_by(sb) {
            let t = sb.min(total - first);
            let rh = Self::span(lease, S::R, 40960)?.checked_subspan(
                total * 40960,
                first * 40960,
                t * 40960,
            )?;
            let eh = Self::span(lease, S::PleEmbedding, 10240)?.checked_subspan(
                total * 10240,
                first * 10240,
                t * 10240,
            )?;
            let get = |role: P| -> Result<BufferHandle> {
                let (h, n) = lease.ple_span(role, t)?;
                workspace.reject_alias(h, n)?;
                if h.overlaps(n, hist, 368640) || h.overlaps(n, self.status()?, self.capacity * 40)
                {
                    return Err(Error::OutputAliasesInput);
                }
                for (w, wn) in [
                    (key, 52428800),
                    (value, 13107200),
                    (aux[0], 40960),
                    (aux[1], 40960),
                    (aux[2], 40960),
                    (aux[3], 81920),
                ] {
                    if h.overlaps(n, w, wn) {
                        return Err(Error::OutputAliasesInput);
                    }
                }
                Ok(h)
            };
            let kh = get(P::Key)?;
            let qn = get(P::Qn)?;
            let gated = get(P::Gated)?;
            let val = get(P::Value)?;
            let gate = get(P::Gate)?;
            let packed = get(P::PackedEmbedding)?;
            let low = if self.mode == PleBf16Mode::HighAndLow {
                Some(get(P::PackedEmbeddingLow)?)
            } else {
                None
            };
            for (h, n) in [
                (rh, t * 40960),
                (eh, t * 10240),
                (self.status()?, self.capacity * 40),
            ] {
                if h.overlaps(n, hist, 368640) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for (w, n) in [
                (key, 52428800),
                (value, 13107200),
                (aux[0], 40960),
                (aux[1], 40960),
                (aux[2], 40960),
                (aux[3], 81920),
            ] {
                if w.overlaps(n, hist, 368640) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            let flags = self.status()?;
            let mut v = Vec::new();
            v.try_reserve_exact(28).map_err(|_| Error::HostAllocation)?;
            // Candidate history is source bytes, never a caller finite witness.
            scan_ple(&mut v, hist, flags, 92160, 1, 8);
            kernel(
                &mut v,
                0,
                0,
                (t * 2560).div_ceil(256),
                256,
                vec![
                    A::Address(eh),
                    A::Address(packed),
                    low.map_or(A::NullAddress, A::Address),
                    A::I64((t * 2560) as i64),
                ],
            );
            for (out, n, w, role) in [(kh, 10240, key, 0), (val, 2560, value, 1)] {
                v.push(C::Gemm {
                    input: packed,
                    weight: w,
                    output: out,
                    t: t as i32,
                    n,
                    k: 2560,
                    alpha: 1.,
                    beta: 0.,
                });
                if let Some(l) = low {
                    v.push(C::Gemm {
                        input: l,
                        weight: w,
                        output: out,
                        t: t as i32,
                        n,
                        k: 2560,
                        alpha: 1.,
                        beta: 1.,
                    })
                }
                scan_ple(&mut v, out, flags, n as usize, t, role);
            }
            // Literal native_ple_postops_batch reuses Key and Qn in place.
            kernel(
                &mut v,
                1,
                0,
                t * 4,
                1024,
                vec![A::Address(kh), A::Address(aux[0]), A::Address(kh)],
            );
            scan_ple(&mut v, kh, flags, 10240, t, 2);
            kernel(
                &mut v,
                1,
                0,
                t * 4,
                1024,
                vec![A::Address(rh), A::Address(aux[1]), A::Address(qn)],
            );
            scan_ple(&mut v, qn, flags, 10240, t, 3);
            kernel(
                &mut v,
                1,
                1,
                t * 4,
                512,
                vec![
                    A::Address(kh),
                    A::Address(qn),
                    A::Address(gate),
                    A::F32(1. / 2560.0f32.sqrt()),
                ],
            );
            scan_ple(&mut v, gate, flags, 4, t, 4);
            kernel(
                &mut v,
                1,
                2,
                t * 40,
                256,
                vec![
                    A::Address(val),
                    A::Address(gate),
                    A::Address(gated),
                    A::I32(t as i32),
                ],
            );
            scan_ple(&mut v, gated, flags, 10240, t, 5);
            kernel(
                &mut v,
                1,
                0,
                t * 4,
                1024,
                vec![A::Address(gated), A::Address(aux[2]), A::Address(qn)],
            );
            scan_ple(&mut v, qn, flags, 10240, t, 6);
            kernel(
                &mut v,
                1,
                3,
                t * 40,
                256,
                vec![
                    A::Address(hist),
                    A::Address(qn),
                    A::Address(aux[3]),
                    A::Address(rh),
                    A::Address(gated),
                    A::Address(flags),
                    A::I32(t as i32),
                ],
            );
            kernel(
                &mut v,
                1,
                4,
                40,
                256,
                vec![A::Address(hist), A::Address(qn), A::I32(t as i32)],
            );
            scan_ple(&mut v, hist, flags, 92160, 1, 8);
            scan_ple(&mut v, rh, flags, 10240, t, 9);
            if let Err(e) = self.run(
                lease,
                workspace,
                v,
                t,
                10,
                &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                &[
                    "PLE key",
                    "PLE value",
                    "PLE key norm",
                    "PLE query norm",
                    "PLE gate",
                    "PLE gated",
                    "PLE normalized",
                    "PLE conv",
                    "PLE history",
                    "PLE streams",
                ],
            ) {
                history.failed = true;
                return Err(e);
            }
        }
        Ok(residual)
    }
    pub fn read_gr<'arena, 'loan>(
        &mut self,
        residual: OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
    ) -> Result<OriginalDeviceGrRead<'arena, 'loan, 'ctx>> {
        self.read_gr_impl(residual, workspace, weights, epsilon, false)
    }
    pub fn read_gr_normed<'weight, 'arena, 'loan>(
        &mut self,
        normed: OriginalDeviceNormedResidual<'weight, 'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
    ) -> Result<OriginalDeviceGrRead<'arena, 'loan, 'ctx>> {
        if !std::ptr::eq(normed.gamma, weights[0]) || normed.epsilon.to_bits() != epsilon.to_bits()
        {
            return Err(Error::InvalidQwenShape);
        }
        self.read_gr_impl(normed.residual, workspace, weights, epsilon, true)
    }
    fn read_gr_impl<'arena, 'loan>(
        &mut self,
        mut residual: OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
        normed: bool,
    ) -> Result<OriginalDeviceGrRead<'arena, 'loan, 'ctx>> {
        self.profile_tag = if normed { "readn" } else { "read" };
        let lease = &mut residual.lease;
        self.validate(lease, workspace)?;
        if !epsilon.is_finite() || epsilon < 0. {
            return Err(Error::InvalidQwenShape);
        }
        let t = lease.rows();
        let mut h = [self.status()?; 15];
        for (i, r, n) in [
            (0, S::R, 40960),
            (1, S::GrRS, 16),
            (2, S::XHigh, 20480),
            (4, S::Lo, 1280),
            (5, S::LoHigh, 640),
            (7, S::Gated, 40960),
            (8, S::Mixed, 10240),
            (9, S::MixedHigh, 5120),
            (11, S::MixedHalf, 5120),
            (12, S::Inject, 16),
            (13, S::Block, 10240),
        ] {
            h[i] = Self::span(lease, r, n)?;
        }
        if self.profile == GrNativeProfile::HighAndLow {
            for (i, r, n) in [
                (3, S::XLow, 20480),
                (6, S::LoLow, 640),
                (10, S::MixedLow, 5120),
            ] {
                h[i] = Self::span(lease, r, n)?;
            }
        }
        let mut w = [h[0]; 4];
        for (i, n) in [40960, 6553600, 6553600, 81920].into_iter().enumerate() {
            w[i] = self.weight(lease, workspace, weights[i], n, if i == 0 { 4 } else { 2 })?;
        }
        let low = |i| {
            if self.profile == GrNativeProfile::HighAndLow {
                A::Address(h[i])
            } else {
                A::NullAddress
            }
        };
        let flags = self.status()?;
        let mut v = Vec::new();
        v.try_reserve_exact(20).map_err(|_| Error::HostAllocation)?;
        let fused = fused_scans();
        if fused {
            // the norm guard rides on the norm kernel; a normed read follows `inject_gr_fused`, which already guarded
            // this very norm (same R, rs and gamma), so nothing is left to scan
            if !normed {
                kernel(
                    &mut v,
                    3,
                    3,
                    t * 4,
                    256,
                    vec![
                        A::Address(h[0]),
                        A::Address(w[0]),
                        A::F32(epsilon),
                        A::Address(h[1]),
                        A::Address(h[2]),
                        low(3),
                        A::Address(flags),
                    ],
                );
            }
        } else {
            if !normed {
                kernel(
                    &mut v,
                    2,
                    0,
                    t * 4,
                    256,
                    vec![
                        A::Address(h[0]),
                        A::Address(w[0]),
                        A::F32(epsilon),
                        A::Address(h[1]),
                        A::Address(h[2]),
                        low(3),
                    ],
                );
            }
            kernel(
                &mut v,
                2,
                5,
                (t * 10240).div_ceil(256),
                256,
                vec![
                    A::Address(h[0]),
                    A::Address(h[1]),
                    A::Address(w[0]),
                    A::Address(flags),
                    A::I64(t as i64),
                ],
            );
        }
        let gemm = |v: &mut Vec<C>, input, lo, weight, out, n, k| {
            v.push(C::Gemm {
                input: h[input],
                weight,
                output: h[out],
                t: t as i32,
                n,
                k,
                alpha: 1.,
                beta: 0.,
            });
            if self.profile == GrNativeProfile::HighAndLow {
                v.push(C::Gemm {
                    input: h[lo],
                    weight,
                    output: h[out],
                    t: t as i32,
                    n,
                    k,
                    alpha: 1.,
                    beta: 1.,
                })
            }
        };
        gemm(&mut v, 2, 3, w[1], 4, 320, 10240);
        scan_gr(&mut v, h[4], flags, 320, t, 1);
        kernel(
            &mut v,
            2,
            1,
            (t * 320).div_ceil(256),
            256,
            vec![
                A::Address(h[4]),
                A::Address(h[5]),
                low(6),
                A::I64((t * 320) as i64),
            ],
        );
        kernel(
            &mut v,
            2,
            6,
            (t * 320).div_ceil(256),
            256,
            vec![A::Address(h[4]), A::Address(flags), A::I64(t as i64)],
        );
        gemm(&mut v, 5, 6, w[2], 7, 10240, 320);
        if !fused {
            scan_gr(&mut v, h[7], flags, 10240, t, 3);
        }
        // Original injection GEMM precedes mixed production.
        gemm(&mut v, 2, 3, w[3], 12, 4, 10240);
        scan_gr(&mut v, h[12], flags, 4, t, 6);
        if fused {
            // mix + the guards of the gated tensor (3), the products (4) and the mixed row (5)
            kernel(
                &mut v,
                3,
                4,
                (t * 2560).div_ceil(256),
                256,
                vec![
                    A::Address(h[0]),
                    A::Address(h[1]),
                    A::Address(w[0]),
                    A::Address(h[7]),
                    A::Address(h[8]),
                    A::Address(h[9]),
                    A::I64(t as i64),
                    A::Address(h[11]),
                    low(10),
                    A::Address(flags),
                ],
            );
        } else {
            kernel(
                &mut v,
                2,
                2,
                (t * 2560).div_ceil(256),
                256,
                vec![
                    A::Address(h[0]),
                    A::Address(h[1]),
                    A::Address(w[0]),
                    A::Address(h[7]),
                    A::Address(h[8]),
                    A::Address(h[9]),
                    A::I64(t as i64),
                    A::Address(h[11]),
                    low(10),
                ],
            );
            kernel(
                &mut v,
                2,
                7,
                (t * 10240).div_ceil(256),
                256,
                vec![
                    A::Address(h[0]),
                    A::Address(h[1]),
                    A::Address(w[0]),
                    A::Address(h[7]),
                    A::Address(flags),
                    A::I64(t as i64),
                ],
            );
            scan_gr(&mut v, h[8], flags, 2560, t, 5);
        }
        self.run(
            lease,
            workspace,
            v,
            t,
            8,
            &[0, 1, 2, 3, 6, 4, 5],
            &[
                "GR native norm",
                "GR native down",
                "GR native silu",
                "GR native up",
                "GR native products",
                "GR native mixed",
                "GR native inject",
                "GR native candidate",
            ],
        )?;
        Ok(OriginalDeviceGrRead {
            lease: residual.lease,
        })
    }
    /// A completed real attention/MoE producer moved the read lease into Block.
    /// Recheck its full actual Block before the Original ascending R write.
    pub fn inject_gr<'arena, 'loan>(
        &mut self,
        mut block: OriginalDeviceBlock<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        self.profile_tag = "injectchk";
        let lease = &mut block.read.lease;
        self.validate(lease, workspace)?;
        let t = lease.rows();
        let flags = self.status()?;
        let r = Self::span(lease, S::R, 40960)?;
        let b = Self::span(lease, S::Block, 10240)?;
        let inj = Self::span(lease, S::Inject, 16)?;
        // Prewrite full Block scan/drain rejects numerical errors before R is
        // modified. No host floats are treated as a device-completion witness.
        let mut check = Vec::new();
        check
            .try_reserve_exact(1)
            .map_err(|_| Error::HostAllocation)?;
        scan_gr(&mut check, b, flags, 2560, t, 7);
        self.run(
            lease,
            workspace,
            check,
            t,
            8,
            &[7],
            &[
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "GR native block",
            ],
        )?;
        self.profile_tag = "inject";
        let mut v = Vec::new();
        v.try_reserve_exact(2).map_err(|_| Error::HostAllocation)?;
        if fused_scans() {
            kernel(
                &mut v,
                3,
                6,
                (t * 10240).div_ceil(256),
                256,
                vec![
                    A::Address(r),
                    A::Address(b),
                    A::Address(inj),
                    A::I64(4),
                    A::I64(t as i64),
                    A::Address(flags),
                ],
            );
        } else {
            kernel(
                &mut v,
                2,
                3,
                (t * 10240).div_ceil(256),
                256,
                vec![
                    A::Address(r),
                    A::Address(b),
                    A::Address(inj),
                    A::I64(4),
                    A::I64(t as i64),
                ],
            );
            scan_gr(&mut v, r, flags, 10240, t, 7);
        }
        self.run(
            lease,
            workspace,
            v,
            t,
            8,
            &[7],
            &[
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "GR native candidate",
            ],
        )?;
        Ok(OriginalDeviceResidual {
            lease: block.read.lease,
        })
    }
    pub fn inject_gr_fused<'weight, 'arena, 'loan>(
        &mut self,
        mut block: OriginalDeviceBlock<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        gamma: &'weight DeviceBuffer<'ctx>,
        epsilon: f32,
    ) -> Result<OriginalDeviceNormedResidual<'weight, 'arena, 'loan, 'ctx>> {
        self.profile_tag = "injectchk";
        let lease = &mut block.read.lease;
        self.validate(lease, workspace)?;
        if !epsilon.is_finite() || epsilon < 0. {
            return Err(Error::InvalidQwenShape);
        }
        let w = self.weight(lease, workspace, gamma, 40960, 4)?;
        let t = lease.rows();
        let flags = self.status()?;
        let r = Self::span(lease, S::R, 40960)?;
        let b = Self::span(lease, S::Block, 10240)?;
        let inj = Self::span(lease, S::Inject, 16)?;
        let rs = Self::span(lease, S::GrRS, 16)?;
        let high = Self::span(lease, S::XHigh, 20480)?;
        let low = if self.profile == GrNativeProfile::HighAndLow {
            A::Address(Self::span(lease, S::XLow, 20480)?)
        } else {
            A::NullAddress
        };
        let mut check = Vec::new();
        check
            .try_reserve_exact(1)
            .map_err(|_| Error::HostAllocation)?;
        scan_gr(&mut check, b, flags, 2560, t, 7);
        self.run(
            lease,
            workspace,
            check,
            t,
            8,
            &[7],
            &[
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "GR native block",
            ],
        )?;
        self.profile_tag = "injectf";
        let mut v = Vec::new();
        v.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
        if fused_scans() {
            // write + the guards of R after the write (7) and of the next half's norm (0)
            kernel(
                &mut v,
                3,
                5,
                t * 4,
                256,
                vec![
                    A::Address(r),
                    A::Address(b),
                    A::Address(inj),
                    A::I64(4),
                    A::Address(w),
                    A::F32(epsilon),
                    A::Address(rs),
                    A::Address(high),
                    low,
                    A::Address(flags),
                ],
            );
        } else {
            kernel(
                &mut v,
                2,
                8,
                t * 4,
                256,
                vec![
                    A::Address(r),
                    A::Address(b),
                    A::Address(inj),
                    A::I64(4),
                    A::Address(w),
                    A::F32(epsilon),
                    A::Address(rs),
                    A::Address(high),
                    low,
                ],
            );
            scan_gr(&mut v, r, flags, 10240, t, 7);
            kernel(
                &mut v,
                2,
                5,
                (t * 10240).div_ceil(256),
                256,
                vec![
                    A::Address(r),
                    A::Address(rs),
                    A::Address(w),
                    A::Address(flags),
                    A::I64(t as i64),
                ],
            );
        }
        self.run(
            lease,
            workspace,
            v,
            t,
            8,
            &[7, 0],
            &[
                "GR native next norm",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "GR native candidate",
            ],
        )?;
        Ok(OriginalDeviceNormedResidual {
            residual: OriginalDeviceResidual {
                lease: block.read.lease,
            },
            gamma,
            epsilon,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        for m in [
            self.pack.take(),
            self.ple.take(),
            self.gr.take(),
            self.stage.take(),
        ]
            .into_iter()
            .flatten()
        {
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
            result = combine(result, r);
        }
        for b in [self.status.take(), self.stage_scratch.take()]
            .into_iter()
            .flatten()
        {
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
        result
    }
}
impl Drop for OriginalPromptDevice<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
