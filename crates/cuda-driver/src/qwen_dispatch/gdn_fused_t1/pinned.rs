//! Pinned sealed PTX of the fused GDN T1 kernels (digest-checked), kernel entry names and indices, the finite-scan
//! stage table (slot, element count, bytes), status decoding in source order, launch geometry and the role bindings.

use super::{
    Bindings, C, Context, Error, F32, FUSED_PTX_LEN, FUSED_PTX_SHA256, FusedKernel, GdnFusedStage, GdnFusedT1,
    HISTORY_WORDS, HV, ROLES, Result, Role, SLOTS, STATE_WORDS, STATUS_BYTES, Step, VALUES, ffi,
};

pub(super) fn pinned(ptx: &'static [u8], len: usize, digest: [u8; 32]) -> Result<&'static [u8]> {
    if ptx.last() != Some(&0) || !ptx[..ptx.len() - 1].is_ascii() || ptx[..ptx.len() - 1].contains(&0) {
        return Err(Error::InvalidDriverValue("GDN fused T1 artifact encoding"));
    }
    let body = &ptx[..ptx.len() - 1];
    if len == 0 || digest == [0; 32] {
        return Err(Error::InvalidDriverValue("GDN fused T1 artifact pin is unset (TODO-ROOT)"));
    }
    if body.len() != len || crate::qwen_ffi::sha256(body) != digest {
        return Err(Error::InvalidDriverValue("GDN fused T1 artifact digest"));
    }
    Ok(ptx)
}
pub(crate) fn fused_asset() -> Result<&'static [u8]> {
    pinned(concat!(include_str!("../../offline_gdn_fused_t1.ptx"), "\0").as_bytes(), FUSED_PTX_LEN, FUSED_PTX_SHA256)
}
impl FusedKernel {
    pub(crate) fn entry(self) -> &'static std::ffi::CStr {
        match self {
            Self::Zero => c"leleka_gdn_fused_zero",
            Self::FiniteF32 => c"leleka_gdn_fused_finite_f32",
            Self::CopyF32 => c"leleka_gdn_fused_copy_f32",
            Self::ConvL2 => c"leleka_gdn_fused_conv_l2",
            Self::Ab => c"leleka_gdn_fused_ab",
            Self::StepNorm => c"leleka_gdn_fused_step_norm",
            Self::ReplayState => c"leleka_gdn_fused_verify_replay_state",
        }
    }
    pub(super) const fn index(self) -> usize {
        self as usize
    }
}
pub(super) fn linear(n: usize) -> Result<([u32; 3], [u32; 3])> {
    let blocks = u32::try_from(n.div_ceil(256)).map_err(|_| Error::InvalidQwenShape)?;
    Ok(([blocks.max(1), 1, 1], [256, 1, 1]))
}
impl GdnFusedStage {
    pub(super) const fn slot(self) -> usize {
        self as usize
    }
    /// Number of scanned f32 words of the whole buffer.
    pub const fn elements(self) -> usize {
        match self {
            Self::Qkv | Self::H => C,
            Self::Z | Self::Y => VALUES,
            Self::NextHistory => HISTORY_WORDS,
            Self::RawAlpha | Self::RawBeta | Self::Gate | Self::Beta => HV,
            Self::State => STATE_WORDS,
        }
    }
    pub(super) const fn bytes(self) -> usize {
        self.elements() * F32
    }
}

/// Used slots are exactly 0 (finite) or 1 (non-finite); unused slots must be zero. Anything else is a driver
/// witness error, never a numerical refusal.
pub(super) fn decode_statuses(bytes: &[u8], checks: usize) -> Result<Option<GdnFusedStage>> {
    if bytes.len() != STATUS_BYTES || checks > SLOTS {
        return Err(Error::InvalidQwenShape);
    }
    for (i, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let value = u32::from_le_bytes(*word);
        if value & !1 != 0 || (i >= checks && value != 0) {
            return Err(Error::InvalidDriverValue("GDN fused T1 numeric witness"));
        }
    }
    // Z may be projected early, but numeric arbitration follows the actual Original source-stage order.
    let priority = [
        GdnFusedStage::Qkv,
        GdnFusedStage::NextHistory,
        GdnFusedStage::H,
        GdnFusedStage::RawAlpha,
        GdnFusedStage::RawBeta,
        GdnFusedStage::Gate,
        GdnFusedStage::Beta,
        GdnFusedStage::Z,
        GdnFusedStage::Y,
        GdnFusedStage::State,
    ];
    Ok(priority.into_iter().find(|stage| {
        u32::from_le_bytes(bytes[stage.slot() * 4..stage.slot() * 4 + 4].try_into().expect("admitted status extent"))
            != 0
    }))
}
impl Step {
    pub(super) const fn next(self) -> Self {
        match self {
            Self::Inputs => Self::Seed,
            Self::Seed => Self::Conv,
            Self::Conv => Self::Ab,
            Self::Ab => Self::Norm,
            Self::Norm => Self::Fetch,
            Self::Fetch | Self::Done => Self::Done,
        }
    }
}
impl Bindings {
    pub(super) fn new() -> Self {
        Self { slots: [None; ROLES] }
    }
    pub(super) fn bind(&mut self, role: Role, handle: ffi::BufferHandle, bytes: usize) -> Result<()> {
        if let Some((bound, size)) = self.slots[role as usize] {
            return if bound == handle && size == bytes { Ok(()) } else { Err(Error::InvalidQwenShape) };
        }
        for (other, size) in self.slots.iter().flatten() {
            if handle.overlaps(bytes, *other, *size) {
                return Err(Error::OutputAliasesInput);
            }
        }
        self.slots[role as usize] = Some((handle, bytes));
        Ok(())
    }
    pub(super) fn get(&self, role: Role) -> Result<(ffi::BufferHandle, usize)> {
        self.slots[role as usize].ok_or(Error::InvalidQwenShape)
    }
}

impl Context<'_> {
    pub fn gdn_fused_t1(&self) -> Result<GdnFusedT1<'_>> {
        GdnFusedT1::new(self)
    }
}
