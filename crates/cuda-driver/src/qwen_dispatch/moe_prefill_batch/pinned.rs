//! Pinned sealed PTX of the MoE prefill kernels (digest-checked), kernel entry names, weight format indices, the stage
//! table (slot, elements, bytes), status decoding, step order, role bindings and the Context constructor.

use super::{
    Bindings, Context, EXPERTS, Error, F16, F32, FF, GdnNativeFormat, MOE_PTX_LEN, MOE_PTX_SHA256, MoeBatchStage,
    MoeKernel, MoePrefillBatch, N, ROLES, Result, Role, SELECTED, SLOTS, STAGES, STATUS_BYTES, Step, ffi,
};

pub(super) fn pinned(ptx: &'static [u8], len: usize, digest: [u8; 32]) -> Result<&'static [u8]> {
    if ptx.last() != Some(&0) || !ptx[..ptx.len() - 1].is_ascii() || ptx[..ptx.len() - 1].contains(&0) {
        return Err(Error::InvalidDriverValue("MoE prefill artifact encoding"));
    }
    let body = &ptx[..ptx.len() - 1];
    if len == 0 || digest == [0; 32] {
        return Err(Error::InvalidDriverValue("MoE prefill artifact pin is unset (TODO-ROOT)"));
    }
    if body.len() != len || crate::qwen_ffi::sha256(body) != digest {
        return Err(Error::InvalidDriverValue("MoE prefill artifact digest"));
    }
    Ok(ptx)
}
pub(crate) fn prefill_asset() -> Result<&'static [u8]> {
    pinned(concat!(include_str!("../../offline_moe_prefill.ptx"), "\0").as_bytes(), MOE_PTX_LEN, MOE_PTX_SHA256)
}
impl MoeKernel {
    pub(crate) fn entry(self) -> &'static std::ffi::CStr {
        match self {
            Self::Zero => c"leleka_moe_prefill_zero",
            Self::FiniteF32 => c"leleka_moe_prefill_finite_f32",
            Self::FiniteF16 => c"leleka_moe_prefill_finite_f16",
            Self::MixedPack => c"leleka_moe_prefill_mixed_pack",
            Self::Route => c"leleka_moe_prefill_route",
            Self::SwigluPair => c"leleka_moe_prefill_swiglu_pair",
            Self::Combine => c"leleka_moe_prefill_combine",
        }
    }
    pub(super) const fn index(self) -> usize {
        self as usize
    }
}
pub(super) const fn format_index(format: GdnNativeFormat) -> usize {
    match format {
        GdnNativeFormat::Q8_0 => 0,
        GdnNativeFormat::Q4K => 1,
        GdnNativeFormat::Q5K => 2,
        GdnNativeFormat::Q6K => 3,
        GdnNativeFormat::Iq4Nl => 4,
        GdnNativeFormat::Iq4Xs => 5,
    }
}

/// 1-D launch of 256-thread blocks covering `n` items.
pub(super) fn linear(n: usize) -> Result<([u32; 3], [u32; 3])> {
    let blocks = u32::try_from(n.div_ceil(256)).map_err(|_| Error::InvalidQwenShape)?;
    Ok(([blocks.max(1), 1, 1], [256, 1, 1]))
}
impl MoeBatchStage {
    pub(super) const fn slot(self) -> usize {
        self as usize
    }
    /// Number of scanned elements of the whole buffer for `tokens` rows.
    pub const fn elements(self, tokens: usize) -> usize {
        match self {
            Self::MixedH | Self::Shared | Self::Bo => tokens * N,
            Self::Logits => tokens * EXPERTS,
            Self::RouteWeights => tokens * SELECTED,
            Self::SGate | Self::SUp | Self::ShH => tokens * FF,
            Self::Sg => tokens,
        }
    }
    pub(super) const fn is_half(self) -> bool {
        matches!(self, Self::MixedH | Self::ShH)
    }
    pub(super) fn bytes(self, tokens: usize) -> usize {
        self.elements(tokens) * if self.is_half() { F16 } else { F32 }
    }
}

/// Used slots are exactly 0 (finite) or 1 (non-finite); unused slots must be zero. Anything else is a driver
/// witness error, never a numerical refusal.
pub(super) fn decode_statuses(bytes: &[u8], checks: usize) -> Result<Option<MoeBatchStage>> {
    if bytes.len() != STATUS_BYTES || checks > SLOTS {
        return Err(Error::InvalidQwenShape);
    }
    let mut refusal = None;
    for (i, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let value = u32::from_le_bytes(*word);
        if value & !1 != 0 || (i >= checks && value != 0) {
            return Err(Error::InvalidDriverValue("MoE batch numeric witness"));
        }
        if value != 0 && refusal.is_none() {
            refusal = Some(STAGES[i]);
        }
    }
    Ok(refusal)
}
impl Step {
    pub(super) const fn next(self) -> Self {
        match self {
            Self::Images => Self::Router,
            Self::Router => Self::Gate,
            Self::Gate => Self::Up,
            Self::Up => Self::Swiglu,
            Self::Swiglu => Self::Down,
            Self::Down => Self::Scalar,
            Self::Scalar => Self::Combine,
            Self::Combine | Self::Done => Self::Done,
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
    pub fn moe_prefill_batch(&self) -> Result<MoePrefillBatch<'_>> {
        MoePrefillBatch::new(self)
    }
}
