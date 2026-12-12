//! Pinned sealed PTX of the batched GDN prefill and dequantization kernels (digest-checked), kernel entry names, the
//! GGUF weight formats, the stage table (slot, elements, bytes), status decoding, step order and role bindings.

use super::{
    Bindings, DEQUANT_PTX_LEN, DEQUANT_PTX_SHA256, Error, F16, F32, Functions, GdnBatchStage, GdnNativeFormat,
    GdnStream, GdnWidths, Kernel, PREFILL_PTX_LEN, PREFILL_PTX_SHA256, ROLES, Result, Role, SLOTS, STAGES,
    STATUS_BYTES, Step, ffi,
};

pub(super) fn pinned(ptx: &'static [u8], len: usize, digest: [u8; 32], what: &'static str) -> Result<&'static [u8]> {
    if ptx.last() != Some(&0) || !ptx[..ptx.len() - 1].is_ascii() || ptx[..ptx.len() - 1].contains(&0) {
        return Err(Error::InvalidDriverValue(what));
    }
    let body = &ptx[..ptx.len() - 1];
    if len == 0 || digest == [0; 32] {
        return Err(Error::InvalidDriverValue("GDN prefill artifact pin is unset (TODO-ROOT)"));
    }
    if body.len() != len || crate::qwen_ffi::sha256(body) != digest {
        return Err(Error::InvalidDriverValue(what));
    }
    Ok(ptx)
}
pub(crate) fn prefill_asset() -> Result<&'static [u8]> {
    pinned(
        concat!(include_str!("../../offline_gdn_prefill.ptx"), "\0").as_bytes(),
        PREFILL_PTX_LEN,
        PREFILL_PTX_SHA256,
        "GDN prefill artifact digest",
    )
}
pub(crate) fn dequant_asset() -> Result<&'static [u8]> {
    pinned(
        concat!(include_str!("../../offline_native_dequant_f16.ptx"), "\0").as_bytes(),
        DEQUANT_PTX_LEN,
        DEQUANT_PTX_SHA256,
        "native dequant artifact digest",
    )
}
/// The C entry name of every kernel, in the declaration order of `Kernel` (`Kernel::index`).
const ENTRIES: [&std::ffi::CStr; 17] = [
    c"leleka_gdn_prefill_zero",
    c"leleka_gdn_prefill_finite_f32",
    c"leleka_gdn_prefill_finite_f16",
    c"leleka_gdn_prefill_mixed_pack",
    c"leleka_gdn_prefill_gates",
    c"leleka_gdn_prefill_conv",
    c"leleka_gdn_prefill_conv_tiled",
    c"leleka_gdn_prefill_conv_hist",
    c"leleka_gdn_prefill_l2",
    c"leleka_gdn_prefill_rec_cols_pipe",
    c"leleka_gdn_prefill_out_norm",
    c"leleka_native_dequant_f16_q8_0",
    c"leleka_native_dequant_f16_q4_k",
    c"leleka_native_dequant_f16_q5_k",
    c"leleka_native_dequant_f16_q6_k",
    c"leleka_native_dequant_f16_iq4_nl",
    c"leleka_native_dequant_f16_iq4_xs",
];
impl Kernel {
    pub(crate) fn entry(self) -> &'static std::ffi::CStr {
        ENTRIES[self.index()]
    }
    pub(super) const fn is_dequant(self) -> bool {
        matches!(
            self,
            Self::DequantQ8_0
                | Self::DequantQ4K
                | Self::DequantQ5K
                | Self::DequantQ6K
                | Self::DequantIq4Nl
                | Self::DequantIq4Xs
        )
    }
    pub(super) const fn index(self) -> usize {
        self as usize
    }
}

/// 1-D launch of 256-thread blocks covering `n` items (`blocks_for(n)` of the original).
pub(super) fn linear(n: usize) -> Result<([u32; 3], [u32; 3])> {
    let blocks = u32::try_from(n.div_ceil(256)).map_err(|_| Error::InvalidQwenShape)?;
    Ok(([blocks.max(1), 1, 1], [256, 1, 1]))
}
impl GdnNativeFormat {
    /// The `ggml_type` number the original dispatches on.
    pub const fn ggml_type(self) -> u32 {
        match self {
            Self::Q8_0 => 8,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Iq4Nl => 20,
            Self::Iq4Xs => 23,
        }
    }
    /// (values per block, bytes per block).
    pub(super) const fn block(self) -> (usize, usize) {
        match self {
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Iq4Nl => (32, 18),
            Self::Iq4Xs => (256, 136),
        }
    }
    pub(super) const fn kernel(self) -> Kernel {
        match self {
            Self::Q8_0 => Kernel::DequantQ8_0,
            Self::Q4K => Kernel::DequantQ4K,
            Self::Q5K => Kernel::DequantQ5K,
            Self::Q6K => Kernel::DequantQ6K,
            Self::Iq4Nl => Kernel::DequantIq4Nl,
            Self::Iq4Xs => Kernel::DequantIq4Xs,
        }
    }
    /// Exact byte size of a `rows x cols` row-major matrix of blocks.
    pub fn matrix_bytes(self, rows: usize, cols: usize) -> Result<usize> {
        let (elements, bytes) = self.block();
        if rows == 0 || cols == 0 || !cols.is_multiple_of(elements) {
            return Err(Error::InvalidQwenShape);
        }
        (cols / elements).checked_mul(bytes).and_then(|row| row.checked_mul(rows)).ok_or(Error::InvalidQwenShape)
    }
}
impl GdnStream {
    /// The legacy default (null) stream, for adapters that run on it.
    #[allow(dead_code)] // Used by host-side adapters and tests.
    pub(crate) const fn default_stream() -> Self {
        Self(0)
    }
    /// An adapter-owned stream address; zero means the default stream.
    #[allow(dead_code)] // Minted by the closed vendor-stream adapter.
    pub(crate) const fn from_raw(address: usize) -> Self {
        Self(address)
    }
    pub(crate) const fn address(self) -> usize {
        self.0
    }
}
impl GdnBatchStage {
    pub(super) const fn slot(self) -> usize {
        self as usize
    }
    /// Number of scanned elements of the whole buffer for `tokens` rows.
    pub const fn elements(self, tokens: usize) -> usize {
        self.elements_of(tokens, GdnWidths::of(crate::FLASH_NEXT.geometry.dims()))
    }
    /// Number of scanned elements of the whole buffer for `tokens` rows of the model with widths `w`.
    pub(super) const fn elements_of(self, tokens: usize, w: GdnWidths) -> usize {
        match self {
            Self::MixedH | Self::Bo => tokens * w.n,
            Self::Qkv | Self::ConvH | Self::Qk => tokens * w.conv,
            Self::Z | Self::Readout | Self::Y | Self::Y16 => tokens * w.value,
            Self::Ab => tokens * w.ab_width(),
            Self::Gate | Self::Beta => tokens * w.heads,
            Self::NextHistory => w.history_words(),
            Self::NextState => w.state_words(),
            // Written by the kernel; never scanned as a buffer.
            Self::StateSteps => 0,
        }
    }
    pub(super) const fn is_half(self) -> bool {
        matches!(self, Self::MixedH | Self::Y16)
    }
    pub(super) fn bytes(self, tokens: usize) -> usize {
        self.elements(tokens) * if self.is_half() { F16 } else { F32 }
    }
}

/// Decode the staged status words. Used slots are exactly 0 (finite) or 1
/// (non-finite); unused slots must be zero. Anything else is a driver witness
/// error, never a numerical refusal.
pub(super) fn decode_statuses(bytes: &[u8], checks: usize) -> Result<Option<GdnBatchStage>> {
    if bytes.len() != STATUS_BYTES || checks > SLOTS {
        return Err(Error::InvalidQwenShape);
    }
    let mut refusal = None;
    for (i, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let value = u32::from_le_bytes(*word);
        if value & !1 != 0 || (i >= checks && value != 0) {
            return Err(Error::InvalidDriverValue("GDN batch numeric witness"));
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
            Self::Images => Self::Qkv,
            Self::Qkv => Self::Z,
            Self::Z => Self::Ab,
            Self::Ab => Self::Gates,
            Self::Gates => Self::Conv,
            Self::Conv => Self::L2,
            Self::L2 => Self::Recurrence,
            Self::Recurrence => Self::OutNorm,
            Self::OutNorm => Self::Out,
            Self::Out | Self::Done => Self::Done,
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
impl Functions {
    pub(super) fn get(&self, kernel: Kernel) -> ffi::FunctionHandle {
        self.all[kernel.index()]
    }
}
