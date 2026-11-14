//! Context entry point of the Original QSA prompt device, plus lookup of native weight block sizes and entries per
//! quantization kind and of the arena and common spans a chunk read exposes.

use super::{
    Context, OriginalDeviceGrRead, OriginalQsaPromptDevice, PrefillPhase, QsaNativeKind, QsaNativePacking, Result, S,
    ffi,
};

impl<'ctx> Context<'ctx> {
    pub fn original_qsa_prompt_device(
        &'ctx self,
        capacity: usize,
        packing: QsaNativePacking,
    ) -> Result<OriginalQsaPromptDevice<'ctx>> {
        OriginalQsaPromptDevice::new(self, capacity, packing)
    }
}
pub(super) fn native_block(kind: QsaNativeKind) -> usize {
    match kind {
        QsaNativeKind::Q4K => 144,
        QsaNativeKind::Q5K => 176,
        QsaNativeKind::Q6K => 210,
        QsaNativeKind::Iq4Xs => 136,
    }
}
pub(super) fn native_entry(kind: QsaNativeKind) -> usize {
    match kind {
        QsaNativeKind::Q4K => 0,
        QsaNativeKind::Q5K => 1,
        QsaNativeKind::Q6K => 2,
        QsaNativeKind::Iq4Xs => 3,
    }
}
pub(super) fn arena_span(
    read: &OriginalDeviceGrRead<'_, '_, '_>,
    name: &str,
    width: usize,
) -> Result<ffi::BufferHandle> {
    let (h, n) = read.lease().span(PrefillPhase::Qsa, name)?;
    h.checked_subspan(n, 0, read.rows() * width)
}
pub(super) fn common(read: &OriginalDeviceGrRead<'_, '_, '_>, role: S, width: usize) -> Result<ffi::BufferHandle> {
    let (h, n) = read.lease().common_span(role)?;
    h.checked_subspan(n, 0, read.rows() * width)
}
