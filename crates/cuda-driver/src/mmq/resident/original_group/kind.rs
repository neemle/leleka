//! Format tables of the original grouped MMQ path (kernel kind, shared memory, format index, layout), the Context
//! constructor of the grouped workspace, and the GroupArena span view of the prompt arena.

use super::{
    BOUNDS, Context, D, Error, FORMATS, GU, GroupArena, H, HQ, IDENTITY, Layout, MmqFormat, MmqWorkspace,
    OriginalGroupBank, ROW_IDS, Result, WD, WG, X, XQ, asset, combine, ffi,
};

pub(super) fn kind(f: MmqFormat) -> u32 {
    match f {
        MmqFormat::Iq3XxsGateUp | MmqFormat::Iq3XxsDown => 18,
        MmqFormat::Iq2SGateUp | MmqFormat::Iq2SDown => 22,
        MmqFormat::Iq3SGateUp | MmqFormat::Iq3SDown => 21,
        MmqFormat::Iq2XxsGateUp => 16,
        MmqFormat::Iq2XsGateUp => 17,
        MmqFormat::Iq1MGateUp => 29,
        MmqFormat::Iq4XsGateUp => 23,
        MmqFormat::Iq4NlGateUp | MmqFormat::Iq4NlDown => 20,
        MmqFormat::Q2Down => 42,
        MmqFormat::Q8GateUp | MmqFormat::Q8Down => 8,
    }
}
pub(super) fn shared(f: MmqFormat, j: u32) -> u32 {
    128 * f.tile_stride() * 4 + j * 4 + (j * 144).div_ceil(1024) * 1024
}
/// Whether the active kernel set has the kernels of `f`: the formats of the Qwen4-35B files exist only in its images.
pub(super) fn served(f: MmqFormat, q8_experts: bool) -> bool {
    if matches!(f, MmqFormat::Q8GateUp | MmqFormat::Q8Down) && !q8_experts {
        return false;
    }
    !f.qwen4_only() || crate::arch_ptx::active_kernel_set().id == leleka_model_profile::QWEN4_35B.id
}
pub(super) fn format_index(f: MmqFormat) -> Result<usize> {
    FORMATS.iter().position(|x| *x == f).ok_or(Error::UnsupportedProjection)
}
pub(super) fn layout(f: MmqFormat, rows: u32, tokens: u32, width: u32) -> Result<Layout> {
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
    pub fn native_integer_iq3_mmq_original_grouped_workspace(&self, capacity: u32) -> Result<MmqWorkspace<'_>> {
        for k in 0..3 {
            asset(k)?;
        }
        let mut owner = self.native_integer_iq3_mmq_original_formats_workspace()?;
        let result = (|| {
            let sms = owner.experiment.as_ref().ok_or(Error::ContextPoisoned)?.sms;
            owner.original_group = Some(OriginalGroupBank::new(self, sms, capacity, false, false)?);
            Ok(())
        })();
        if let Err(e) = result {
            return combine(Err(e), owner.close());
        }
        Ok(owner)
    }
}
impl GroupArena for crate::OriginalDeviceGrRead<'_, '_, '_> {
    fn span(&self, index: usize) -> Result<(ffi::BufferHandle, usize)> {
        use crate::PrefillPhase as P;
        match index {
            X => self.lease().common_span(crate::original_prefill_arena::OriginalPromptSpan::Mixed),
            IDENTITY => self.lease().span(P::Common, "ids_identity"),
            BOUNDS => self.lease().span(P::Common, "bounds_dev"),
            WG => self.lease().span(P::Common, "grp_gu"),
            WD => self.lease().span(P::Common, "grp_d"),
            _ => moe_span(self, index),
        }
    }
}
/// The MoE-phase arena spans of a prompt read.
fn moe_span(read: &crate::OriginalDeviceGrRead<'_, '_, '_>, index: usize) -> Result<(ffi::BufferHandle, usize)> {
    use crate::PrefillPhase as P;
    match index {
        ROW_IDS => read.lease().span(P::Moe, "src_dev"),
        GU => read.lease().span(P::Moe, "GU"),
        H => read.lease().span(P::Moe, "H"),
        HQ => read.lease().span(P::Moe, "Hq"),
        XQ => read.lease().span(P::Moe, "Xq"),
        D => read.lease().span(P::Moe, "Dm"),
        _ => Err(Error::InvalidProjectionShape),
    }
}
