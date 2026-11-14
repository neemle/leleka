//! Kernel entry-name tables of the IQ head kernels and the samplers, the OriginalNativeHeadGraphResources trait that
//! exposes a verifier resource head bank, and the NativeHeadProjectionFlight state of an in-flight projection.

use super::{
    Command, DeviceBuffer, OriginalGpuStream, OriginalGraphResources, OriginalNativeHead, OriginalNativeHeadRows,
    Result,
};

pub(super) const IQ_ENTRIES: &[&str] = &[
    "head_i7_old",
    "head_i16_old",
    "head_i16_c1",
    "head_i16_c2",
    "head_i16_c4",
    "head_i16_c8",
    "head_i17_old",
    "head_i17_c1",
    "head_i17_c2",
    "head_i17_c4",
    "head_i17_c8",
    "head_i18_old",
    "head_i18_c1",
    "head_i18_c2",
    "head_i18_c4",
    "head_i18_c8",
    "head_i21_old",
    "head_i21_c1",
    "head_i21_c2",
    "head_i21_c4",
    "head_i21_c8",
    "head_i22_old",
    "head_i22_c1",
    "head_i22_c2",
    "head_i22_c4",
    "head_i22_c8",
    "head_i29_old",
    "head_i29_c1",
    "head_i29_c2",
    "head_i29_c4",
    "head_i29_c8",
    "head_embed_one",
    "head_embed_rows",
];
pub(super) const SAMPLER_ENTRIES: &[&str] = &[
    "sampler_greedy_kernel",
    "sampler_kernel",
    "sampler_one_block_kernel",
    "sampler_split_part_kernel",
    "sampler_split_merge_kernel",
];

/// Only already sealed, actual retained graph resources can expose an owned
/// head bank. Aggregate verifier resources implement this with their real field.
pub trait OriginalNativeHeadGraphResources<'ctx>: OriginalGraphResources {
    fn native_head_rows(&self) -> Result<&OriginalNativeHeadRows<'ctx>>;
    fn native_head_rows_mut(&mut self) -> Result<&mut OriginalNativeHeadRows<'ctx>>;
}

pub struct NativeHeadProjectionFlight<'a, 'ctx> {
    pub(super) head: &'a mut OriginalNativeHead<'ctx>,
    pub(super) stream: &'a mut OriginalGpuStream<'ctx>,
    pub(super) _mixed: &'a DeviceBuffer<'ctx>,
    pub(super) _logits: &'a mut DeviceBuffer<'ctx>,
    pub(super) commands: Option<Vec<Command>>,
    pub(super) active: bool,
}
