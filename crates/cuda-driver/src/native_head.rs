//! Literal Original compressed NativeHead/NativeEmbed and verification head banks.
//! These are actual numerical owners, never session or accepted-prefix certificates.
#[path = "native_head_ffi.rs"]
#[allow(unsafe_code)]
mod abi;
#[path = "native_head_mapped.rs"]
#[allow(unsafe_code)]
mod mapped;
use crate::original_gpu_schedule::{
    OriginalCapture, OriginalGpuStream, OriginalGraphResources, resources,
};
use crate::{Context, DeviceBuffer, Error, Result, SamplerParams, SamplerPath, combine};
use abi::{Arg, Command, Module};
use mapped::MappedAllocation;
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};
// Only integration's pinned compiled Original assets can replace these None values.
const NATIVE_ASSET_PIN: Option<(usize, [u8; 32])> = Some((7398534, [129, 163, 153, 12, 20, 62, 69, 29, 172, 121, 72, 98, 207, 115, 63, 95, 65, 33, 245, 42, 160, 112, 80, 197, 110, 6, 28, 23, 99, 209, 71, 154]));
const IQ_ASSET_PIN: Option<(usize, [u8; 32])> = Some((753629, [102, 211, 230, 34, 238, 79, 184, 182, 113, 146, 138, 115, 218, 231, 3, 133, 228, 65, 93, 180, 122, 213, 52, 45, 94, 176, 210, 80, 123, 234, 181, 228]));
const SAMPLER_ASSET_PIN: Option<(usize, [u8; 32])> = Some((497892, [134, 61, 177, 61, 198, 80, 35, 32, 110, 177, 164, 95, 41, 212, 185, 144, 166, 89, 87, 186, 21, 215, 131, 194, 50, 155, 189, 136, 236, 97, 51, 63]));
const RESERVE: usize = 128 * 1024 * 1024;
/// Actual sampling inputs, not a row, graph, or accepted-prefix certificate.
#[derive(Clone, Copy)]
pub struct NativeHeadSampling<'a, 'ctx> {
    pub position: u64,
    pub params: SamplerParams,
    pub history: Option<&'a DeviceBuffer<'ctx>>,
    pub history_len: usize,
    pub path: SamplerPath,
    pub enabled: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeHeadDispatch {
    pub multi_exact: bool,
    pub old_iq: bool,
}

#[path = "mtp_original_native_embedding.rs"]
pub(crate) mod mtp_embedding;
pub use mtp_embedding::OriginalMtpNativeEmbedding;
struct Kernels {
    native: Option<Module>,
    iq: Option<Module>,
    sampler: Option<Module>,
    /// `chain_window.ptx` (claude/chain-kernels), loaded only when a chain group that launches from the head module set is on.
    chain: Option<Module>,
}
struct SamplingScratch<'ctx> {
    stream: usize,
    buffer: Option<DeviceBuffer<'ctx>>,
    entries: usize,
    failed: usize,
    retired: Vec<DeviceBuffer<'ctx>>,
}
// C++ MtpDrafter borrows NativeHead::weights() from the model-owned head.  The
// direct Rust port keeps that exact allocation, but represents the model-owner
// lifetime with Rc so a retained MTP graph cannot outlive the allocation during
// teardown.  This is an ownership translation only: it never copies or
// repacks the vocabulary matrix.
struct HeadOwned<'ctx> {
    context: &'ctx Context<'ctx>,
    weights: Option<Rc<DeviceBuffer<'ctx>>>,
    scalar_q8: Option<DeviceBuffer<'ctx>>,
    kernels: Option<Kernels>,
    kind: u32,
    n: usize,
    vocab: usize,
    dispatch: NativeHeadDispatch,
    failed: Cell<bool>,
    sampling: RefCell<Vec<SamplingScratch<'ctx>>>,
}
pub struct OriginalNativeHead<'ctx> {
    inner: Rc<HeadOwned<'ctx>>,
}
/// Real fixed-T mixed, quantized activation, logits and mapped sampler output.
/// All graph-referenced owners stay in the closed graph resource itself.
pub struct OriginalNativeHeadRows<'ctx> {
    head: Rc<HeadOwned<'ctx>>,
    mixed: Option<DeviceBuffer<'ctx>>,
    q8: Option<DeviceBuffer<'ctx>>,
    logits: Option<DeviceBuffer<'ctx>>,
    mapped: Option<MappedAllocation>,
    commands: RefCell<Vec<Command>>,
    t: usize,
    failed: Cell<bool>,
}
pub struct NativeHeadFlight<'a, 'ctx> {
    rows: &'a mut OriginalNativeHeadRows<'ctx>,
    stream: &'a mut OriginalGpuStream<'ctx>,
    active: bool,
}
pub struct NativeHeadSelection {
    ids: Box<[i32]>,
    position: u64,
    vocabulary: usize,
}
struct EmbedOwned<'ctx> {
    context: &'ctx Context<'ctx>,
    mapped: Option<MappedAllocation>,
    device: Option<DeviceBuffer<'ctx>>,
    kernels: Option<Module>,
    kind: u32,
    n: usize,
    vocab: usize,
    row: usize,
    failed: Cell<bool>,
}
pub struct OriginalNativeEmbed<'ctx> {
    inner: Rc<EmbedOwned<'ctx>>,
}
pub struct NativeEmbedFlight<'a, 'ctx> {
    embed: &'a OriginalNativeEmbed<'ctx>,
    stream: &'a mut OriginalGpuStream<'ctx>,
    _output: &'a mut DeviceBuffer<'ctx>,
    commands: Option<Command>,
    active: bool,
}
pub struct OriginalNativeEmbedRows<'ctx> {
    embed: Rc<EmbedOwned<'ctx>>,
    tokens: Option<DeviceBuffer<'ctx>>,
    output: Option<DeviceBuffer<'ctx>>,
    commands: RefCell<Vec<Command>>,
    t: usize,
}

const NATIVE_ENTRIES: &[&str] = &[
    "head_quant",
    "head_n2_s0",
    "head_n2_s1",
    "head_n2_t2_large",
    "head_n2_t2_small",
    "head_n2_t2_upstream",
    "head_n2_t3_large",
    "head_n2_t3_small",
    "head_n2_t3_upstream",
    "head_n2_t4_large",
    "head_n2_t4_small",
    "head_n2_t4_upstream",
    "head_n2_t5_large",
    "head_n2_t5_small",
    "head_n2_t5_upstream",
    "head_n2_t6_large",
    "head_n2_t6_small",
    "head_n2_t6_upstream",
    "head_n2_t7_large",
    "head_n2_t7_small",
    "head_n2_t7_upstream",
    "head_n2_t8_large",
    "head_n2_t8_small",
    "head_n2_t8_upstream",
    "head_n6_s0",
    "head_n6_s1",
    "head_n6_t2_large",
    "head_n6_t2_small",
    "head_n6_t2_upstream",
    "head_n6_t3_large",
    "head_n6_t3_small",
    "head_n6_t3_upstream",
    "head_n6_t4_large",
    "head_n6_t4_small",
    "head_n6_t4_upstream",
    "head_n6_t5_large",
    "head_n6_t5_small",
    "head_n6_t5_upstream",
    "head_n6_t6_large",
    "head_n6_t6_small",
    "head_n6_t6_upstream",
    "head_n6_t7_large",
    "head_n6_t7_small",
    "head_n6_t7_upstream",
    "head_n6_t8_large",
    "head_n6_t8_small",
    "head_n6_t8_upstream",
    "head_n8_s0",
    "head_n8_s1",
    "head_n8_t2_large",
    "head_n8_t2_small",
    "head_n8_t2_upstream",
    "head_n8_t3_large",
    "head_n8_t3_small",
    "head_n8_t3_upstream",
    "head_n8_t4_large",
    "head_n8_t4_small",
    "head_n8_t4_upstream",
    "head_n8_t5_large",
    "head_n8_t5_small",
    "head_n8_t5_upstream",
    "head_n8_t6_large",
    "head_n8_t6_small",
    "head_n8_t6_upstream",
    "head_n8_t7_large",
    "head_n8_t7_small",
    "head_n8_t7_upstream",
    "head_n8_t8_large",
    "head_n8_t8_small",
    "head_n8_t8_upstream",
    "head_n20_s0",
    "head_n20_s1",
    "head_n20_t2_large",
    "head_n20_t2_small",
    "head_n20_t2_upstream",
    "head_n20_t3_large",
    "head_n20_t3_small",
    "head_n20_t3_upstream",
    "head_n20_t4_large",
    "head_n20_t4_small",
    "head_n20_t4_upstream",
    "head_n20_t5_large",
    "head_n20_t5_small",
    "head_n20_t5_upstream",
    "head_n20_t6_large",
    "head_n20_t6_small",
    "head_n20_t6_upstream",
    "head_n20_t7_large",
    "head_n20_t7_small",
    "head_n20_t7_upstream",
    "head_n20_t8_large",
    "head_n20_t8_small",
    "head_n20_t8_upstream",
    "head_n11_s0",
    "head_n11_s1",
    "head_n11_t2_large",
    "head_n11_t2_small",
    "head_n11_t2_upstream",
    "head_n11_t3_large",
    "head_n11_t3_small",
    "head_n11_t3_upstream",
    "head_n11_t4_large",
    "head_n11_t4_small",
    "head_n11_t4_upstream",
    "head_n11_t5_large",
    "head_n11_t5_small",
    "head_n11_t5_upstream",
    "head_n11_t6_large",
    "head_n11_t6_small",
    "head_n11_t6_upstream",
    "head_n11_t7_large",
    "head_n11_t7_small",
    "head_n11_t7_upstream",
    "head_n11_t8_large",
    "head_n11_t8_small",
    "head_n11_t8_upstream",
    "head_n12_s0",
    "head_n12_s1",
    "head_n12_t2_large",
    "head_n12_t2_small",
    "head_n12_t2_upstream",
    "head_n12_t3_large",
    "head_n12_t3_small",
    "head_n12_t3_upstream",
    "head_n12_t4_large",
    "head_n12_t4_small",
    "head_n12_t4_upstream",
    "head_n12_t5_large",
    "head_n12_t5_small",
    "head_n12_t5_upstream",
    "head_n12_t6_large",
    "head_n12_t6_small",
    "head_n12_t6_upstream",
    "head_n12_t7_large",
    "head_n12_t7_small",
    "head_n12_t7_upstream",
    "head_n12_t8_large",
    "head_n12_t8_small",
    "head_n12_t8_upstream",
    "head_n13_s0",
    "head_n13_s1",
    "head_n13_t2_large",
    "head_n13_t2_small",
    "head_n13_t2_upstream",
    "head_n13_t3_large",
    "head_n13_t3_small",
    "head_n13_t3_upstream",
    "head_n13_t4_large",
    "head_n13_t4_small",
    "head_n13_t4_upstream",
    "head_n13_t5_large",
    "head_n13_t5_small",
    "head_n13_t5_upstream",
    "head_n13_t6_large",
    "head_n13_t6_small",
    "head_n13_t6_upstream",
    "head_n13_t7_large",
    "head_n13_t7_small",
    "head_n13_t7_upstream",
    "head_n13_t8_large",
    "head_n13_t8_small",
    "head_n13_t8_upstream",
    "head_n14_s0",
    "head_n14_s1",
    "head_n14_t2_large",
    "head_n14_t2_small",
    "head_n14_t2_upstream",
    "head_n14_t3_large",
    "head_n14_t3_small",
    "head_n14_t3_upstream",
    "head_n14_t4_large",
    "head_n14_t4_small",
    "head_n14_t4_upstream",
    "head_n14_t5_large",
    "head_n14_t5_small",
    "head_n14_t5_upstream",
    "head_n14_t6_large",
    "head_n14_t6_small",
    "head_n14_t6_upstream",
    "head_n14_t7_large",
    "head_n14_t7_small",
    "head_n14_t7_upstream",
    "head_n14_t8_large",
    "head_n14_t8_small",
    "head_n14_t8_upstream",
    "head_n23_s0",
    "head_n23_s1",
    "head_n23_t2_large",
    "head_n23_t2_small",
    "head_n23_t2_upstream",
    "head_n23_t3_large",
    "head_n23_t3_small",
    "head_n23_t3_upstream",
    "head_n23_t4_large",
    "head_n23_t4_small",
    "head_n23_t4_upstream",
    "head_n23_t5_large",
    "head_n23_t5_small",
    "head_n23_t5_upstream",
    "head_n23_t6_large",
    "head_n23_t6_small",
    "head_n23_t6_upstream",
    "head_n23_t7_large",
    "head_n23_t7_small",
    "head_n23_t7_upstream",
    "head_n23_t8_large",
    "head_n23_t8_small",
    "head_n23_t8_upstream",
    "head_n42_s0",
    "head_n42_s1",
    "head_n42_t2_large",
    "head_n42_t2_small",
    "head_n42_t2_upstream",
    "head_n42_t3_large",
    "head_n42_t3_small",
    "head_n42_t3_upstream",
    "head_n42_t4_large",
    "head_n42_t4_small",
    "head_n42_t4_upstream",
    "head_n42_t5_large",
    "head_n42_t5_small",
    "head_n42_t5_upstream",
    "head_n42_t6_large",
    "head_n42_t6_small",
    "head_n42_t6_upstream",
    "head_n42_t7_large",
    "head_n42_t7_small",
    "head_n42_t7_upstream",
    "head_n42_t8_large",
    "head_n42_t8_small",
    "head_n42_t8_upstream",
];
const IQ_ENTRIES: &[&str] = &[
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
const SAMPLER_ENTRIES: &[&str] = &[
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
    head: &'a mut OriginalNativeHead<'ctx>,
    stream: &'a mut OriginalGpuStream<'ctx>,
    _mixed: &'a DeviceBuffer<'ctx>,
    _logits: &'a mut DeviceBuffer<'ctx>,
    commands: Option<Vec<Command>>,
    active: bool,
}

#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod alias_tests {
    use super::*;

    fn payload(bytes: usize) -> Vec<u8> {
        (0..bytes).map(|k| (k as u8).wrapping_mul(7).wrapping_add((k >> 8) as u8)).collect()
    }

    /// Needs any CUDA device: `cargo test -p leleka-cuda-driver --features cuda-driver --lib -- --ignored mapped_table_alias`.
    /// The alias `table_alias` returns is exactly a borrowed `DeviceBuffer` over a `cuMemHostAlloc` block's device pointer.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn mapped_table_alias_reads_the_host_bytes_and_costs_no_device_memory() {
        let driver = crate::Driver::load().unwrap();
        let context = driver.device(0).unwrap().create_context(256 << 20).unwrap();
        let bytes = 1360 * 1024;
        let expected = payload(bytes);
        let guard = context.enter().unwrap();
        let mapped = MappedAllocation::new(bytes);
        guard.finish().unwrap();
        let mut mapped = mapped.unwrap();
        mapped.write(0, &expected).unwrap();
        let handle = crate::ffi::BufferHandle::registered_bank_alias(mapped.address(0, bytes).unwrap(), bytes).unwrap();
        let alias = DeviceBuffer { context: &context, handle: Some(handle), bytes, _thread: std::marker::PhantomData, borrowed: true };
        assert_eq!(context.allocated_bytes(), 0, "an alias is not charged");
        let mut back = vec![0u8; bytes];
        alias.copy_to(&mut back).unwrap();
        assert!(back == expected, "the device reads the host copy through the alias");
        // dropping or releasing an alias frees nothing: a second alias of the same block still reads it
        drop(alias);
        let again = DeviceBuffer { context: &context, handle: Some(handle), bytes, _thread: std::marker::PhantomData, borrowed: true };
        let mut back = vec![0u8; bytes];
        again.copy_to(&mut back).unwrap();
        assert!(back == expected);
        again.release().unwrap();
        assert_eq!(context.allocated_bytes(), 0);
        let guard = context.enter().unwrap();
        let closed = mapped.close();
        guard.finish().unwrap();
        closed.unwrap();
    }

    /// Needs an sm_120 device (the sealed IQ PTX of the head/embedding): run on the 5090 server.
    #[test]
    #[ignore = "needs an sm_120 CUDA device (sealed PTX)"]
    fn native_embed_table_alias_reads_the_same_bytes_and_costs_no_device_memory() {
        let driver = crate::Driver::load().unwrap();
        let context = driver.device(0).unwrap().create_context(256 << 20).unwrap();
        // IQ4_XS (kind 23): 2560 columns are 10 blocks of 136 bytes = 1,360 bytes a row
        let (kind, n, vocab) = (23u32, 2560usize, 1024usize);
        let row = native_head_row_bytes(kind, n).unwrap();
        assert_eq!(row, 1360);
        let expected = payload(row * vocab);
        let embed = context.original_native_embed(kind, n, vocab, &expected).unwrap();
        let charged = context.allocated_bytes();
        let alias = embed.table_alias().unwrap();
        assert_eq!(alias.len(), expected.len());
        assert_eq!(context.allocated_bytes(), charged, "an alias is not charged");
        let mut back = vec![0u8; expected.len()];
        alias.copy_to(&mut back).unwrap();
        assert!(back == expected, "the alias reads the table's bytes");
        // it is a legal prompt-path table of this layout
        crate::OriginalMtpEmbedding::native(&alias, kind as i32, row, vocab).unwrap();
        drop(alias);
        assert_eq!(context.allocated_bytes(), charged);
        embed.close().unwrap();
    }
}

mod native_asset_fn;
#[allow(unused_imports)]
use native_asset_fn::native_asset;
#[allow(unused_imports)]
use native_asset_fn::iq_asset;
#[allow(unused_imports)]
use native_asset_fn::sampler_asset;
#[allow(unused_imports)]
pub use native_asset_fn::native_head_supported;
#[allow(unused_imports)]
pub use native_asset_fn::native_embed_supported;
#[allow(unused_imports)]
pub use native_asset_fn::native_head_row_bytes;
#[allow(unused_imports)]
use native_asset_fn::geometry;
#[allow(unused_imports)]
use native_asset_fn::admission;
#[allow(unused_imports)]
use native_asset_fn::transport;
#[allow(unused_imports)]
use native_asset_fn::address;
#[allow(unused_imports)]
use native_asset_fn::admit;
#[allow(unused_imports)]
use native_asset_fn::admit_history_prefix;
#[allow(unused_imports)]
use native_asset_fn::disjoint;
#[allow(unused_imports)]
use native_asset_fn::greedy_entry;
#[allow(unused_imports)]
use native_asset_fn::cmd;
mod impl_headowned;
mod projection_commands_fn;
#[allow(unused_imports)]
use projection_commands_fn::projection_commands;
mod impl_originalnativeheadrows;
mod impl_drop_for_originalnativeheadrows;
mod impl_originalnativeembed;
mod impl_originalgraphresources_for_originalnativeem;
mod dispatch_fn;
#[allow(unused_imports)]
use dispatch_fn::dispatch;
mod impl_originalnativeheadgraphresources_for_origin;
#[allow(unused_imports)]
pub(crate) use impl_originalnativeheadgraphresources_for_origin::head_assets_sealed;
