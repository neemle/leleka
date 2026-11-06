//! Literal Original native_expert_parity CUDA owner. Offline benchmark only.
use crate::native_parity_ffi::{Api, Arg, Command, Layout};
use crate::{Context, DeviceBuffer, Error, Result};
use std::{
    cell::{Cell, RefCell},
    ffi::CString,
    rc::Rc,
};
type BenchResult<T> = std::result::Result<T, String>;
const H: usize = 2560;
const FF: usize = 640;
const NT: usize = 3;
// Root seals the compiled literal asset and replaces None with the pinned bytes.
// An unsealed source asset cannot produce a real CUDA completion.
const SEALED_PTX_PIN: Option<(usize, [u8; 32])> = None;
struct State<'ctx> {
    context: &'ctx Context<'ctx>,
    api: Option<Api>,
    stream: Cell<Option<usize>>,
    module: Cell<Option<usize>>,
    pending: Cell<bool>,
    failed: Cell<bool>,
    active: Cell<bool>,
    commands: RefCell<Vec<Command>>,
    staging: RefCell<Vec<Vec<u8>>>,
    entries: Vec<(&'static str, usize)>,
}
pub struct NativeParity<'ctx> {
    state: Rc<State<'ctx>>,
    old: bool,
}
pub struct NativeParityExpert<'ctx> {
    state: Rc<State<'ctx>>,
    layout: Layout,
    buffers: Vec<DeviceBuffer<'ctx>>,
    diagnostic: RefCell<Vec<DeviceBuffer<'ctx>>>,
    enqueued: Cell<bool>,
}
struct Temporary<'ctx> {
    state: Rc<State<'ctx>>,
    buffers: Vec<DeviceBuffer<'ctx>>,
}

const ENTRIES: &[&str] = &[
    "parity_gu_16_mono",
    "parity_gu_16_multi",
    "parity_gu_17_mono",
    "parity_gu_17_multi",
    "parity_gu_18_mono",
    "parity_gu_18_multi",
    "parity_gu_21_mono",
    "parity_gu_21_multi",
    "parity_gu_22_mono",
    "parity_gu_22_multi",
    "parity_gu_23_mono",
    "parity_gu_23_multi",
    "parity_gu_29_mono",
    "parity_gu_29_multi",
    "parity_gu_42_mono",
    "parity_gu_42_multi",
    "parity_gu_12_mono",
    "parity_gu_13_mono",
    "parity_gu_8_mono",
    "parity_down_20_mono",
    "parity_down_20_multi",
    "parity_down_23_mono",
    "parity_down_23_multi",
    "parity_down_42_mono",
    "parity_down_42_multi",
    "parity_down_7_mono",
    "parity_down_8_mono",
    "parity_quant",
    "parity_swiglu",
    "parity_mmvq_7",
    "parity_dequant_f32",
    "parity_dequant_f16",
    "parity_embed",
];

mod sealed_ptx_fn;
#[allow(unused_imports)]
use sealed_ptx_fn::address;
#[allow(unused_imports)]
use sealed_ptx_fn::bytes_f32;
#[allow(unused_imports)]
use sealed_ptx_fn::bytes_i32;
#[allow(unused_imports)]
use sealed_ptx_fn::command;
#[allow(unused_imports)]
use sealed_ptx_fn::first;
#[allow(unused_imports)]
use sealed_ptx_fn::floats;
#[allow(unused_imports)]
use sealed_ptx_fn::layout;
#[allow(unused_imports)]
use sealed_ptx_fn::message;
#[allow(unused_imports)]
pub use sealed_ptx_fn::native_parity_embed_supported;
#[allow(unused_imports)]
pub use sealed_ptx_fn::native_parity_iq_supported;
#[allow(unused_imports)]
pub use sealed_ptx_fn::native_parity_row_bytes;
#[allow(unused_imports)]
use sealed_ptx_fn::sealed_ptx;
#[allow(unused_imports)]
use sealed_ptx_fn::split;
mod impl_nativeparity;
mod impl_nativeparityexpert;
mod impl_state;
#[allow(unused_imports)]
use impl_nativeparityexpert::down_entry;
#[allow(unused_imports)]
use impl_nativeparityexpert::gu_entry;
#[allow(unused_imports)]
use impl_nativeparityexpert::read;
