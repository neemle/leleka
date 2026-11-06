//! Literal Linux host control of native_expert_parity.cpp. Registration is a
//! separate unapplied patch. This module never substitutes a CPU result for GPU.
use crate::{
    Error, Result, rust_bench as bench,
    rust_ggml::{Kind, NativeFormat},
    rust_native_general as cpu,
};
use cpu::NativeActivation;
use std::{
    ffi::{CString, c_char, c_int, c_void},
    time::Instant,
};
#[path = "rust_bench_gpu.rs"]
pub mod gpu;
#[path = "rust_bench_model.rs"]
mod model;
use gpu::ParityGpu;
unsafe extern "C" {
    static mut stdout: *mut c_void;
    fn setvbuf(stream: *mut c_void, buffer: *mut c_char, mode: c_int, bytes: usize) -> c_int;
    fn printf(format: *const c_char, ...) -> c_int;
    fn setenv(name: *const c_char, value: *const c_char, overwrite: c_int) -> c_int;
}
macro_rules! report { ($fmt:literal $(,$arg:expr)* $(,)?) => {{
    // Every format is a static NUL-terminated literal and every variadic value
    // has the exact C default-promoted type named by that format.
    unsafe { printf(concat!($fmt,"\0").as_ptr().cast() $(,$arg)*); }
}}; }
const NT: usize = 3;
const H: usize = 2560;
const FF: usize = 640;
const NAMES: [&str; 43] = [
    "f32",
    "f16",
    "q4_0",
    "q4_1",
    "DEPRECATED",
    "DEPRECATED",
    "q5_0",
    "q5_1",
    "q8_0",
    "q8_1",
    "q2_K",
    "q3_K",
    "q4_K",
    "q5_K",
    "q6_K",
    "q8_K",
    "iq2_xxs",
    "iq2_xs",
    "iq3_xxs",
    "iq1_s",
    "iq4_nl",
    "iq3_s",
    "iq2_s",
    "iq4_xs",
    "i8",
    "i16",
    "i32",
    "i64",
    "f64",
    "iq1_m",
    "bf16",
    "TYPE_Q4_0_4_4 REMOVED, use Q4_0 with runtime repacking",
    "TYPE_Q4_0_4_8 REMOVED, use Q4_0 with runtime repacking",
    "TYPE_Q4_0_8_8 REMOVED, use Q4_0 with runtime repacking",
    "tq1_0",
    "tq2_0",
    "TYPE_IQ4_NL_4_4 REMOVED, use IQ4_NL with runtime repacking",
    "TYPE_IQ4_NL_4_8 REMOVED, use IQ4_NL with runtime repacking",
    "TYPE_IQ4_NL_8_8 REMOVED, use IQ4_NL with runtime repacking",
    "mxfp4",
    "nvfp4",
    "q1_0",
    "q2_0",
];

#[repr(C, align(64))]
struct Q81Owner([u8; 720]);
const USAGE: &str = concat!(
    "usage: native_expert_parity <shard.gguf> [layer ...]\n",
    "       native_expert_parity --synthetic GU/DOWN ...   (ggml type names, e.g. q4_K/q5_1)\n",
    "       native_expert_parity --q5_1-min\n",
    "       native_expert_parity --bf16-embd\n",
);

mod numerical_fn;
#[allow(unused_imports)]
use numerical_fn::bits;
#[allow(unused_imports)]
use numerical_fn::dot;
#[allow(unused_imports)]
use numerical_fn::elapsed;
#[allow(unused_imports)]
use numerical_fn::ggml_rows;
#[allow(unused_imports)]
use numerical_fn::iq4nl_hq;
#[allow(unused_imports)]
use numerical_fn::name;
#[allow(unused_imports)]
use numerical_fn::native_fmt;
#[allow(unused_imports)]
use numerical_fn::numerical;
#[allow(unused_imports)]
use numerical_fn::outputs;
#[allow(unused_imports)]
use numerical_fn::refs;
#[allow(unused_imports)]
use numerical_fn::rel;
#[allow(unused_imports)]
use numerical_fn::type_of;
#[allow(unused_imports)]
use numerical_fn::zeros;
mod cpu_blob_fn;
#[allow(unused_imports)]
use cpu_blob_fn::cpu_blob;
mod float_reference_fn;
#[allow(unused_imports)]
use float_reference_fn::check_bf16;
#[allow(unused_imports)]
use float_reference_fn::check_blob;
#[allow(unused_imports)]
use float_reference_fn::check_q5_one;
#[allow(unused_imports)]
use float_reference_fn::float_reference;
mod run_fn;
#[allow(unused_imports)]
pub use run_fn::run;
#[allow(unused_imports)]
use run_fn::run_modes;
#[allow(unused_imports)]
pub use run_fn::unbound_main;
