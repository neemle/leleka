//! Model-free GPU proofs of the production KV path (`--kv int8 --kv-resident N`): the Original's INT8 K/V
//! encoding (`kv_q8.cu`, per-64 fp16 scales) and its KV streaming (`kv_stream.cu`: CLOCK resolve + miss copy
//! from the pinned, device-mapped host copy, and the prompt path's staging copy).
//!
//! * `int8_kv_append_kernels_match_the_original_host_reference_bit_exactly`: the prompt-path append
//!   (`leleka_qsa_kv_append`, `prefill/kernels.cu`) and the verify-window append (`mtp_original_append`,
//!   `kv_q8.cu`) against `leleka_experimental_ref::kv_q8`, the Rust twin of the Original's host reference
//!   (goldens from its own C++): codes and scale bits, host copy, staging pool and resident slot, byte for byte,
//!   with every byte outside the written cells untouched.
//! * `streamed_attention_equals_fully_resident_attention_with_a_20480_cell_window`: 40960 cells of synthetic
//!   INT8 K/V in the mapped host copy, a 5120-page (20480-cell) resident window, 64 resolve calls of 1..=3
//!   queries whose selections cover the whole context (so the clock evicts), the sealed decode attention over
//!   the streamed pool vs over a fully resident identity pool and over the prompt path's staged copy: outputs
//!   equal bit for bit, every selected block resident with the host bytes, no overflow.
//!
//! Run (one GPU, < 1 GiB VRAM, ~300 MiB pinned host memory):
//! `cargo test -p leleka-cuda-driver --features cuda-driver --lib -- --ignored kv_stream_gpu`
use crate::qsa_prompt_attention_ffi::{Arg, Arguments, Module};
use crate::qsa_prompt_host_ffi::MappedAllocation;
use crate::qsa_prompt_resolver::{PoolAddresses, Resolver, SelectedRows};
use crate::{Context, DeviceBuffer, Driver, NativeBatchWorkspace, Result, combine};
use leleka_experimental_ref::{f16::f16_from_f32, kv_q8};

/// Bytes of one page (4 cells, 2 KV heads) of the four runs: K codes, V codes, K scales, V scales.
const PAGE: [usize; 4] = [2048, 2048, 64, 64];
const CAP: usize = 2051;
const HD: usize = 256;
const HEADS: usize = 24;
const CHUNK: usize = 64;

struct Rng(u64);

#[test]
#[ignore = "needs a CUDA device; model-free"]
fn int8_kv_append_kernels_match_the_original_host_reference_bit_exactly() {
    append_proof::prove();
}

#[test]
#[ignore = "needs a CUDA device and ~300 MiB of pinned host memory; model-free"]
fn streamed_attention_equals_fully_resident_attention_with_a_20480_cell_window() {
    stream_proof::prove();
}

mod append_proof;
mod impl_rng;
mod stream_proof;
#[allow(unused_imports)]
use impl_rng::addr;
#[allow(unused_imports)]
use impl_rng::f32s;
#[allow(unused_imports)]
use impl_rng::group;
#[allow(unused_imports)]
use impl_rng::i32s;
#[allow(unused_imports)]
use impl_rng::launch;
#[allow(unused_imports)]
use impl_rng::load;
#[allow(unused_imports)]
use impl_rng::selection;
#[allow(unused_imports)]
use impl_rng::upload;
#[allow(unused_imports)]
use impl_rng::{ImageLayout, KernelShape, expected};
