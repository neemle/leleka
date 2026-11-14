//! Closed safe owned numerical inputs. No source, device or row certificates.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]

use std::{marker::PhantomData, rc::Rc, sync::mpsc, thread};
#[allow(unsafe_code)]
mod cpu_report;
mod ffi;
mod rust_codebooks;
#[allow(unsafe_code)]
mod rust_simd;
mod rust_types;
pub use cpu_report::cpu_kernel_report;
#[allow(unsafe_code)]
mod rust_iq;
#[allow(unsafe_code)]
pub mod rust_legacy;
#[allow(unsafe_code)]
#[cfg_attr(windows, path = "rust_platform_win.rs")]
mod rust_platform;
#[allow(unsafe_code)]
mod rust_pool;
#[allow(unsafe_code)]
mod rust_q2;
#[allow(unsafe_code)]
mod rust_quant;

pub mod pool_plan;
pub mod rust_bench;
pub mod rust_dequant;
#[allow(unsafe_code)]
pub mod rust_expert_layout;
#[allow(unsafe_code)]
pub mod rust_general_pool;
#[allow(unsafe_code)]
pub mod rust_ggml;
#[allow(unsafe_code)]
mod rust_ggml_iq1_ternary_fp4;
#[allow(unsafe_code)]
mod rust_ggml_native;
mod rust_iq1_grid;
#[allow(unsafe_code)]
mod rust_k_blocks;
#[allow(unsafe_code)]
mod rust_kq;
pub mod rust_model_quant;
#[allow(unsafe_code)]
pub mod rust_native_general;
mod rust_quant_grids;
#[allow(unsafe_code)]
pub mod rust_topology;
#[allow(unsafe_code)]
mod rust_weight_iq;
mod rust_weight_quant;
pub use rust_kq::{MatrixDims, bf16_rows, bf16_rows_multi};
pub use rust_platform::advise_will_need;
pub use rust_pool::{PhaseTrace, ThreadTrace};

const H: usize = 2560;
const FF: usize = 640;
pub const MAX_ROWS: usize = 8;
pub const MAX_JOBS: usize = 96;
pub const MAX_BATCH_BYTES: usize = 96 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    Shape,
    Unsupported,
    Allocation,
    NonFinite,
    NativeFailure,
    BudgetExceeded,
    Closed,
}
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GateUpFormat {
    Iq3Xxs,
    Iq3S,
    Iq2S,
    Iq4Xs,
    Q2_0,
    Iq2Xxs,
    Iq2Xs,
} // Iq2Xxs / Iq2Xs: kernel-A/B coverage (STRA-329); the runtime does not admit them
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DownFormat {
    Iq4Nl,
    Q2_0,
}

/// The block formats of one expert: its fused gate/up pair and its down matrix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExpertFormats {
    pub gu: GateUpFormat,
    pub down: DownFormat,
}
/// One expert's three encoded matrices as owned bytes.
pub struct ExpertBytes {
    pub gate: Box<[u8]>,
    pub up: Box<[u8]>,
    pub down: Box<[u8]>,
}

/// Owned detached bytes only. Runtime authenticates actual descriptors/source.
pub struct PreparedJob {
    gu: GateUpFormat,
    down: DownFormat,
    gate_bytes: usize,
    up_bytes: usize,
    down_bytes: usize,
    rows: usize,
    blob: Box<[u8]>,
    input: Box<[f32]>,
    output: Box<[f32]>,
}
/// One routed expert of a borrowed group: its three encoded matrices in place (no copy) and the
/// `(token, slot)` pairs that selected it, in the order its rows are computed.
#[derive(Clone, Copy)]
pub struct BorrowedExpert<'a> {
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub down: &'a [u8],
    pub pairs: &'a [(usize, usize)],
}
/// A whole layer group: `tokens` are its activation rows (`rows * 2560` floats), each pair's result goes
/// to output row `token * stride + slot`.
#[derive(Clone, Copy)]
pub struct BorrowedGroup<'a> {
    pub tokens: &'a [f32],
    pub experts: &'a [BorrowedExpert<'a>],
    pub stride: usize,
}
/// Output rows a borrowed group may address (8 rows x top-10 is 80).
pub const MAX_OUT_ROWS: usize = 128;

/// Actor-owned synchronous pool for borrowed groups: the calling thread publishes the group and drains
/// beside the workers (pool.cpp `host_works_`), so nothing crosses a thread boundary by value and every
/// borrow ends when `compute_group` returns. The encoded bytes are the caller's admitted matrices: this
/// crate checks extents, pair bounds, disjoint destinations and finite inputs/outputs, never the source.
/// Names of the stages `DirectCpuPool::take_timing` reports, in order.
pub const POOL_TIMING_STAGES: usize = rust_pool::TIMING_STAGES;
pub const POOL_TIMING_NAMES: [&str; POOL_TIMING_STAGES] = [
    "cpu.t.pre",
    "cpu.t.gu_park0",
    "cpu.t.gu_publish",
    "cpu.t.gu_drain",
    "cpu.t.gu_wait_done",
    "cpu.t.gu_park1",
    "cpu.t.requant",
    "cpu.t.dn_park0",
    "cpu.t.dn_publish",
    "cpu.t.dn_drain",
    "cpu.t.dn_wait_done",
    "cpu.t.dn_park1",
    "cpu.t.post",
];
pub struct DirectCpuPool {
    native: ffi::NativePool,
    workers: usize,
    failed: bool,
    /// session.cpp `SessionLoopScratch`: the caller (the host loop, which drains beside the workers) is pinned
    /// once to the first physical core, the one the workers leave free; its previous mask is restored on drop.
    pin_host: bool,
    host_mask: Option<[usize; 16]>,
    _actor: PhantomData<Rc<()>>,
}

pub struct CompletedJob {
    values: Box<[f32]>,
}

/// Actor-side exclusive coordinator; its native pool exists only on its worker.
/// The command queue has one slot and only one exclusive PendingBatch may exist.
pub struct CpuPool {
    command: Option<mpsc::SyncSender<Vec<PreparedJob>>>,
    completed: mpsc::Receiver<Result<Vec<PreparedJob>>>,
    worker: Option<thread::JoinHandle<()>>,
    workers: usize,
    failed: bool,
    in_flight: bool,
    _actor: PhantomData<Rc<()>>,
}
pub struct PendingBatch<'pool> {
    pool: &'pool mut CpuPool,
    results: Vec<CompletedJob>,
    consumed: bool,
}

#[allow(unsafe_code)]
#[cfg(target_os = "linux")]
pub mod rust_bench_frontend;

mod cpu_pool;
mod gate_up_format;
mod settings;
