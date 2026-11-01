//! Closed safe owned numerical inputs. No source, device or row certificates.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]

use std::{marker::PhantomData, rc::Rc, sync::mpsc, thread};
mod ffi;
mod rust_codebooks;
mod rust_types;
#[allow(unsafe_code)]
mod rust_simd;
#[allow(unsafe_code)]
mod cpu_report;
pub use cpu_report::cpu_kernel_report;
#[allow(unsafe_code)]
mod rust_quant;
#[allow(unsafe_code)]
mod rust_iq;
#[allow(unsafe_code)]
mod rust_q2;
#[allow(unsafe_code)]
#[cfg_attr(windows, path = "rust_platform_win.rs")]
mod rust_platform;
#[allow(unsafe_code)]
mod rust_pool;
#[allow(unsafe_code)]
pub mod rust_legacy;

#[allow(unsafe_code)]
mod rust_kq;
#[allow(unsafe_code)]
mod rust_k_blocks;
#[allow(unsafe_code)]
mod rust_ggml_extra;
mod rust_iq1_grid;
#[allow(unsafe_code)]
pub mod rust_ggml;
#[allow(unsafe_code)]
mod rust_ggml_native;
#[allow(unsafe_code)]
pub mod rust_native_general;
#[allow(unsafe_code)]
pub mod rust_topology;
#[allow(unsafe_code)]
pub mod rust_general_pool;
#[allow(unsafe_code)]
pub mod rust_expert_layout;
pub mod rust_dequant;
pub mod pool_plan;
mod rust_weight_quant;
pub mod rust_model_quant;
pub mod rust_bench;
mod rust_quant_grids;
#[allow(unsafe_code)] mod rust_weight_iq;
pub use rust_kq::{bf16_rows,bf16_rows_multi};
pub use rust_platform::advise_will_need;

const H: usize = 2560;
const FF: usize = 640;
pub const MAX_ROWS: usize = 8;
pub const MAX_JOBS: usize = 96;
pub const MAX_BATCH_BYTES: usize = 96 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error { Shape, Unsupported, Allocation, NonFinite, NativeFailure, BudgetExceeded, Closed }
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GateUpFormat { Iq3Xxs, Iq3S, Iq2S, Iq4Xs, Q2_0, Iq2Xxs, Iq2Xs }  // Iq2Xxs / Iq2Xs: kernel-A/B coverage (STRA-329); the runtime does not admit them
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DownFormat { Iq4Nl, Q2_0 }
impl GateUpFormat {
    fn kind(self) -> i32 { match self { Self::Iq3Xxs => 18, Self::Iq3S => 21, Self::Iq2S => 22, Self::Iq4Xs => 23, Self::Q2_0 => 42, Self::Iq2Xxs => 16, Self::Iq2Xs => 17 } }
    fn block(self) -> (usize, usize) { match self { Self::Iq3Xxs => (256,98), Self::Iq3S => (256,110), Self::Iq2S => (256,82), Self::Iq4Xs => (256,136), Self::Q2_0 => (64,18), Self::Iq2Xxs => (256,66), Self::Iq2Xs => (256,74) } }
}
impl DownFormat {
    fn kind(self) -> i32 { match self { Self::Iq4Nl => 20, Self::Q2_0 => 42 } }
    fn block(self) -> (usize, usize) { match self { Self::Iq4Nl => (32,18), Self::Q2_0 => (64,18) } }
}

/// Owned detached bytes only. Runtime authenticates actual descriptors/source.
pub struct PreparedJob {
    gu: GateUpFormat, down: DownFormat, gate_bytes: usize, up_bytes: usize,
    down_bytes: usize, rows: usize, blob: Box<[u8]>, input: Box<[f32]>, output: Box<[f32]>,
}
impl PreparedJob {
    pub fn new(gu: GateUpFormat, down: DownFormat, gate: Box<[u8]>, up: Box<[u8]>,
        down_bytes: Box<[u8]>, input: Box<[f32]>, rows: usize) -> Result<Self> {
        if !(1..=MAX_ROWS).contains(&rows) || input.len() != rows * H { return Err(Error::Shape); }
        if input.iter().any(|x| !x.is_finite()) { return Err(Error::NonFinite); }
        let (gq,gb) = gu.block(); let (dq,db) = down.block();
        let gsize = H / gq * gb * FF; let dsize = FF / dq * db * H;
        if gate.len() != gsize || up.len() != gsize || down_bytes.len() != dsize { return Err(Error::Shape); }
        // Every admitted family has one FP16 header at each original block start.
        // Integer multipliers are bounded; this is a guard, never a source proof.
        for (bytes, block) in [(&gate,gb),(&up,gb),(&down_bytes,db)] {
            for at in (0..bytes.len()).step_by(block) {
                if u16::from_le_bytes([bytes[at],bytes[at+1]]) & 0x7c00 == 0x7c00 { return Err(Error::NonFinite); }
            }
        }
        let size = gsize.checked_mul(2).and_then(|n| n.checked_add(dsize)).ok_or(Error::Shape)?;
        let mut blob = Vec::new(); blob.try_reserve_exact(size).map_err(|_| Error::Allocation)?;
        blob.extend_from_slice(&gate); blob.extend_from_slice(&up); blob.extend_from_slice(&down_bytes);
        // Drop original role owners before output allocation; all numerical
        // consumers will use this immutable complete native G|U|D owner.
        drop(gate); drop(up); drop(down_bytes);
        let mut output = Vec::new(); output.try_reserve_exact(rows * H).map_err(|_| Error::Allocation)?;
        output.resize(rows * H,0.0);
        Ok(Self { gu, down, gate_bytes:gsize, up_bytes:gsize, down_bytes:dsize,
            rows, blob:blob.into_boxed_slice(), input, output:output.into_boxed_slice() })
    }
    pub fn owned_bytes(&self) -> Result<usize> {
        self.input.len().checked_add(self.output.len()).and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(self.blob.len())).and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
            .ok_or(Error::BudgetExceeded)
    }
}
/// One routed expert of a borrowed group: its three encoded matrices in place (no copy) and the
/// `(token, slot)` pairs that selected it, in the order its rows are computed.
#[derive(Clone, Copy)]
pub struct BorrowedExpert<'a> { pub gate: &'a [u8], pub up: &'a [u8], pub down: &'a [u8], pub pairs: &'a [(usize, usize)] }
/// A whole layer group: `tokens` are its activation rows (`rows * 2560` floats), each pair's result goes
/// to output row `token * stride + slot`.
#[derive(Clone, Copy)]
pub struct BorrowedGroup<'a> { pub tokens: &'a [f32], pub experts: &'a [BorrowedExpert<'a>], pub stride: usize }
/// Output rows a borrowed group may address (8 rows x top-10 is 80).
pub const MAX_OUT_ROWS: usize = 128;

/// Actor-owned synchronous pool for borrowed groups: the calling thread publishes the group and drains
/// beside the workers (pool.cpp `host_works_`), so nothing crosses a thread boundary by value and every
/// borrow ends when `compute_group` returns. The encoded bytes are the caller's admitted matrices: this
/// crate checks extents, pair bounds, disjoint destinations and finite inputs/outputs, never the source.
/// Names of the stages `DirectCpuPool::take_timing` reports, in order.
pub const POOL_TIMING_STAGES: usize = rust_pool::TIMING_STAGES;
pub const POOL_TIMING_NAMES: [&str; POOL_TIMING_STAGES] = ["cpu.t.pre", "cpu.t.gu_park0", "cpu.t.gu_publish", "cpu.t.gu_drain", "cpu.t.gu_wait_done", "cpu.t.gu_park1", "cpu.t.requant", "cpu.t.dn_park0", "cpu.t.dn_publish", "cpu.t.dn_drain", "cpu.t.dn_wait_done", "cpu.t.dn_park1", "cpu.t.post"];
pub struct DirectCpuPool {
    native: ffi::NativePool, workers: usize, failed: bool,
    /// session.cpp `SessionLoopScratch`: the caller (the host loop, which drains beside the workers) is pinned
    /// once to the first physical core, the one the workers leave free; its previous mask is restored on drop.
    pin_host: bool, host_mask: Option<[usize; 16]>,
    _actor: PhantomData<Rc<()>>,
}
impl DirectCpuPool {
    pub fn new(workers: i32) -> Result<Self> {
        let native = ffi::NativePool::new(workers)?;
        let workers = native.workers()?;
        let pin_host = std::env::var("LELEKA_CPU_POOL_PIN_HOST").as_deref() != Ok("off");
        Ok(Self { native, workers, failed: false, pin_host, host_mask: None, _actor: PhantomData })
    }
    fn pin_caller(&mut self) {
        if self.pin_host && self.host_mask.is_none() {
            if let (Some(mask), Some(&core)) = (rust_platform::current_affinity(), rust_platform::cores(false).first()) {
                self.host_mask = Some(mask);
                rust_platform::pin(core);
            }
        }
    }
    pub fn workers(&self) -> usize { self.workers }
    /// `LELEKA_POOL_TIMING=1`: the host's stage times of `compute_group` summed since the last call, in ms (see `POOL_TIMING_STAGES`).
    pub fn take_timing(&mut self) -> Option<[f64; POOL_TIMING_STAGES]> { self.native.take_timing() }
    /// Compute every expert of `group` into `out` in one two-phase dispatch (at most `MAX_JOBS` experts,
    /// all of the same gate/up and down formats). Only the pairs' rows of `out` are written.
    pub fn compute_group(&mut self, gu: GateUpFormat, down: DownFormat, group: &BorrowedGroup<'_>, out: &mut [f32]) -> Result<()> {
        if self.failed { return Err(Error::Closed); }
        self.pin_caller();
        let result = self.native.compute_borrowed(gu.kind(), down.kind(), group, out);
        if matches!(result, Err(Error::NativeFailure | Error::Closed)) { self.failed = true; }
        result
    }
    /// Read every page of the experts' matrices on all workers after `MADV_WILLNEED` on all of them (for a
    /// file-mapped source; the pairs are ignored). Nothing is computed or written.
    pub fn prefetch(&mut self, gu: GateUpFormat, down: DownFormat, experts: &[BorrowedExpert<'_>]) -> Result<()> {
        if self.failed { return Err(Error::Closed); }
        let result = self.native.prefetch_borrowed(gu.kind(), down.kind(), experts);
        if matches!(result, Err(Error::NativeFailure | Error::Closed)) { self.failed = true; }
        result
    }
}

impl Drop for DirectCpuPool {
    fn drop(&mut self) {
        if let Some(mask) = self.host_mask.take() { rust_platform::restore_affinity(&mask); }
    }
}

pub struct CompletedJob { values: Box<[f32]> }
impl CompletedJob { pub fn into_values(self) -> Box<[f32]> { self.values } }

/// Actor-side exclusive coordinator; its native pool exists only on its worker.
/// The command queue has one slot and only one exclusive PendingBatch may exist.
pub struct CpuPool {
    command: Option<mpsc::SyncSender<Vec<PreparedJob>>>,
    completed: mpsc::Receiver<Result<Vec<PreparedJob>>>,
    worker: Option<thread::JoinHandle<()>>, workers: usize, failed: bool, in_flight: bool,
    _actor: PhantomData<Rc<()>>,
}
impl CpuPool {
    pub fn new(workers: i32) -> Result<Self> {
        let (command, receive) = mpsc::sync_channel::<Vec<PreparedJob>>(1);
        let (send_result, completed) = mpsc::sync_channel(1);
        let (startup, initialized) = mpsc::sync_channel(1);
        let worker = thread::Builder::new().name("leleka-cpu-miss".into()).stack_size(2 * 1024 * 1024).spawn(move || {
            // No pointer/Context/Binding/source scope is captured from the actor.
            let mut native = match ffi::NativePool::new(workers) {
                Ok(pool) => pool,
                Err(error) => { let _ = startup.send(Err(error)); return; }
            };
            if startup.send(native.workers()).is_err() { return; }
            while let Ok(mut jobs) = receive.recv() {
                let result = native.compute_batch(&mut jobs);
                if matches!(result, Err(Error::NativeFailure | Error::Allocation)) {
                    // A caught native exception might leave completion uncertain.
                    // Keep every job owner live until the original pool's stop
                    // and join completes, then close this coordinator forever.
                    drop(native);
                    drop(jobs);
                    let _ = send_result.send(result.map(|()| Vec::new()));
                    return;
                }
                let result = result.map(|()| jobs);
                if send_result.send(result).is_err() { break; }
            }
            // NativePool is destroyed here; original destructor joins all workers.
        }).map_err(|_| Error::Allocation)?;
        match initialized.recv().unwrap_or(Err(Error::NativeFailure)) {
            Ok(workers) => Ok(Self { command:Some(command), completed, worker:Some(worker), workers,
                failed:false, in_flight:false, _actor:PhantomData }),
            Err(error) => { drop(command); let _ = worker.join(); Err(error) }
        }
    }
    pub fn workers(&self) -> usize { self.workers }
    pub fn start(&mut self, jobs: Vec<PreparedJob>, allowance: usize) -> Result<PendingBatch<'_>> {
        if self.failed || self.in_flight { return Err(Error::Closed); }
        if !(1..=MAX_JOBS).contains(&jobs.len()) || jobs.capacity() > MAX_JOBS { return Err(Error::Shape); }
        if allowance > MAX_BATCH_BYTES { return Err(Error::BudgetExceeded); }
        let mut results = Vec::new(); results.try_reserve_exact(jobs.len()).map_err(|_| Error::Allocation)?;
        let metadata = jobs.capacity().checked_mul(std::mem::size_of::<PreparedJob>())
            .and_then(|n| results.capacity().checked_mul(std::mem::size_of::<CompletedJob>()).and_then(|m| n.checked_add(m)))
            .ok_or(Error::BudgetExceeded)?;
        let charged = jobs.iter().try_fold(metadata, |bytes,job| bytes.checked_add(job.owned_bytes()?)
            .ok_or(Error::BudgetExceeded))?;
        if charged > allowance { return Err(Error::BudgetExceeded); }
        if self.command.as_ref().ok_or(Error::Closed)?.send(jobs).is_err() {
            self.failed=true;
            return Err(Error::Closed);
        }
        self.in_flight=true;
        Ok(PendingBatch { pool:self, results, consumed:false })
    }
}
pub struct PendingBatch<'pool> { pool:&'pool mut CpuPool, results:Vec<CompletedJob>, consumed:bool }
impl PendingBatch<'_> {
    pub fn join(mut self) -> Result<Vec<CompletedJob>> {
        let result = self.pool.completed.recv().unwrap_or(Err(Error::NativeFailure));
        self.pool.in_flight=false;
        self.consumed = true;
        match result {
            Ok(jobs) => {
                for job in jobs { self.results.push(CompletedJob { values:job.output }); }
                Ok(std::mem::take(&mut self.results))
            }
            Err(error) => { if matches!(error,Error::NativeFailure | Error::Allocation | Error::Closed) { self.pool.failed=true; } Err(error) }
        }
    }
}
impl Drop for PendingBatch<'_> {
    fn drop(&mut self) {
        if !self.consumed {
            // Cancellation/unwind drains all native consumers, then discards.
            // No borrowed source/device owner is on this thread or command.
            let result = self.pool.completed.recv();
            self.pool.in_flight=false;
            if matches!(result,Err(_) | Ok(Err(Error::NativeFailure | Error::Allocation | Error::Closed))) { self.pool.failed=true; }
        }
    }
}
impl Drop for CpuPool {
    fn drop(&mut self) {
        drop(self.command.take());
        if let Some(worker) = self.worker.take() { let _ = worker.join(); }
    }
}

#[allow(unsafe_code)]
#[cfg(target_os = "linux")]
pub mod rust_bench_frontend;
#[allow(unsafe_code)]
pub mod rust_bench_cuda;
