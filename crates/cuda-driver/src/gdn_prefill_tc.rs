//! Fixed asset `gdn_prefill_tc.cu` (EXPERIMENTAL, LOSSY, off by default): the prompt GDN recurrence as a chunked
//! scan on the tensor cores, a port of Strata upstream `src/prefill/gdn_tc.cuh` (step-ledger row U1).
//!
//! This module is the host side that needs no device: the sealed PTX with its pin, the launch geometry, the scratch
//! layout, the decision table "may this run take the tensor-core scan?" and the launch list of one prompt chunk. The
//! device owner (`gdn_prompt_device`) loads the module, reads the device and executes the list.
//!
//! The scan is NOT bitwise equal to `leleka_prefill_gdn_rec_kh` (the reduction order changes; every product is an f16x3
//! split on `mma.sync`). Whether it may ever be a default is decided by the lossy gate of docs/quality-gate.md.
use crate::kar_decode_levels::{KarDecodeError, PtxPin, admit_ptx};
use crate::ple_batch_ffi::{BatchArg, DeviceGeometry};
use crate::{Error, Result, ffi::BufferHandle};
use std::ffi::CStr;

/// The PTX plus the single ABI NUL, like every other fixed asset.
pub(crate) static PTX: &[u8] = concat!(include_str!("gdn_prefill_tc.ptx"), "\0").as_bytes();
/// Module entry order: the index passed to `KernelModule::launch_dynamic`.
pub(crate) const ENTRIES: &[&CStr] = &[c"leleka_gdn_tc_prep", c"leleka_gdn_tc_scan_t1", c"leleka_gdn_tc_scan_t2"];
const PREP: usize = 0;
const SCAN_ONE_TILE: usize = 1;
const SCAN_TWO_TILES: usize = 2;

/// Frozen by `scripts/gpu-bringup/reseal_own.py` after `compile_assets.py` (extra-seal-plan.json, group
/// gdn-prefill-tc).
pub(crate) const PIN: PtxPin = PtxPin {
    source_sha256: [
        140, 121, 176, 81, 97, 167, 229, 92, 123, 79, 111, 249, 182, 76, 245, 54, 123, 180, 179, 251, 37, 236, 33, 38,
        136, 203, 250, 118, 228, 111, 207, 65,
    ],
    ptx_sha256: [
        84, 91, 216, 169, 217, 214, 20, 131, 163, 13, 60, 51, 198, 226, 196, 128, 60, 146, 243, 71, 219, 96, 55, 223,
        64, 7, 233, 68, 123, 153, 107, 33,
    ],
};
pub(crate) fn admit() -> std::result::Result<(), KarDecodeError> {
    admit_ptx(PTX, &PIN)
}

/// Tokens a chunk of the scan (the prep solves a lane per token).
pub(crate) const CHUNK_TOKENS: usize = 32;
/// Upstream `kGdnTcMin`: the prep and scan launches cost about 20 us, below this the sequential kernel wins.
pub(crate) const MIN_TOKENS: usize = 128;
const KEY_HEADS: usize = 16;
const VALUE_HEADS: usize = 48;
/// Dynamic shared memory of one scan block (`kTcScanSmemSplit`, the 99-KB plan) and of one prep block.
pub(crate) const SCAN_SMEM: u32 = 97_808;
pub(crate) const PREP_SMEM: u32 = 43_264;
const PREP_THREADS: u32 = 256;
/// Upstream `GSB / GCH`: chunks of one super-block at the frozen scratch of 60,305,408 bytes.
pub(crate) const UPSTREAM_CHUNKS: usize = 64;
/// Scratch bytes a chunk, in the order the kernels take them: T images, T scales, token scalars, k/q images, P images.
const SCRATCH_PARTS: [usize; 5] = [
    VALUE_HEADS * 2 * CHUNK_TOKENS * CHUNK_TOKENS * 2,
    VALUE_HEADS * 4,
    VALUE_HEADS * CHUNK_TOKENS * 16,
    KEY_HEADS * 4 * CHUNK_TOKENS * 128 * 2,
    VALUE_HEADS * 2 * CHUNK_TOKENS * CHUNK_TOKENS * 2,
];
/// Scratch bytes a chunk (942,272).
pub(crate) const SCRATCH_PER_CHUNK: usize =
    SCRATCH_PARTS[0] + SCRATCH_PARTS[1] + SCRATCH_PARTS[2] + SCRATCH_PARTS[3] + SCRATCH_PARTS[4];

/// Chunks of one super-block that a scratch of `bytes` holds, at most upstream's 64.
pub(crate) fn chunks_fitting(bytes: usize) -> usize {
    (bytes / SCRATCH_PER_CHUNK).min(UPSTREAM_CHUNKS)
}

/// Why a run does not take the scan; the device owner prints it once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    NotRequested,
    /// The sealed image is sm_120: the compute capability major of the device is below 12.
    ComputeCapability(u32),
    /// Fewer multiprocessors than value heads: the scan would run in several waves.
    Multiprocessors(u32),
    /// The opt-in shared memory a block is below the plan's 97,808 bytes.
    SharedMemory(u32),
    /// The scratch holds no chunk.
    Scratch,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotRequested => write!(f, "not requested"),
            Self::ComputeCapability(major) => write!(f, "compute capability {major}.x, the sealed image is sm_120"),
            Self::Multiprocessors(n) => write!(f, "{n} multiprocessors, fewer than the {VALUE_HEADS} value heads"),
            Self::SharedMemory(n) => write!(f, "{n} bytes of shared memory a block, the plan needs {SCAN_SMEM}"),
            Self::Scratch => write!(f, "the scratch holds no chunk"),
        }
    }
}

/// What a device owner decided once: value tiles a head and chunks of a super-block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScanPlan {
    tiles: u32,
    chunks: usize,
}

/// The decision table. Upstream's runtime gate (compute capability >= 8, one multiprocessor per value head, shared
/// memory) plus this repository's: the image is sealed for sm_120. Two value tiles a head on cards with at least
/// twice as many multiprocessors as value heads (upstream 51567de1a: one wave of 96 blocks; an RTX A6000 with 84 SMs
/// was 1.25x slower with two tiles, a card with 110 SMs 1.47x faster).
pub(crate) fn plan(
    requested: bool,
    device: DeviceGeometry,
    scratch_bytes: usize,
) -> std::result::Result<ScanPlan, Refusal> {
    if !requested {
        return Err(Refusal::NotRequested);
    }
    if device.cc_major < 12 {
        return Err(Refusal::ComputeCapability(device.cc_major));
    }
    if (device.multiprocessors as usize) < VALUE_HEADS {
        return Err(Refusal::Multiprocessors(device.multiprocessors));
    }
    if device.shared_optin < SCAN_SMEM {
        return Err(Refusal::SharedMemory(device.shared_optin));
    }
    let chunks = chunks_fitting(scratch_bytes);
    if chunks == 0 {
        return Err(Refusal::Scratch);
    }
    let tiles = if device.multiprocessors as usize >= 2 * VALUE_HEADS { 2 } else { 1 };
    Ok(ScanPlan { tiles, chunks })
}

impl ScanPlan {
    /// Value tiles a head (1: 48 blocks of 256 threads, 2: 96 blocks of 128 threads).
    pub(crate) fn tiles(&self) -> u32 {
        self.tiles
    }
    /// Chunks of one super-block (the scratch holds this many).
    pub(crate) fn chunks(&self) -> usize {
        self.chunks
    }
    /// Per-run dispatch: a prompt chunk of `tokens` takes the scan from `MIN_TOKENS` on.
    pub(crate) fn takes(&self, tokens: usize) -> bool {
        tokens >= MIN_TOKENS
    }
    /// `(first token, chunks)` of every super-block of a run of `tokens`.
    pub(crate) fn super_blocks(&self, tokens: usize) -> Vec<(usize, usize)> {
        let span = self.chunks * CHUNK_TOKENS;
        (0..tokens.div_ceil(span)).map(|i| (i * span, (tokens - i * span).min(span).div_ceil(CHUNK_TOKENS))).collect()
    }
    /// Tests only: the same plan with `tiles` value tiles a head (1 or 2).
    #[cfg(test)]
    pub(crate) fn with_tiles(self, tiles: u32) -> Self {
        Self { tiles, ..self }
    }
    /// Tests only: the same plan with super-blocks of `chunks` chunks (small values chain the state through many
    /// launches).
    #[cfg(test)]
    pub(crate) fn with_chunks(self, chunks: usize) -> Self {
        Self { chunks, ..self }
    }
    fn scan_entry(&self) -> usize {
        if self.tiles == 2 { SCAN_TWO_TILES } else { SCAN_ONE_TILE }
    }
    /// `(grid, block)` of the scan launch.
    pub(crate) fn scan_shape(&self) -> (u32, u32) {
        let heads = VALUE_HEADS as u32;
        if self.tiles == 2 { (heads * 2, 128) } else { (heads, 256) }
    }
}

/// The buffers of one run: the recurrence's own interface (as `leleka_prefill_gdn_rec_kh`) and the scratch.
#[derive(Clone, Copy)]
pub(crate) struct RecurrenceIo {
    pub(crate) state_in: BufferHandle,
    pub(crate) state_out: BufferHandle,
    pub(crate) h: BufferHandle,
    pub(crate) gate: BufferHandle,
    pub(crate) beta: BufferHandle,
    pub(crate) y: BufferHandle,
    pub(crate) witness: BufferHandle,
    pub(crate) scratch: BufferHandle,
}

/// One kernel launch of the list: module entry, grid and block (1-D), dynamic shared memory and arguments.
pub(crate) struct TcLaunch {
    pub(crate) entry: usize,
    pub(crate) grid: u32,
    pub(crate) block: u32,
    pub(crate) smem: u32,
    pub(crate) args: Vec<BatchArg>,
}

/// The five sub-buffers of the scratch, `chunks` chunks each.
#[derive(Clone, Copy)]
struct Scratch {
    ti: BufferHandle,
    te: BufferHandle,
    sc: BufferHandle,
    kq: BufferHandle,
    pi: BufferHandle,
}

impl Scratch {
    /// Carves a scratch allocation of `len` bytes starting at `base`.
    fn carve(base: BufferHandle, len: usize, chunks: usize) -> Result<Self> {
        let mut offset = 0;
        let mut parts = [base; 5];
        for (part, bytes) in parts.iter_mut().zip(SCRATCH_PARTS) {
            let bytes = bytes * chunks;
            *part = base.checked_subspan(len, offset, bytes)?;
            offset += bytes;
        }
        let [ti, te, sc, kq, pi] = parts;
        Ok(Self { ti, te, sc, kq, pi })
    }
}

/// One super-block: first token, chunks, and the tokens of the whole run.
#[derive(Clone, Copy)]
struct Block {
    t0: i64,
    chunks: i32,
    tokens: i64,
}

fn prep_launch(io: &RecurrenceIo, s: &Scratch, b: Block) -> TcLaunch {
    let a = BatchArg::Address;
    TcLaunch {
        entry: PREP,
        grid: b.chunks as u32 * KEY_HEADS as u32,
        block: PREP_THREADS,
        smem: PREP_SMEM,
        args: vec![
            a(io.h),
            a(io.gate),
            a(io.beta),
            a(s.ti),
            a(s.te),
            a(s.sc),
            a(s.kq),
            a(s.pi),
            BatchArg::I64(b.t0),
            BatchArg::I64(b.tokens),
        ],
    }
}

fn scan_launch(plan: &ScanPlan, (io, s): (&RecurrenceIo, &Scratch), (state_in, b): (BufferHandle, Block)) -> TcLaunch {
    let a = BatchArg::Address;
    let (grid, block) = plan.scan_shape();
    TcLaunch {
        entry: plan.scan_entry(),
        grid,
        block,
        smem: SCAN_SMEM,
        args: vec![
            a(state_in),
            a(io.state_out),
            a(io.h),
            a(s.ti),
            a(s.te),
            a(s.sc),
            a(s.kq),
            a(s.pi),
            a(io.y),
            BatchArg::I64(b.t0),
            BatchArg::I32(b.chunks),
            BatchArg::I64(b.tokens),
            a(io.witness),
        ],
    }
}

/// The launches of one prompt chunk of `tokens` tokens (the caller asks `ScanPlan::takes` first; the kernels
/// themselves run any `tokens >= 1`, which the parity test uses): per super-block the prep and the scan, in stream
/// order. The first scan reads `state_in`, the later ones the `state_out` the scan before wrote (in place: a block
/// reads and writes only its own columns). The witness word is raised by every scan whose final state is not finite.
pub(crate) fn launches(
    plan: &ScanPlan,
    io: &RecurrenceIo,
    (scratch_len, tokens): (usize, usize),
) -> Result<Vec<TcLaunch>> {
    if tokens == 0 || scratch_len < SCRATCH_PER_CHUNK * plan.chunks {
        return Err(Error::InvalidQwenShape);
    }
    let scratch = Scratch::carve(io.scratch, scratch_len, plan.chunks)?;
    let blocks = plan.super_blocks(tokens);
    let mut list = Vec::new();
    list.try_reserve_exact(2 * blocks.len()).map_err(|_| Error::HostAllocation)?;
    for (index, (t0, chunks)) in blocks.into_iter().enumerate() {
        let b = Block { t0: t0 as i64, chunks: chunks as i32, tokens: tokens as i64 };
        list.push(prep_launch(io, &scratch, b));
        let from = if index == 0 { io.state_in } else { io.state_out };
        list.push(scan_launch(plan, (io, &scratch), (from, b)));
    }
    Ok(list)
}

#[cfg(test)]
#[path = "gdn_prefill_tc_tests.rs"]
mod tests;
