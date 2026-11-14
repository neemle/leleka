//! Model-free GPU smoke of the verify window's PCIe staging copy (`publish_gpu_plan`'s DMA arm): the expert pieces of a
//! group travel from host memory to device staging by `OriginalGpuStream::enqueue_copy_h2d_many`, either as one driver
//! entry per piece or as one `cuMemcpyBatchAsync`, from pageable memory, from page-locked (registered) memory and from
//! a mix of both.
//!
//! Why it exists: on the RTX 3080 laptop under Windows (driver 617.42) `cuMemcpyBatchAsync_v2` from page-locked host
//! memory raised CUDA error 700 (illegal address) in the first decode window of every request that staged a PCIe share.
//! The batch call faults there for a single 16-byte piece, for every source access order and every registration flag;
//! the same pieces copied one call each are exact, and pageable sources are exact either way. `dma_options` therefore
//! leaves the batch call off on Windows and WSL2 (docs/windows.md, "PCIe tier on the laptop"). The `raw_batch_*` cases
//! call the batch whatever the platform default is: they are the check to repeat on a new driver, and FAIL on that
//! laptop.
//!
//! The piece sizes and offsets are those of the real copy (up to 640 KiB, 16-byte aligned, arbitrary page offsets);
//! every round checks every destination byte, including that nothing outside the pieces was written.
//!
//! Run one case per process (a fault poisons the context; `PCIE_COPY_ROUNDS=N` sets the rounds, default 200):
//!   cargo test --release -p leleka-cuda-driver --features cuda-driver,sm86 --lib -- --ignored --nocapture \
//!     pcie_copy_gpu_<case>
use super::dma_options;
use crate::{Context, DeviceBuffer, Driver, OriginalGpuStream, OriginalStreamKind, api::MappedApi};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

const PAGE: usize = 4096;
const SOURCE: usize = 24 << 20;
const DEST: usize = 12 << 20;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Memory {
    Pageable,
    PageLocked,
    /// the first half of the source is page-locked, the second half is not
    Mixed,
}

fn rounds() -> usize {
    std::env::var("PCIE_COPY_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(200)
}

impl Memory {
    fn name(self) -> &'static str {
        match self {
            Memory::Pageable => "pageable",
            Memory::PageLocked => "page-locked",
            Memory::Mixed => "mixed",
        }
    }
    /// End of the page-locked prefix of the source window that starts at `base`.
    fn locked_end(self, base: usize) -> usize {
        match self {
            Memory::Pageable => base,
            Memory::PageLocked => base + SOURCE,
            Memory::Mixed => base + SOURCE / 2,
        }
    }
}

fn run(batch: bool, memory: Memory) {
    let driver = Driver::load().unwrap();
    let ctx = driver.device(0).unwrap().create_context(64 << 20).unwrap();
    let mut dest = ctx.allocate(DEST).unwrap();
    let mut stream = ctx.original_gpu_stream(OriginalStreamKind::NonBlocking).unwrap();

    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    // a page-aligned window inside a heap allocation: pageable unless registered below
    let mut heap = vec![0u8; SOURCE + 2 * PAGE];
    let skew = fill_source(&mut heap, &mut rng);
    let source = &heap[skew..skew + SOURCE];
    let base = source.as_ptr() as usize;
    let locked_end = memory.locked_end(base);
    let api = register_locked(&ctx, base, locked_end);

    let checked = run_rounds(&mut rng, source, (base, locked_end), (&mut stream, &mut dest), batch);
    println!(
        "pcie copy smoke: batch={batch} memory={} rounds={} pieces={checked}: all bytes exact",
        memory.name(),
        rounds()
    );
    if let Some(api) = &api {
        unregister_staging(&ctx, api, base);
    }
    drop(stream);
    drop(dest);
    ctx.close().unwrap();
}

/// Copies `rounds()` random groups and checks every destination byte each time; returns the number of pieces copied.
fn run_rounds(
    rng: &mut Rng,
    source: &[u8],
    bounds: (usize, usize),
    (stream, dest): (&mut OriginalGpuStream<'_>, &mut DeviceBuffer<'_>),
    batch: bool,
) -> usize {
    let destination = dest.handle.expect("live buffer").qwen_address();
    let mut expected = vec![0xA5u8; DEST];
    dest.copy_from(&expected).unwrap();
    let mut checked = 0usize;
    for round in 0..rounds() {
        let pieces = build_group(rng, source, bounds, destination, &mut expected);
        check_round(stream, dest, CopyRound { index: round, pieces: &pieces, uses_batch: batch }, &expected);
        checked += pieces.len();
    }
    checked
}

fn unregister_staging(ctx: &Context<'_>, api: &MappedApi, base: usize) {
    let guard = ctx.enter().unwrap();
    api.unregister_at(base).unwrap();
    guard.finish().unwrap();
}

/// Fills the page-aligned window of `heap` with a pseudo-random pattern; returns its offset.
fn fill_source(heap: &mut [u8], rng: &mut Rng) -> usize {
    let skew = heap.as_ptr().align_offset(PAGE);
    for (i, b) in heap[skew..skew + SOURCE].iter_mut().enumerate() {
        *b = (rng.next() >> 11) as u8 ^ (i as u8);
    }
    skew
}

/// Registers `[base, locked_end)` as page-locked staging; `None` when nothing is to be locked.
fn register_locked(ctx: &Context<'_>, base: usize, locked_end: usize) -> Option<MappedApi> {
    (locked_end > base).then(|| {
        // the bank copy module loads into the current context
        let guard = ctx.enter().unwrap();
        let api = MappedApi::load().unwrap();
        api.register_staging(base, locked_end - base).unwrap();
        guard.finish().unwrap();
        api
    })
}

/// A piece `[lo, hi)` that crosses the register boundary is cut in two.
fn register_cuts(lo: usize, hi: usize, locked_end: usize) -> Vec<(usize, usize)> {
    if lo < locked_end && hi > locked_end { vec![(lo, locked_end), (locked_end, hi)] } else { vec![(lo, hi)] }
}

/// One group: 3..24 pieces (three spans per expert in the real copy), contiguous in staging, cut at the register
/// boundary. `bounds` is `(base, locked_end)`; the expected destination bytes are written to `expected`.
fn build_group<'s>(
    rng: &mut Rng,
    source: &'s [u8],
    bounds: (usize, usize),
    destination: u64,
    expected: &mut [u8],
) -> Vec<(u64, &'s [u8])> {
    let (base, locked_end) = bounds;
    let experts = 1 + rng.below(8) as usize;
    let mut pieces: Vec<(u64, &[u8])> = Vec::new();
    let mut cursor = 0usize;
    for _ in 0..experts * 3 {
        let len = 16 * (1 + rng.below(40_000) as usize);
        if cursor + len > DEST {
            break;
        }
        let at = 16 * rng.below(((SOURCE - len) / 16) as u64) as usize;
        for (a, b) in register_cuts(base + at, base + at + len, locked_end) {
            let piece = &source[a - base..b - base];
            expected[cursor..cursor + piece.len()].copy_from_slice(piece);
            pieces.push((destination + cursor as u64, piece));
            cursor += piece.len();
        }
        cursor = cursor.next_multiple_of(PAGE);
    }
    pieces
}

/// One round of the smoke: its index for failure messages, the pieces copied and whether they go as one batch.
struct CopyRound<'a> {
    index: usize,
    pieces: &'a [(u64, &'a [u8])],
    uses_batch: bool,
}

fn check_round(
    stream: &mut OriginalGpuStream<'_>,
    dest: &DeviceBuffer<'_>,
    copy_round: CopyRound<'_>,
    expected: &[u8],
) {
    let CopyRound { index: round, pieces, uses_batch: batch } = copy_round;
    stream.enqueue_copy_h2d_many(pieces, batch).unwrap_or_else(|e| panic!("round {round}: enqueue failed: {e:?}"));
    stream
        .synchronize()
        .unwrap_or_else(|e| panic!("round {round}: stream failed after {} pieces: {e:?}", pieces.len()));
    let mut got = vec![0u8; DEST];
    dest.copy_to(&mut got).unwrap_or_else(|e| panic!("round {round}: readback failed: {e:?}"));
    if let Some(i) = (0..DEST).find(|&i| got[i] != expected[i]) {
        panic!("round {round}: byte {i} is {:#x}, want {:#x} ({} pieces)", got[i], expected[i], pieces.len());
    }
}

/// The form `publish_gpu_plan` uses on this platform.
fn production() -> bool {
    dma_options().1
}

#[test]
#[ignore = "needs a CUDA device"]
fn pcie_copy_gpu_production_pageable() {
    run(production(), Memory::Pageable);
}
#[test]
#[ignore = "needs a CUDA device"]
fn pcie_copy_gpu_production_page_locked() {
    run(production(), Memory::PageLocked);
}
#[test]
#[ignore = "needs a CUDA device"]
fn pcie_copy_gpu_production_mixed() {
    run(production(), Memory::Mixed);
}
#[test]
#[ignore = "needs a CUDA device"]
fn pcie_copy_gpu_raw_loop_pageable() {
    run(false, Memory::Pageable);
}
#[test]
#[ignore = "needs a CUDA device"]
fn pcie_copy_gpu_raw_loop_page_locked() {
    run(false, Memory::PageLocked);
}
#[test]
#[ignore = "needs a CUDA device"]
fn pcie_copy_gpu_raw_batch_pageable() {
    run(true, Memory::Pageable);
}
#[test]
#[ignore = "needs a CUDA device; FAILS (error 700) on the RTX 3080 laptop under Windows, driver 617.42"]
fn pcie_copy_gpu_raw_batch_page_locked() {
    run(true, Memory::PageLocked);
}
#[test]
#[ignore = "needs a CUDA device; FAILS (error 700) on the RTX 3080 laptop under Windows, driver 617.42"]
fn pcie_copy_gpu_raw_batch_mixed() {
    run(true, Memory::Mixed);
}

/// Host-to-device throughput of the plain per-piece copy from pageable and from page-locked memory, with the piece
/// sizes of an expert (640 KiB) and of a bulk copy (32 MiB). Prints GB/s and the time one call keeps the calling
/// thread: a pageable source is staged by the driver inside the call, a page-locked one is queued and the call returns
/// at once. No assertion on the numbers.
#[test]
#[ignore = "needs a CUDA device; prints a measurement"]
fn pcie_copy_gpu_bandwidth() {
    let driver = Driver::load().unwrap();
    let ctx = driver.device(0).unwrap().create_context(256 << 20).unwrap();
    let dest = ctx.allocate(64 << 20).unwrap();
    let destination = dest.handle.expect("live buffer").qwen_address();
    let mut stream = ctx.original_gpu_stream(OriginalStreamKind::NonBlocking).unwrap();
    let size = 256usize << 20;
    let mut heap = vec![0x5Au8; size + 2 * PAGE];
    let skew = heap.as_ptr().align_offset(PAGE);
    let base = heap.as_mut_ptr() as usize + skew;
    let source = &heap[skew..skew + size];
    let guard = ctx.enter().unwrap();
    let api = MappedApi::load().unwrap();
    guard.finish().unwrap();
    for locked in [false, true] {
        if locked {
            let guard = ctx.enter().unwrap();
            api.register_staging(base, size).unwrap();
            guard.finish().unwrap();
        }
        for piece in [640usize << 10, 32 << 20] {
            bandwidth_case(&mut stream, destination, source, piece, locked);
        }
    }
    unregister_staging(&ctx, &api, base);
    drop(stream);
    drop(dest);
    ctx.close().unwrap();
}

/// Three passes of `source` in `piece`-sized copies; the last two print the throughput.
fn bandwidth_case(stream: &mut OriginalGpuStream<'_>, destination: u64, source: &[u8], piece: usize, locked: bool) {
    let size = source.len();
    let copies = size / piece;
    for pass in 0..3 {
        let started = std::time::Instant::now();
        let mut in_calls = std::time::Duration::ZERO;
        for i in 0..copies {
            let t = std::time::Instant::now();
            stream.enqueue_copy_h2d(destination, &source[i * piece..(i + 1) * piece]).unwrap();
            in_calls += t.elapsed();
        }
        stream.synchronize().unwrap();
        let total = started.elapsed().as_secs_f64();
        if pass > 0 {
            report_bandwidth(locked, piece, (size, copies), total, in_calls);
        }
    }
}

fn report_bandwidth(locked: bool, piece: usize, extent: (usize, usize), total: f64, in_calls: std::time::Duration) {
    let (size, copies) = extent;
    println!(
        "pcie copy bandwidth: {} source, {:>5} KiB pieces: {:.2} GB/s; the calls took {:.0}% of the time on the \
         calling thread ({:.0} us per call)",
        if locked { "page-locked" } else { "pageable   " },
        piece >> 10,
        size as f64 / total / 1e9,
        100.0 * in_calls.as_secs_f64() / total,
        in_calls.as_secs_f64() * 1e6 / copies as f64
    );
}
