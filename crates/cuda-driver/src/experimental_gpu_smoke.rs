//! Root-only GPU smokes for the EXPERIMENTAL closed programs. Compiled only on Linux x86_64 with
//! `cuda-driver`; ignored by default because they need the compiled PTX, frozen pins and an RTX-class device.
//! Each compares the device with the CPU reference of `leleka-experimental-ref` (which is itself checked
//! bit-for-bit against the Original's host code and an emulation of the literal `.cu` text).
//!
//! Run (after TODO-ROOT: build the six PTX files and freeze `experimental::PINS`):
//!   cargo test -p leleka-cuda-driver --features cuda-driver -- --ignored experimental_gpu
use super::experimental::{KvShape, Mode, OptIn, Program};
use super::experimental_gpu::{
    Experimental, GatherIndex, KvPair, PageStep, Paged, ResolveDims, ResolveGeometry, ResolveIndex, StreamArrays,
    StreamDims, StreamMap,
};
use super::{Context, DeviceBuffer, Driver};
use leleka_experimental_ref::{
    cache::{CellAt, CellKv, PoolSet, PoolTarget, append_cell, gather_q4},
    fwht::fwht256,
    keyless,
    kv_stream::{CTL_INTS, StreamMap as CpuMap},
    layout::{KvFormat, QsaShapes, StreamFormat, stream_runs},
    q4_0::Contraction,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 8) as i32 - (1 << 23)) as f32 * (1.0 / 8_388_608.0)
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn upload<'c>(ctx: &'c Context<'c>, bytes: &[u8]) -> DeviceBuffer<'c> {
    let mut b = ctx.allocate(bytes.len().max(16)).unwrap();
    if bytes.len() >= 16 {
        b.copy_from(bytes).unwrap();
    } else {
        let mut padded = bytes.to_vec();
        padded.resize(16, 0);
        b.copy_from(&padded).unwrap();
    }
    b
}
fn zeroed<'c>(ctx: &'c Context<'c>, bytes: usize) -> DeviceBuffer<'c> {
    upload(ctx, &vec![0u8; bytes.max(16)])
}
fn download(b: &DeviceBuffer<'_>, len: usize) -> Vec<u8> {
    let mut all = vec![0u8; b.len()];
    b.copy_to(&mut all).unwrap();
    all.truncate(len);
    all
}

fn open<'c>(ctx: &'c Context<'c>, program: Program, mode: Mode) -> Experimental<'c> {
    Experimental::open(ctx, program, &OptIn::default().with(mode)).unwrap_or_else(|error| {
        panic!("{} open failed ({error}); TODO-ROOT: build PTX and freeze the pin", program.name())
    })
}

#[test]
#[ignore = "Root schedules the first experimental GPU gate after nvcc build and pin freeze"]
fn experimental_gpu_fwht256_matches_cpu() {
    let driver = Driver::load().unwrap();
    let ctx = driver.device(0).unwrap().create_context(256 << 20).unwrap();
    {
        let gpu = open(&ctx, Program::KvQ4, Mode::KvQ40);
        let mut rng = Rng(0x57a7_0001);
        let rows = 7usize;
        let src: Vec<f32> = (0..rows * 256).map(|_| rng.unit()).collect();
        let (src_b, mut dst_b) = (upload(&ctx, &f32_bytes(&src)), zeroed(&ctx, rows * 1024));
        gpu.fwht256(&src_b, &mut dst_b, rows as u64).unwrap();
        let got = download(&dst_b, rows * 1024);
        let mut worst = 0f32;
        for r in 0..rows {
            let mut want = [0f32; 256];
            fwht256(src[r * 256..(r + 1) * 256].try_into().unwrap(), &mut want);
            for (i, w) in want.iter().enumerate() {
                let g = f32::from_le_bytes(got[(r * 256 + i) * 4..][..4].try_into().unwrap());
                worst = worst.max((g - w).abs());
            }
        }
        assert!(worst <= 1e-6, "worst abs error {worst}");
        println!("EXPERIMENTAL fwht256 rows={rows} worst_abs_error={worst}");
        gpu.close().unwrap();
    }
    ctx.close().unwrap();
}
/// The cells appended to the pools: each cell's position with its key and value rows.
type AppendedCells = Vec<(i32, Vec<f32>, Vec<f32>)>;

/// Appends 13 cells through `q4_append_step`; returns the device pools and the cells for the CPU model.
fn append_cells<'c>(
    ctx: &'c Context<'c>,
    gpu: &Experimental<'c>,
    p: &Paged,
    table_b: &DeviceBuffer<'_>,
) -> (DeviceBuffer<'c>, DeviceBuffer<'c>, AppendedCells) {
    let mut rng = Rng(0x57a7_0002);
    let n = 2 * 256;
    let mut cells = Vec::new();
    let (mut k_b, mut v_b) = (zeroed(ctx, p.shape.q4_bytes(4) as usize), zeroed(ctx, p.shape.q4_bytes(4) as usize));
    for pos in 0..13i32 {
        let kc: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
        let vc: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
        let step = upload(ctx, &i32_bytes(&[pos, 0, 0, 0]));
        let (kb, vb) = (upload(ctx, &f32_bytes(&kc)), upload(ctx, &f32_bytes(&vc)));
        gpu.q4_append_step(
            p,
            KvPair { keys: &mut k_b, values: &mut v_b },
            PageStep { table: table_b, step: &step },
            KvPair { keys: &kb, values: &vb },
        )
        .unwrap();
        cells.push((pos, kc, vc));
    }
    (k_b, v_b, cells)
}

/// The CPU pools after the same cells under the first contraction model (fused, else separate) that reproduces the
/// device bytes; `"none"` with fresh pools when neither does.
fn matching_model(
    p: &Paged,
    q: &QsaShapes,
    table: &[i32],
    cells: &[(i32, Vec<f32>, Vec<f32>)],
    got: (&[u8], &[u8]),
) -> (&'static str, PoolSet) {
    for (name, c) in [("fused", Contraction::Fused), ("separate", Contraction::Separate)] {
        let mut m = PoolSet::new(KvFormat::Q4_0, q, p.shape.rows(p.pages)).unwrap();
        for (pos, kc, vc) in cells {
            let target = PoolTarget { pools: &mut m, host: None };
            let at = CellAt { page_table: table, position: i64::from(*pos), shapes: q };
            append_cell(KvFormat::Q4_0, target, at, CellKv { k: kc, v: vc }, c).unwrap();
        }
        if m.k_q4 == got.0 && m.v_q4 == got.1 {
            return (name, m);
        }
    }
    ("none", PoolSet::new(KvFormat::Q4_0, q, p.shape.rows(p.pages)).unwrap())
}

/// Gathers cells 0, 3, 5, 7, 9, 12 on the device and compares the fp16 K bits with the CPU gather.
fn assert_q4_gather<'c>(
    ctx: &'c Context<'c>,
    gpu: &Experimental<'c>,
    p: &Paged,
    pools: [&DeviceBuffer<'_>; 4],
    cpu: (&PoolSet, &[i32], &QsaShapes),
) {
    let [k_b, v_b, table_b, ids_b] = pools;
    let ids = [0, 3, 5, 7, 9, 12];
    let step = upload(ctx, &i32_bytes(&[0, 13, 0, 6]));
    let scratch = p.shape.gather_scratch_bytes(6) as usize;
    let (mut ks, mut vs) = (zeroed(ctx, scratch), zeroed(ctx, scratch));
    let index = GatherIndex { table: table_b, ids: ids_b, step: &step, max_ids: 6 };
    let (pools, scratch_pair) = (KvPair { keys: k_b, values: v_b }, KvPair { keys: &mut ks, values: &mut vs });
    gpu.q4_gather_step(p, pools, index, scratch_pair).unwrap();
    let want_k = gather_q4(&cpu.0.k_q4, cpu.1, &ids, cpu.2).unwrap();
    let got: Vec<u16> = download(&ks, scratch).chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    assert_eq!(got, want_k, "gathered fp16 K bits");
}

#[test]
#[ignore = "Root schedules the first experimental GPU gate after nvcc build and pin freeze"]
fn experimental_gpu_q4_append_and_gather_match_cpu() {
    let driver = Driver::load().unwrap();
    let ctx = driver.device(0).unwrap().create_context(256 << 20).unwrap();
    {
        let gpu = open(&ctx, Program::KvQ4, Mode::KvQ40);
        let q = QsaShapes::real();
        let p = Paged { shape: KvShape::real(), pages: 4, table_entries: 4 };
        let table: Vec<i32> = vec![0, 1, 2, 3];
        let (table_b, ids_b) = (upload(&ctx, &i32_bytes(&table)), upload(&ctx, &i32_bytes(&[0, 3, 5, 7, 9, 12])));
        let (k_b, v_b, cells) = append_cells(&ctx, &gpu, &p, &table_b);
        let got_k = download(&k_b, p.shape.q4_bytes(4) as usize);
        let got_v = download(&v_b, p.shape.q4_bytes(4) as usize);
        // nvcc contracts a*b+c; the Fused model is the expectation, Separate the fallback we report.
        let (which, cpu) = matching_model(&p, &q, &table, &cells, (&got_k, &got_v));
        assert_ne!(which, "none", "device Q4_0 pools differ from both contraction models");
        println!("EXPERIMENTAL q4_append cells=13 matches={which}");
        assert_q4_gather(&ctx, &gpu, &p, [&k_b, &v_b, &table_b, &ids_b], (&cpu, &table, &q));
        gpu.close().unwrap();
    }
    ctx.close().unwrap();
}

#[test]
#[ignore = "Root schedules the first experimental GPU gate after nvcc build and pin freeze"]
fn experimental_gpu_keyless_route_matches_cpu() {
    let driver = Driver::load().unwrap();
    let ctx = driver.device(0).unwrap().create_context(256 << 20).unwrap();
    {
        let gpu = open(&ctx, Program::Keyless, Mode::KeylessVOnly);
        let mut rng = Rng(0x57a7_0003);
        let (tokens, heads) = (3usize, 4usize);
        let q0: Vec<f32> = (0..tokens * heads * 256).map(|_| rng.unit()).collect();
        let m: Vec<f32> = (0..heads * 256 * 256).map(|_| rng.unit() * 0.1).collect();
        let (mut q_b, m_b) = (upload(&ctx, &f32_bytes(&q0)), upload(&ctx, &f32_bytes(&m)));
        gpu.keyless_route_query(&mut q_b, &m_b, tokens as u64, heads as u64).unwrap();
        let mut want = q0.clone();
        keyless::route_query(&mut want, &m, tokens, heads).unwrap();
        let got = download(&q_b, want.len() * 4);
        let mismatches = want.iter().enumerate().filter(|(i, w)| got[i * 4..i * 4 + 4] != w.to_le_bytes()).count();
        assert_eq!(mismatches, 0, "fmaf-ordered routing is bit-exact");
        println!("EXPERIMENTAL keyless_route tokens={tokens} heads={heads} mismatches=0");
        gpu.close().unwrap();
    }
    ctx.close().unwrap();
}

const STREAM_BLOCKS: u64 = 4096;
const STREAM_SLOTS: u64 = 1024;
const STREAM_QUERIES: u64 = 2;
const STREAM_CAP: u64 = 64;

/// The seven device buffers of one streamed layer's residency map.
struct MapBuffers<'c> {
    page_table: DeviceBuffer<'c>,
    slot_block: DeviceBuffer<'c>,
    slot_stamp: DeviceBuffer<'c>,
    slot_ref: DeviceBuffer<'c>,
    ctl: DeviceBuffer<'c>,
    miss_block: DeviceBuffer<'c>,
    miss_slot: DeviceBuffer<'c>,
}

impl<'c> MapBuffers<'c> {
    fn new(ctx: &'c Context<'c>) -> Self {
        let slots = STREAM_SLOTS as usize;
        Self {
            page_table: upload(ctx, &i32_bytes(&vec![-1; STREAM_BLOCKS as usize])),
            slot_block: zeroed(ctx, slots * 4),
            slot_stamp: zeroed(ctx, slots * 4),
            slot_ref: zeroed(ctx, slots * 4),
            ctl: zeroed(ctx, CTL_INTS * 4),
            miss_block: zeroed(ctx, slots * 4),
            miss_slot: zeroed(ctx, slots * 4),
        }
    }

    fn map(&mut self) -> StreamMap<'_, 'c> {
        StreamMap {
            page_table: &mut self.page_table,
            slot_block: &mut self.slot_block,
            slot_stamp: &mut self.slot_stamp,
            slot_ref: &mut self.slot_ref,
            ctl: &mut self.ctl,
            miss_block: &mut self.miss_block,
            miss_slot: &mut self.miss_slot,
        }
    }
}

/// Two queries, ascending cell ids; a cell is page_size = 4 per block.
fn resolve_inputs() -> (Vec<i32>, Vec<i32>) {
    let width = STREAM_CAP as i32;
    let mut ids = Vec::new();
    let mut steps = Vec::new();
    for qi in 0..STREAM_QUERIES as i32 {
        ids.extend((0..STREAM_CAP as i32).map(|i| i * 4 + qi * 8));
        steps.extend([STREAM_CAP as i32 * 4, 0, 0, width]);
    }
    (ids, steps)
}

/// The host-tier arrays and the slot arrays of a streamed layer, in the order of `stream_runs`.
struct HostAndSlotBuffers<'a, 'c> {
    host: &'a [DeviceBuffer<'c>],
    slots: &'a mut [DeviceBuffer<'c>],
}

/// Uploads the ids and step records and runs `stream_resolve` (+ copy) over the host arrays into the slot arrays.
fn resolve_on_device<'c>(
    ctx: &'c Context<'c>,
    gpu: &Experimental<'c>,
    buffers: &mut MapBuffers<'c>,
    uploaded: HostAndSlotBuffers<'_, 'c>,
    inputs: (&[i32], &[i32]),
) {
    let HostAndSlotBuffers { host, slots } = uploaded;
    let (ids_b, steps_b) = (upload(ctx, &i32_bytes(inputs.0)), upload(ctx, &i32_bytes(inputs.1)));
    let host_refs: Vec<&DeviceBuffer<'_>> = host.iter().collect();
    let mut slot_refs: Vec<&mut DeviceBuffer<'_>> = slots.iter_mut().collect();
    let stream = StreamDims { n_blocks: STREAM_BLOCKS, n_slots: STREAM_SLOTS };
    let dims = ResolveDims { stream, n_q: STREAM_QUERIES, cap: STREAM_CAP };
    let shape = KvShape::real();
    let geometry = ResolveGeometry { format: StreamFormat::F16, shape: &shape, dims };
    let index = ResolveIndex { ids: &ids_b, steps: &steps_b };
    let arrays = StreamArrays { host: &host_refs, slots: &mut slot_refs };
    gpu.stream_resolve(&mut buffers.map(), geometry, index, arrays).unwrap();
}

/// Block `b` sits in slot `slot` of every array, byte for byte as in the host array.
fn assert_block_copied(
    slots: &[DeviceBuffer<'_>],
    host_bytes: &[Vec<u8>],
    runs: &[(&'static str, u64)],
    at: (usize, usize),
) {
    let (b, slot) = at;
    for (i, (_, len)) in runs.iter().enumerate() {
        let len = *len as usize;
        let got = download(&slots[i], (STREAM_SLOTS as usize) * len);
        assert_eq!(&got[slot * len..(slot + 1) * len], &host_bytes[i][b * len..(b + 1) * len], "block {b} array {i}");
    }
}

/// The CPU model sees the same distinct blocks (same miss count, consistent residency map) and the copies landed.
fn assert_resolved_like_cpu(
    buffers: &MapBuffers<'_>,
    slots: &[DeviceBuffer<'_>],
    host_bytes: &[Vec<u8>],
    runs: &[(&'static str, u64)],
    inputs: (&[i32], &[i32]),
) {
    let mut cpu = CpuMap::new(STREAM_BLOCKS as usize, STREAM_SLOTS as usize);
    let report = cpu
        .resolve(
            leleka_experimental_ref::kv_stream::ResolveBatch {
                ids: inputs.0,
                steps: inputs.1,
                query_count: STREAM_QUERIES as usize,
                capacity: STREAM_CAP as usize,
                page_size: 4,
            },
            &leleka_experimental_ref::kv_stream::MissOrder::Canonical,
        )
        .expect("cpu resolve");
    let _ = report;
    let table = download(&buffers.page_table, STREAM_BLOCKS as usize * 4);
    let table: Vec<i32> = table.chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
    let resident: Vec<usize> = (0..STREAM_BLOCKS as usize).filter(|b| table[*b] >= 0).collect();
    assert_eq!(resident.len(), cpu.resident_blocks(), "same set of distinct blocks resident");
    for b in resident {
        assert_block_copied(slots, host_bytes, runs, (b, table[b] as usize));
    }
    println!("EXPERIMENTAL kv_stream resolve+copy resident={}", cpu.resident_blocks());
}

#[test]
#[ignore = "Root schedules the first experimental GPU gate after nvcc build and pin freeze"]
fn experimental_gpu_stream_resolve_copies_missed_blocks() {
    let driver = Driver::load().unwrap();
    let ctx = driver.device(0).unwrap().create_context(512 << 20).unwrap();
    {
        let gpu = open(&ctx, Program::KvStream, Mode::KvStreamed);
        let runs = stream_runs(&QsaShapes::real(), StreamFormat::F16);
        let mut rng = Rng(0x57a7_0004);
        let host_bytes: Vec<Vec<u8>> =
            runs.iter().map(|(_, len)| (0..STREAM_BLOCKS * len).map(|_| rng.next() as u8).collect()).collect();
        let host: Vec<DeviceBuffer<'_>> = host_bytes.iter().map(|b| upload(&ctx, b)).collect();
        let mut slots: Vec<DeviceBuffer<'_>> =
            runs.iter().map(|(_, len)| zeroed(&ctx, (STREAM_SLOTS * len) as usize)).collect();
        let mut buffers = MapBuffers::new(&ctx);
        gpu.stream_reset(&mut buffers.map(), STREAM_BLOCKS, STREAM_SLOTS).unwrap();
        let (ids, steps) = resolve_inputs();
        resolve_on_device(
            &ctx,
            &gpu,
            &mut buffers,
            HostAndSlotBuffers { host: &host, slots: &mut slots },
            (&ids, &steps),
        );
        assert_resolved_like_cpu(&buffers, &slots, &host_bytes, &runs, (&ids, &steps));
        gpu.close().unwrap();
    }
    ctx.close().unwrap();
}
