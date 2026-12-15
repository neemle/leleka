//! The streamed-vs-resident attention proof (STRA-338 size pass: moved out of the test function).

use super::{
    Arg, CAP, CHUNK, Context, DeviceBuffer, Driver, HD, HEADS, KernelShape, MappedAllocation, Module,
    NativeBatchWorkspace, PAGE, PoolAddresses, Resolver, Rng, SelectedRows, addr, f16_from_f32, f32s, i32s, launch,
    load, selection, upload,
};
use crate::OriginalQsaResidentTransport;
use std::collections::BTreeSet;

const N_BLOCKS: usize = 10_240; // 40960 cells written
const CALLS: usize = 64;

/// The authoritative K/V: synthetic INT8 codes and positive fp16 scales.
fn synthetic_image(rng: &mut Rng) -> [Vec<u8>; 4] {
    let mut image = PAGE.map(|n| vec![0u8; n * N_BLOCKS]);
    for run in &mut image[..2] {
        run.iter_mut().for_each(|b| *b = (rng.below(255) as i32 - 127) as i8 as u8);
    }
    for run in &mut image[2..4] {
        for s in run.as_chunks_mut::<2>().0.iter_mut() {
            s.copy_from_slice(&f16_from_f32(0.002 + 0.03 * rng.unit()).to_le_bytes());
        }
    }
    image
}

/// The real mapped host copy holding `image` and the device addresses of its four runs.
fn map_host(c: &Context<'_>, image: &[Vec<u8>; 4]) -> (MappedAllocation, [u64; 4]) {
    let geometry = c.serving_geometry();
    let offsets = geometry.stage_offsets().unwrap();
    let mut mapped = {
        let g = c.enter().unwrap();
        let m = MappedAllocation::new(geometry);
        g.finish().unwrap();
        m.expect("pinned mapped host copy")
    };
    for i in 0..4 {
        mapped.write(offsets[i], &image[i]).unwrap();
    }
    let runs = geometry.stage_runs().unwrap();
    let host = std::array::from_fn(|i| mapped.address(offsets[i], runs[i]).unwrap());
    (mapped, host)
}

/// The device pools the three attentions read.
struct Pools<'c> {
    /// fully resident reference: the same bytes, identity page table
    reference: Vec<DeviceBuffer<'c>>,
    identity: DeviceBuffer<'c>,
    /// the prompt path's staging (`kv_stage_from_host` through the resident transport): identity, copied from host
    stage: Vec<DeviceBuffer<'c>>,
    /// the streamed layer: resident pages and the context page table
    resident: Vec<DeviceBuffer<'c>>,
    table: DeviceBuffer<'c>,
}

impl<'c> Pools<'c> {
    fn new(c: &'c Context<'c>, image: &[Vec<u8>; 4], slots: usize) -> Self {
        let reference = image.iter().map(|b| upload(c, b).unwrap()).collect();
        let identity = upload(c, &i32s(&(0..N_BLOCKS as i32).collect::<Vec<_>>())).unwrap();
        let stage = PAGE.iter().map(|n| c.allocate(n * N_BLOCKS).unwrap()).collect();
        let resident = PAGE.iter().map(|n| c.allocate(n * slots).unwrap()).collect();
        let table = c.allocate(c.serving_geometry().page_table_bytes()).unwrap();
        Self { reference, identity, stage, resident, table }
    }

    fn addresses(buffers: &[DeviceBuffer<'_>]) -> [u64; 4] {
        std::array::from_fn(|i| addr(&buffers[i]))
    }
}

/// The sealed decode attention and its per-call inputs.
struct Attention<'c> {
    c: &'c Context<'c>,
    module: Module,
    chunks: usize,
    stride: usize,
    ids: DeviceBuffer<'c>,
    steps: DeviceBuffer<'c>,
    q: DeviceBuffer<'c>,
    scratch: DeviceBuffer<'c>,
    out: DeviceBuffer<'c>,
}

impl<'c> Attention<'c> {
    fn new(c: &'c Context<'c>) -> Self {
        let ptx = include_bytes!("../mtp_original_full_attention.ptx");
        let module = load(c, ptx, &[c"leleka_qsa_decode_chunk", c"leleka_qsa_decode_merge"]).expect("attention asset");
        let chunks = CAP.div_ceil(CHUNK);
        let stride = chunks * HEADS * HD + 2 * chunks * HEADS;
        let ids = c.allocate(3 * CAP * 4).unwrap();
        let steps = c.allocate(3 * 16).unwrap();
        let q = c.allocate(3 * HEADS * HD * 4).unwrap();
        let scratch = c.allocate(3 * stride * 4).unwrap();
        let out = c.allocate(3 * HEADS * HD * 4).unwrap();
        Self { c, module, chunks, stride, ids, steps, q, scratch, out }
    }

    /// Select `n` queries' blocks around `near`, upload ids, steps and queries; returns the blocks the call names.
    fn load_call(&mut self, rng: &mut Rng, n: usize, near: usize) -> BTreeSet<usize> {
        let mut flat = vec![0i32; 3 * CAP];
        let mut step = vec![0i32; 3 * 4];
        let mut named = BTreeSet::new();
        for qi in 0..n {
            let sel = selection(rng, N_BLOCKS, near);
            step[qi * 4 + 3] = sel.len() as i32;
            named.extend(sel.iter().map(|&id| id as usize / 4));
            flat[qi * CAP..qi * CAP + sel.len()].copy_from_slice(&sel);
        }
        self.ids.copy_from(&i32s(&flat)).unwrap();
        self.steps.copy_from(&i32s(&step)).unwrap();
        let qv: Vec<f32> = (0..3 * HEADS * HD).map(|_| (rng.unit() - 0.5) * 4.0).collect();
        self.q.copy_from(&f32s(&qv)).unwrap();
        named
    }

    fn chunk_args(&self, pools: [u64; 4], table: u64) -> Vec<Arg> {
        let a = addr(&self.scratch);
        let mut args: Vec<Arg> = vec![Arg::U64(addr(&self.q))];
        args.extend(pools.iter().map(|&p| Arg::U64(p)));
        args.extend([
            Arg::U64(table),
            Arg::U64(addr(&self.ids)),
            Arg::U64(addr(&self.steps)),
            Arg::I32(2),
            Arg::I32(4),
            Arg::F32(1.0 / (HD as f32).sqrt()),
            Arg::U64(a),
            Arg::U64(a + (self.chunks * HEADS * HD * 4) as u64),
            Arg::U64(a + ((self.chunks * HEADS * HD + self.chunks * HEADS) * 4) as u64),
            Arg::I32(self.chunks as i32),
            Arg::I32(CAP as i32),
            Arg::I64(self.stride as i64),
        ]);
        args
    }

    fn merge_args(&self) -> Vec<Arg> {
        let a = addr(&self.scratch);
        vec![
            Arg::U64(a),
            Arg::U64(a + (self.chunks * HEADS * HD * 4) as u64),
            Arg::U64(a + ((self.chunks * HEADS * HD + self.chunks * HEADS) * 4) as u64),
            Arg::I32(self.chunks as i32),
            Arg::U64(addr(&self.out)),
            Arg::I64(self.stride as i64),
        ]
    }

    fn attend(&self, w: &mut NativeBatchWorkspace<'_>, pools: [u64; 4], table: u64, n: usize) -> Vec<u8> {
        let args = self.chunk_args(pools, table);
        launch(
            self.c,
            &self.module,
            w,
            KernelShape { index: 0, grid: [self.chunks as u32, 2, n as u32], block: 256 },
            args,
        )
        .expect("attention chunks");
        let merge = self.merge_args();
        launch(self.c, &self.module, w, KernelShape { index: 1, grid: [HEADS as u32, n as u32, 1], block: 256 }, merge)
            .expect("attention merge");
        self.out.copy_to_owned(3 * HEADS * HD * 4).unwrap()[..n * HEADS * HD * 4].to_vec()
    }
}

impl<'c> Attention<'c> {
    /// Unload the module and hand back the per-call buffers for release.
    fn close(self, c: &Context<'_>) -> [DeviceBuffer<'c>; 5] {
        {
            let g = c.enter().unwrap();
            self.module.close().unwrap();
            g.finish().unwrap();
        }
        [self.ids, self.steps, self.q, self.scratch, self.out]
    }
}

/// The whole proof: fixtures, the 64 resolve-and-compare calls and their counters.
struct Stream<'c> {
    w: NativeBatchWorkspace<'c>,
    rng: Rng,
    slots: usize,
    image: [Vec<u8>; 4],
    mapped: MappedAllocation,
    host: [u64; 4],
    transport: OriginalQsaResidentTransport<'c>,
    pools: Pools<'c>,
    resolver: Resolver<'c>,
    res_addr: [u64; 4],
    attention: Attention<'c>,
    counts: Counts,
}

/// What the proof has covered so far.
#[derive(Default)]
struct Counts {
    calls: usize,
    checked_blocks: usize,
    outputs: usize,
}

impl<'c> Stream<'c> {
    fn new(c: &'c Context<'c>) -> Self {
        let mut w = c.native_batch_workspace().expect("workspace");
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let slots = c.serving_geometry().resident_pages_for(20_480).unwrap();
        assert_eq!(slots, 5120);
        let image = synthetic_image(&mut rng);
        let (mapped, host) = map_host(c, &image);
        let pools = Pools::new(c, &image, slots);
        let transport = Self::stage_prefix(c, &mut w, &pools, (&image, host));
        let mut resolver = Resolver::new(c, slots).expect("resolver");
        resolver.reset(&mut w, addr(&pools.table)).expect("reset");
        let res_addr = Pools::addresses(&pools.resident);
        let attention = Attention::new(c);
        let counts = Counts::default();
        Self { w, rng, slots, image, mapped, host, transport, pools, resolver, res_addr, attention, counts }
    }

    /// The prompt path's staging copy from the mapped host copy; checks the staged bytes.
    fn stage_prefix(
        c: &'c Context<'c>,
        w: &mut NativeBatchWorkspace<'c>,
        pools: &Pools<'c>,
        (image, host): (&[Vec<u8>; 4], [u64; 4]),
    ) -> OriginalQsaResidentTransport<'c> {
        let mut transport = c.original_qsa_resident_transport().expect("transport");
        let stage = std::array::from_fn(|i| pools.stage[i].handle.unwrap());
        transport.copy_prefix(w, host, stage, N_BLOCKS).expect("stage copy");
        for (i, (stage, run)) in pools.stage.iter().zip(image).enumerate() {
            assert!(stage.copy_to_owned(run.len()).unwrap() == *run, "staged run {i}");
        }
        transport
    }

    fn call(&mut self, call: usize) {
        let n = 1 + call % 3;
        let near = 2048 + (call * (N_BLOCKS - 2048)) / CALLS;
        let named = self.attention.load_call(&mut self.rng, n, near);
        let (ids, steps) = (addr(&self.attention.ids), addr(&self.attention.steps));
        let table = addr(&self.pools.table);
        self.resolver
            .resolve(
                &mut self.w,
                table,
                SelectedRows { ids, steps, row_count: n },
                PoolAddresses { host: self.host, resident: self.res_addr },
            )
            .expect("resolve");
        self.counts.calls += 1;
        self.check_resident(call, &named);
        self.compare_attention(call, n);
        self.counts.outputs += n * HEADS * HD;
    }

    /// Every block the call named is resident and holds the host bytes; nothing overflowed.
    fn check_resident(&mut self, call: usize, named: &BTreeSet<usize>) {
        let bytes = self.pools.table.context.serving_geometry().page_table_bytes();
        let map = self.pools.table.copy_to_owned(bytes).unwrap();
        let map: Vec<i32> = map.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
        let slots = self.slots;
        let pools: Vec<Vec<u8>> =
            self.pools.resident.iter().zip(PAGE).map(|(b, len)| b.copy_to_owned(len * slots).unwrap()).collect();
        for &b in named {
            self.check_block(call, b, map[b], &pools);
            self.counts.checked_blocks += 1;
        }
        let mut owners: Vec<i32> = map.iter().copied().filter(|&s| s >= 0).collect();
        owners.sort_unstable();
        assert!(owners.windows(2).all(|p| p[0] != p[1]), "call {call}: a slot holds two blocks");
        assert!(map.iter().all(|&s| s >= -1), "call {call}: a claim (-2) survived the call");
    }

    fn check_block(&self, call: usize, b: usize, s: i32, pools: &[Vec<u8>]) {
        assert!(s >= 0 && (s as usize) < self.slots, "call {call}: block {b} not resident ({s})");
        for i in 0..4 {
            let (len, s) = (PAGE[i], s as usize);
            assert!(
                pools[i][s * len..(s + 1) * len] == self.image[i][b * len..(b + 1) * len],
                "call {call}: block {b} run {i}"
            );
        }
    }

    fn compare_attention(&mut self, call: usize, n: usize) {
        let p = &self.pools;
        let (table, identity) = (addr(&p.table), addr(&p.identity));
        let streamed = self.attention.attend(&mut self.w, self.res_addr, table, n);
        let full = self.attention.attend(&mut self.w, Pools::addresses(&p.reference), identity, n);
        let staged = self.attention.attend(&mut self.w, Pools::addresses(&p.stage), identity, n);
        assert!(streamed == full, "call {call}: streamed attention differs from the fully resident one");
        assert!(staged == full, "call {call}: staged attention differs from the fully resident one");
        assert!(f32::from_le_bytes(full[..4].try_into().unwrap()).is_finite());
    }

    fn report(&self) {
        let ctl = self.resolver.counters().unwrap();
        assert!(!ctl.overflow, "the resolver overflowed");
        assert!(ctl.misses > self.slots as u64, "the selections never forced an eviction ({} misses)", ctl.misses);
        assert_eq!(ctl.calls, self.counts.calls as u64);
        eprintln!(
            "kv-stream: {} resolve calls over {N_BLOCKS} blocks with {} resident pages: {} misses / {} lookups, \
             {} selected blocks resident and byte-equal, {} attention outputs bit-equal to the fully resident \
             and the staged pool",
            self.counts.calls, self.slots, ctl.misses, ctl.lookups, self.counts.checked_blocks, self.counts.outputs
        );
    }

    fn release(mut self, c: &Context<'_>) {
        let [ids, steps, q, scratch, out] = self.attention.close(c);
        self.resolver.close().unwrap();
        self.transport.close().unwrap();
        let p = self.pools;
        let extra = [p.identity, p.table, ids, steps, q, scratch, out];
        for b in p.resident.into_iter().chain(p.reference).chain(p.stage).chain(extra) {
            b.release().unwrap();
        }
        self.w.close().unwrap();
        {
            let g = c.enter().unwrap();
            self.mapped.close().unwrap();
            g.finish().unwrap();
        }
    }
}

pub(super) fn prove() {
    let driver = Driver::load().expect("CUDA library");
    let device = driver.device(0).expect("device 0");
    let context = device.create_context(1 << 30).expect("bounded context");
    let c = &context;
    let mut stream = Stream::new(c);
    for call in 0..CALLS {
        stream.call(call);
    }
    stream.report();
    stream.release(c);
    assert_eq!(context.allocated_bytes(), 0);
    context.close().unwrap();
}
