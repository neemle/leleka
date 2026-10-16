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
use crate::qsa_prompt_resolver::Resolver;
use crate::{Context, DeviceBuffer, Driver, NativeBatchWorkspace, Result, combine};
use leleka_experimental_ref::{f16::f16_from_f32, kv_q8};

/// Bytes of one page (4 cells, 2 KV heads) of the four runs: K codes, V codes, K scales, V scales.
const PAGE: [usize; 4] = [2048, 2048, 64, 64];
const CAP: usize = 2051;
const HD: usize = 256;
const HEADS: usize = 24;
const CHUNK: usize = 64;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn upload<'ctx>(c: &'ctx Context<'ctx>, bytes: &[u8]) -> Result<DeviceBuffer<'ctx>> {
    let mut b = c.allocate(bytes.len())?;
    if let Err(e) = b.copy_from(bytes) {
        return combine(Err(e), b.release());
    }
    Ok(b)
}
fn addr(b: &DeviceBuffer<'_>) -> u64 {
    b.handle.expect("live buffer").qwen_address()
}
fn f32s(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn i32s(xs: &[i32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn launch(
    c: &Context<'_>,
    m: &Module,
    w: &mut NativeBatchWorkspace<'_>,
    index: usize,
    grid: [u32; 3],
    block: u32,
    args: Vec<Arg>,
) -> Result<()> {
    let mut a = Arguments::new(args)?;
    let g = c.enter()?;
    let op = m.launch(index, grid, block, 0, w.blas()?.stream(), &mut a);
    let sync = w.blas()?.synchronize();
    combine(combine(op, sync), g.finish())
}
fn load(c: &Context<'_>, ptx: &'static [u8], entries: &'static [&'static std::ffi::CStr]) -> Result<Module> {
    let g = c.enter()?;
    let m = Module::load(ptx, entries);
    let pop = g.finish();
    let m = m?;
    pop?;
    Ok(m)
}

/// One 64-value group with a property the encoder must get exactly right.
fn group(rng: &mut Rng, kind: usize) -> [f32; 64] {
    let mut x = [0.0f32; 64];
    match kind % 7 {
        0 => {} // all zero: scale 0, codes 0
        1 => {
            // scale fp16(127/127) = 1: ties at .5 round to even
            for (i, v) in x.iter_mut().enumerate() {
                *v = (i as f32 - 32.0) + 0.5;
            }
            x[0] = 127.0;
        }
        2 => x.iter_mut().for_each(|v| *v = (rng.unit() - 0.5) * 4e-4), // subnormal fp16 scale
        3 => x.iter_mut().for_each(|v| *v = (rng.unit() - 0.5) * 6.0e4), // near the fp16 range
        4 => {
            x.iter_mut().for_each(|v| *v = (rng.unit() - 0.5) * 3.0);
            x[17] = -9.75; // a single negative extreme gives code -127
        }
        5 => x.iter_mut().for_each(|v| *v = (rng.unit() - 0.5) * 1e-6), // scale rounds to fp16 zero: codes 0
        _ => x.iter_mut().for_each(|v| *v = (rng.unit() - 0.5) * (0.01 + 40.0 * rng.unit())),
    }
    x
}

/// Expected images after appending rows `pos0..pos0 + t` of `k`/`v` (`[t][2 heads][256]`): identity layout
/// (host copy and stage) and slot layout through `table` (resident pool). `sentinel` everywhere else.
fn expected(
    k: &[f32],
    v: &[f32],
    pos0: usize,
    t: usize,
    table: &[i32],
    identity_pages: usize,
    resident_pages: usize,
    sentinel: u8,
) -> ([Vec<u8>; 4], [Vec<u8>; 4]) {
    let mut ident = PAGE.map(|n| vec![sentinel; n * identity_pages]);
    let mut slots = PAGE.map(|n| vec![sentinel; n * resident_pages]);
    for r in 0..t {
        let pos = pos0 + r;
        for h in 0..2 {
            for (side, x) in [(0usize, k), (1, v)] {
                let (codes, scales) = kv_q8::quantize_head(&x[(r * 2 + h) * HD..(r * 2 + h + 1) * HD]);
                let place = |image: &mut [Vec<u8>; 4], page: usize| {
                    let row = (page * 2 + h) * 4 + pos % 4;
                    for (d, c) in codes.iter().enumerate() {
                        image[side][row * HD + d] = *c as u8;
                    }
                    for (g, s) in scales.iter().enumerate() {
                        image[2 + side][(row * 4 + g) * 2..(row * 4 + g) * 2 + 2].copy_from_slice(&s.to_le_bytes());
                    }
                };
                place(&mut ident, pos / 4);
                if table[pos / 4] >= 0 {
                    place(&mut slots, table[pos / 4] as usize);
                }
            }
        }
    }
    (ident, slots)
}

#[test]
#[ignore = "needs a CUDA device; model-free"]
fn int8_kv_append_kernels_match_the_original_host_reference_bit_exactly() {
    let driver = Driver::load().expect("CUDA library");
    let device = driver.device(0).expect("device 0");
    let context = device.create_context(768 << 20).expect("bounded context");
    let c = &context;
    let mut w = c.native_batch_workspace().expect("workspace");
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    // 37 rows from 4093: ten pages, some resident (slots in a permuted order), some streamed out
    let (pos0, t) = (4093usize, 37usize);
    let identity_pages = 1040usize;
    let resident_pages = 16usize;
    let mut table = vec![-1i32; identity_pages];
    for (b, s) in (1023..1033).zip([7, -1, 3, -1, 0, 9, -1, 1, 2, -1]) {
        table[b] = s;
    }
    let mut k = Vec::with_capacity(t * 512);
    let mut v = Vec::with_capacity(t * 512);
    for r in 0..t * 8 {
        k.extend_from_slice(&group(&mut rng, r));
        v.extend_from_slice(&group(&mut rng, r + 3));
    }
    let (ident, slots) = expected(&k, &v, pos0, t, &table, identity_pages, resident_pages, 0x5a);
    let fill = |pages: usize| PAGE.map(|n| vec![0x5au8; n * pages]);
    let mut compared = 0usize;

    // 1. prompt path (`leleka_qsa_kv_append`): resident slots, identity stage and identity host copy
    {
        let m = load(c, include_bytes!("qsa_prompt_kv.ptx"), &[c"leleka_qsa_kv_guard", c"leleka_qsa_kv_append", c"leleka_qsa_kv_scale_guard"])
            .expect("prompt KV asset");
        let kb = upload(c, &f32s(&k)).unwrap();
        let vb = upload(c, &f32s(&v)).unwrap();
        let tb = upload(c, &i32s(&table)).unwrap();
        let res: Vec<_> = fill(resident_pages).iter().map(|b| upload(c, b).unwrap()).collect();
        let stage: Vec<_> = fill(identity_pages).iter().map(|b| upload(c, b).unwrap()).collect();
        let host: Vec<_> = fill(identity_pages).iter().map(|b| upload(c, b).unwrap()).collect();
        let mut args = vec![Arg::U64(addr(&kb)), Arg::U64(addr(&vb)), Arg::I64(pos0 as i64), Arg::U64(addr(&tb)), Arg::I64(4)];
        args.extend(res.iter().chain(&stage).chain(&host).map(|b| Arg::U64(addr(b))));
        launch(c, &m, &mut w, 1, [t as u32, 2, 8], 64, args).expect("prompt append");
        for i in 0..4 {
            assert!(res[i].copy_to_owned(slots[i].len()).unwrap() == slots[i], "prompt append: resident run {i}");
            assert!(stage[i].copy_to_owned(ident[i].len()).unwrap() == ident[i], "prompt append: stage run {i}");
            assert!(host[i].copy_to_owned(ident[i].len()).unwrap() == ident[i], "prompt append: host run {i}");
            compared += slots[i].len() + 2 * ident[i].len();
        }
        let g = c.enter().unwrap();
        m.close().unwrap();
        g.finish().unwrap();
        for b in res.into_iter().chain(stage).chain(host).chain([kb, vb, tb]) {
            b.release().unwrap();
        }
    }
    // 2. verify window (`mtp_original_append`, one launch per row at step[kStepPos]): resident slots + host copy
    {
        let m = load(c, include_bytes!("mtp_original_kv.ptx"), &[c"mtp_original_append"]).expect("window KV asset");
        let tb = upload(c, &i32s(&table)).unwrap();
        let res: Vec<_> = fill(resident_pages).iter().map(|b| upload(c, b).unwrap()).collect();
        let host: Vec<_> = fill(identity_pages).iter().map(|b| upload(c, b).unwrap()).collect();
        let mut step = upload(c, &[0u8; 16]).unwrap();
        let kb = upload(c, &f32s(&k)).unwrap();
        let vb = upload(c, &f32s(&v)).unwrap();
        for r in 0..t {
            step.copy_from(&i32s(&[(pos0 + r) as i32, 0, 0, 0])).unwrap();
            let row = (r * 512 * 4) as u64;
            let mut args: Vec<Arg> = res.iter().map(|b| Arg::U64(addr(b))).collect();
            args.extend([
                Arg::U64(addr(&tb)),
                Arg::U64(addr(&step)),
                Arg::U64(addr(&kb) + row),
                Arg::U64(addr(&vb) + row),
                Arg::I32(2),
                Arg::I32(256),
                Arg::I32(4),
            ]);
            args.extend(host.iter().map(|b| Arg::U64(addr(b))));
            launch(c, &m, &mut w, 0, [2, 4, 2], 64, args).expect("window append");
        }
        for i in 0..4 {
            assert!(res[i].copy_to_owned(slots[i].len()).unwrap() == slots[i], "window append: resident run {i}");
            assert!(host[i].copy_to_owned(ident[i].len()).unwrap() == ident[i], "window append: host run {i}");
            compared += slots[i].len() + ident[i].len();
        }
        let g = c.enter().unwrap();
        m.close().unwrap();
        g.finish().unwrap();
        for b in res.into_iter().chain(host).chain([kb, vb, tb, step]) {
            b.release().unwrap();
        }
    }
    w.close().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    context.close().unwrap();
    eprintln!("kv-int8 append: prompt and window kernels bit-exact vs the Original reference over {compared} bytes ({t} rows, 7 group kinds)");
}

/// One query's selection: `blocks` distinct ascending blocks expanded to cells, the last block possibly partial.
fn selection(rng: &mut Rng, n_blocks: usize, near: usize) -> Vec<i32> {
    let mut blocks = std::collections::BTreeSet::new();
    // the recent window (as the indexer's tail) plus top-k blocks spread over the whole context
    for b in near.saturating_sub(64)..near {
        blocks.insert(b);
    }
    while blocks.len() < 512 {
        blocks.insert(rng.below(n_blocks));
    }
    let mut ids: Vec<i32> = blocks.iter().flat_map(|&b| (0..4).map(move |i| (b * 4 + i) as i32)).collect();
    ids.truncate(2048 - rng.below(3));
    ids
}

#[test]
#[ignore = "needs a CUDA device and ~300 MiB of pinned host memory; model-free"]
fn streamed_attention_equals_fully_resident_attention_with_a_20480_cell_window() {
    let driver = Driver::load().expect("CUDA library");
    let device = driver.device(0).expect("device 0");
    let context = device.create_context(1 << 30).expect("bounded context");
    let c = &context;
    let geometry = crate::serving_context::geometry();
    let mut w = c.native_batch_workspace().expect("workspace");
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let n_blocks = 10_240usize; // 40960 cells written
    let slots = geometry.resident_pages_for(20_480).unwrap();
    assert_eq!(slots, 5120);

    // the authoritative K/V: synthetic INT8 codes and positive fp16 scales in the real mapped host copy
    let mut image = PAGE.map(|n| vec![0u8; n * n_blocks]);
    for run in 0..2 {
        image[run].iter_mut().for_each(|b| *b = (rng.below(255) as i32 - 127) as i8 as u8);
    }
    for run in 2..4 {
        for s in image[run].chunks_exact_mut(2) {
            s.copy_from_slice(&f16_from_f32(0.002 + 0.03 * rng.unit()).to_le_bytes());
        }
    }
    let offsets = geometry.stage_offsets().unwrap();
    let mut mapped = {
        let g = c.enter().unwrap();
        let m = MappedAllocation::new();
        g.finish().unwrap();
        m.expect("pinned mapped host copy")
    };
    for i in 0..4 {
        mapped.write(offsets[i], &image[i]).unwrap();
    }
    let runs = geometry.stage_runs().unwrap();
    let host: [u64; 4] = std::array::from_fn(|i| mapped.address(offsets[i], runs[i]).unwrap());

    // fully resident reference: the same bytes, identity page table
    let reference: Vec<_> = image.iter().map(|b| upload(c, b).unwrap()).collect();
    let identity = upload(c, &i32s(&(0..n_blocks as i32).collect::<Vec<_>>())).unwrap();
    // the prompt path's staging (`kv_stage_from_host` through the resident transport): identity, copied from host
    let mut transport = c.original_qsa_resident_transport().expect("transport");
    let stage: Vec<_> = PAGE.iter().map(|n| c.allocate(n * n_blocks).unwrap()).collect();
    transport
        .copy_prefix(&mut w, host, std::array::from_fn(|i| stage[i].handle.unwrap()), n_blocks)
        .expect("stage copy");
    for i in 0..4 {
        assert!(stage[i].copy_to_owned(image[i].len()).unwrap() == image[i], "staged run {i}");
    }
    // the streamed layer: 5120 resident pages, context page table, resolver
    let resident: Vec<_> = PAGE.iter().map(|n| c.allocate(n * slots).unwrap()).collect();
    let table = c.allocate(geometry.page_table_bytes()).unwrap();
    let mut resolver = Resolver::new(c, slots).expect("resolver");
    resolver.reset(&mut w, addr(&table)).expect("reset");
    let res_addr: [u64; 4] = std::array::from_fn(|i| addr(&resident[i]));

    let attention = load(c, include_bytes!("mtp_original_full_attention.ptx"), &[c"leleka_qsa_decode_chunk", c"leleka_qsa_decode_merge"])
        .expect("attention asset");
    let chunks = CAP.div_ceil(CHUNK);
    let stride = chunks * HEADS * HD + 2 * chunks * HEADS;
    let mut ids = c.allocate(3 * CAP * 4).unwrap();
    let mut steps = c.allocate(3 * 16).unwrap();
    let mut q = c.allocate(3 * HEADS * HD * 4).unwrap();
    let scratch = c.allocate(3 * stride * 4).unwrap();
    let out = c.allocate(3 * HEADS * HD * 4).unwrap();
    let (ids_at, steps_at, q_at) = (addr(&ids), addr(&steps), addr(&q));
    let attend = |w: &mut NativeBatchWorkspace<'_>, pools: [u64; 4], table: u64, n: usize| -> Vec<u8> {
        let a = addr(&scratch);
        let mut args: Vec<Arg> = vec![Arg::U64(q_at)];
        args.extend(pools.iter().map(|&p| Arg::U64(p)));
        args.extend([
            Arg::U64(table),
            Arg::U64(ids_at),
            Arg::U64(steps_at),
            Arg::I32(2),
            Arg::I32(4),
            Arg::F32(1.0 / (HD as f32).sqrt()),
            Arg::U64(a),
            Arg::U64(a + (chunks * HEADS * HD * 4) as u64),
            Arg::U64(a + ((chunks * HEADS * HD + chunks * HEADS) * 4) as u64),
            Arg::I32(chunks as i32),
            Arg::I32(CAP as i32),
            Arg::I64(stride as i64),
        ]);
        launch(c, &attention, w, 0, [chunks as u32, 2, n as u32], 256, args).expect("attention chunks");
        let merge = vec![
            Arg::U64(a),
            Arg::U64(a + (chunks * HEADS * HD * 4) as u64),
            Arg::U64(a + ((chunks * HEADS * HD + chunks * HEADS) * 4) as u64),
            Arg::I32(chunks as i32),
            Arg::U64(addr(&out)),
            Arg::I64(stride as i64),
        ];
        launch(c, &attention, w, 1, [HEADS as u32, n as u32, 1], 256, merge).expect("attention merge");
        out.copy_to_owned(3 * HEADS * HD * 4).unwrap()[..n * HEADS * HD * 4].to_vec()
    };

    let (mut calls, mut checked_blocks, mut outputs) = (0usize, 0usize, 0usize);
    for call in 0..64usize {
        let n = 1 + call % 3;
        let near = 2048 + (call * (n_blocks - 2048)) / 64;
        let mut flat = vec![0i32; 3 * CAP];
        let mut step = vec![0i32; 3 * 4];
        let mut named = std::collections::BTreeSet::new();
        for qi in 0..n {
            let sel = selection(&mut rng, n_blocks, near);
            step[qi * 4 + 3] = sel.len() as i32;
            named.extend(sel.iter().map(|&id| id as usize / 4));
            flat[qi * CAP..qi * CAP + sel.len()].copy_from_slice(&sel);
        }
        ids.copy_from(&i32s(&flat)).unwrap();
        steps.copy_from(&i32s(&step)).unwrap();
        let qv: Vec<f32> = (0..3 * HEADS * HD).map(|_| (rng.unit() - 0.5) * 4.0).collect();
        q.copy_from(&f32s(&qv)).unwrap();

        resolver
            .resolve(&mut w, addr(&table), ids_at, steps_at, n, host, res_addr)
            .expect("resolve");
        calls += 1;
        // every block the call named is resident and holds the host bytes; nothing overflowed
        let map = table.copy_to_owned(geometry.page_table_bytes()).unwrap();
        let map: Vec<i32> = map.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
        let pools: Vec<Vec<u8>> = resident.iter().zip(PAGE).map(|(b, len)| b.copy_to_owned(len * slots).unwrap()).collect();
        for &b in &named {
            let s = map[b];
            assert!(s >= 0 && (s as usize) < slots, "call {call}: block {b} not resident ({s})");
            for i in 0..4 {
                let (len, s) = (PAGE[i], s as usize);
                assert!(pools[i][s * len..(s + 1) * len] == image[i][b * len..(b + 1) * len], "call {call}: block {b} run {i}");
            }
            checked_blocks += 1;
        }
        let mut owners: Vec<i32> = map.iter().copied().filter(|&s| s >= 0).collect();
        owners.sort_unstable();
        assert!(owners.windows(2).all(|p| p[0] != p[1]), "call {call}: a slot holds two blocks");
        assert!(map.iter().all(|&s| s >= -1), "call {call}: a claim (-2) survived the call");
        let streamed = attend(&mut w, res_addr, addr(&table), n);
        let full = attend(&mut w, std::array::from_fn(|i| addr(&reference[i])), addr(&identity), n);
        let staged = attend(&mut w, std::array::from_fn(|i| addr(&stage[i])), addr(&identity), n);
        assert!(streamed == full, "call {call}: streamed attention differs from the fully resident one");
        assert!(staged == full, "call {call}: staged attention differs from the fully resident one");
        assert!(f32::from_le_bytes(full[..4].try_into().unwrap()).is_finite());
        outputs += n * HEADS * HD;
    }
    let ctl = resolver.counters().unwrap();
    assert!(!ctl.overflow, "the resolver overflowed");
    assert!(ctl.misses > slots as u64, "the selections never forced an eviction ({} misses)", ctl.misses);
    assert_eq!(ctl.calls, calls as u64);
    eprintln!(
        "kv-stream: {calls} resolve calls over {n_blocks} blocks with {slots} resident pages: {} misses / {} lookups, {checked_blocks} selected blocks resident and byte-equal, {outputs} attention outputs bit-equal to the fully resident and the staged pool",
        ctl.misses, ctl.lookups
    );

    {
        let g = c.enter().unwrap();
        attention.close().unwrap();
        g.finish().unwrap();
    }
    resolver.close().unwrap();
    transport.close().unwrap();
    for b in resident.into_iter().chain(reference).chain(stage).chain([identity, table, ids, steps, q, scratch, out]) {
        b.release().unwrap();
    }
    w.close().unwrap();
    {
        let g = c.enter().unwrap();
        mapped.close().unwrap();
        g.finish().unwrap();
    }
    assert_eq!(context.allocated_bytes(), 0);
    context.close().unwrap();
}
