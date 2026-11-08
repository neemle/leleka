//! RoPE, the half-precision KV store and grouped-query attention with sinks on the GPU against the CPU
//! decoder's functions (`Yarn::rotation`, `rope_neox`, `attend_group_with_sink`).
//!
//! The attention reference reads the same half-precision cache; the GPU folds the softmax online and sums
//! in a different order, so values agree to float32 accumulation error, not bit for bit.
//!
//! Skipped (with a message) when the machine has no GPU adapter.

use leleka_cpu_kernels::Dispatch;
use leleka_gptoss::ops::{self, Group, KvRows, Yarn};
use leleka_igpu::{AttentionBufs, AttentionShape, Gpu, KvStoreShape, RopeShape};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
    }
}

fn gpu() -> Option<Gpu> {
    match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("skipped: {e}");
            None
        }
    }
}

fn rotations(yarn: &Yarn, pos0: usize, m: usize, hd: usize) -> Vec<(f32, f32)> {
    let mut all = Vec::new();
    for t in 0..m {
        let mut r = vec![(0.0f32, 0.0f32); hd / 2];
        yarn.rotation((pos0 + t) as u32, hd, &mut r);
        all.extend(r);
    }
    all
}

fn pack_halves(d: &Dispatch, x: &[f32]) -> (Vec<u16>, Vec<u32>) {
    let mut halves = vec![0u16; x.len()];
    d.f32_to_f16(x, &mut halves).unwrap();
    let words = halves
        .chunks(2)
        .map(|p| u32::from(p[0]) | (u32::from(p[1]) << 16))
        .collect();
    (halves, words)
}

#[test]
fn rope_matches_the_decoders_rotation() {
    let Some(gpu) = gpu() else { return };
    let yarn = Yarn::gpt_oss(150_000.0, 32.0, 4096);
    let (pos0, m, heads, hd) = (700usize, 9usize, 6usize, 64usize);
    let mut rng = Rng(5);
    let x: Vec<f32> = (0..m * heads * hd).map(|_| rng.unit() * 3.0).collect();
    let table = rotations(&yarn, pos0, m, hd);
    let flat: Vec<f32> = table.iter().flat_map(|(c, s)| [*c, *s]).collect();
    let (xb, rb) = (gpu.buf_f32(&x), gpu.buf_f32(&flat));
    let mut rec = gpu.recorder();
    rec.rope(&xb, &rb, RopeShape { token_count: m, head_count: heads, head_dim: hd }).unwrap();
    rec.submit().unwrap();
    let got = gpu.read_f32(&xb).unwrap();
    let mut want = x.clone();
    for t in 0..m {
        for h in 0..heads {
            let at = (t * heads + h) * hd;
            ops::rope_neox(&mut want[at..at + hd], &table[t * hd / 2..(t + 1) * hd / 2]);
        }
    }
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 2e-6 * (1.0 + w.abs()),
            "element {i}: gpu {g} vs cpu {w}"
        );
    }
}

#[test]
fn kv_store_rounds_to_half_like_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let d = Dispatch::best();
    let (m, kw, pos0) = (7usize, 128usize, 5usize);
    let mut rng = Rng(6);
    let x: Vec<f32> = (0..m * kw).map(|_| rng.unit() * 40.0).collect();
    let (halves, _) = pack_halves(&d, &x);
    let cache = gpu.zeros((pos0 + m + 2) * kw / 2);
    let src = gpu.buf_f32(&x);
    let mut rec = gpu.recorder();
    rec.kv_store(&src, &cache, KvStoreShape { row_count: m, kv_width: kw, first_position: pos0 }).unwrap();
    rec.submit().unwrap();
    let words = gpu.read_u32(&cache).unwrap();
    assert!(words[..pos0 * kw / 2].iter().all(|w| *w == 0));
    let mut off_by_one = 0;
    for (i, h) in halves.iter().enumerate() {
        let w = words[pos0 * kw / 2 + i / 2];
        let g = if i % 2 == 0 { w & 0xFFFF } else { w >> 16 } as u16;
        let diff = (i32::from(g) - i32::from(*h)).abs();
        assert!(diff <= 1, "element {i}: gpu {g:#06x} vs cpu {h:#06x}");
        off_by_one += usize::from(diff != 0);
    }
    eprintln!("{off_by_one} of {} halves differ by one ulp", halves.len());
    assert!(words[(pos0 + m) * kw / 2..].iter().all(|w| *w == 0));
}

const KV_HEADS: usize = 2;
const GROUP: usize = 8;
const HD: usize = 64;
const KW: usize = KV_HEADS * HD;
const QW: usize = KV_HEADS * GROUP * HD;

/// Random queries, sinks and the half-precision cache of one attention case.
struct AttnData {
    pos0: usize,
    q: Vec<f32>,
    sinks: Vec<f32>,
    kh: Vec<u16>,
    vh: Vec<u16>,
    kwords: Vec<u32>,
    vwords: Vec<u32>,
}

fn attention_data(d: &Dispatch, (pos0, m): (usize, usize), seed: u64) -> AttnData {
    let positions = pos0 + m;
    let mut rng = Rng(seed);
    let q: Vec<f32> = (0..m * QW).map(|_| rng.unit() * 1.5).collect();
    let k: Vec<f32> = (0..positions * KW).map(|_| rng.unit() * 1.5).collect();
    let v: Vec<f32> = (0..positions * KW).map(|_| rng.unit()).collect();
    let sinks: Vec<f32> = (0..KV_HEADS * GROUP).map(|_| rng.unit() * 2.0).collect();
    let (kh, kwords) = pack_halves(d, &k);
    let (vh, vwords) = pack_halves(d, &v);
    AttnData {
        pos0,
        q,
        sinks,
        kh,
        vh,
        kwords,
        vwords,
    }
}

/// The GPU attention output for the case.
fn gpu_attention(gpu: &Gpu, data: &AttnData, (pos0, m, window): (usize, usize, usize)) -> Vec<f32> {
    let (qb, kb, vb, sb) = (
        gpu.buf_f32(&data.q),
        gpu.buf_u32(&data.kwords),
        gpu.buf_u32(&data.vwords),
        gpu.buf_f32(&data.sinks),
    );
    let out = gpu.zeros(m * QW);
    let scale = 1.0 / (HD as f32).sqrt();
    let mut rec = gpu.recorder();
    let shape = AttentionShape {
        m,
        pos0,
        window,
        kv_width: KW,
        q_width: QW,
        scale,
    };
    let bufs = AttentionBufs { queries: &qb, keys: &kb, values: &vb, sinks: &sb, out: &out };
    rec.attention(shape, bufs).unwrap();
    rec.submit().unwrap();
    gpu.read_f32(&out).unwrap()
}

/// The CPU reference for token `t`, KV head `kvh`: its output row.
fn cpu_head(d: &Dispatch, data: &AttnData, window: usize, pos: usize, kvh: usize) -> Vec<f32> {
    let scale = 1.0 / (HD as f32).sqrt();
    let first = if window != 0 {
        (pos + 1).saturating_sub(window)
    } else {
        0
    };
    let attended = pos + 1 - first;
    let mut scores = vec![0.0f32; GROUP * attended];
    let mut want = vec![0.0f32; GROUP * HD];
    let start = first * KW + kvh * HD;
    let qs = (pos - data.pos0) * QW + kvh * GROUP * HD;
    let queries = Group {
        queries: &data.q[qs..qs + GROUP * HD],
        sinks: &data.sinks[kvh * GROUP..(kvh + 1) * GROUP],
        scale,
    };
    let kv = KvRows {
        keys: &data.kh[start..],
        values: &data.vh[start..],
        stride: KW,
        n: attended,
    };
    ops::attend_group_with_sink(queries, kv, d, &mut scores, &mut want).unwrap();
    want
}

/// The GPU output of token `t`, KV head `kvh` against the CPU reference.
fn check_head(
    d: &Dispatch,
    data: &AttnData,
    got: &[f32],
    case: (usize, usize, usize),
    (t, kvh): (usize, usize),
) {
    let (pos0, m, window) = case;
    let want = cpu_head(d, data, window, pos0 + t, kvh);
    let qs = t * QW + kvh * GROUP * HD;
    for (i, w) in want.iter().enumerate() {
        let g = got[qs + i];
        assert!(
            (g - w).abs() <= 2e-5 * (1.0 + w.abs()),
            "pos0 {pos0} m {m} window {window}: token {t} kv head {kvh} element {i}: gpu {g} vs cpu {w}"
        );
    }
}

fn attention_case(gpu: &Gpu, pos0: usize, m: usize, window: usize, seed: u64) {
    let d = Dispatch::best();
    let data = attention_data(&d, (pos0, m), seed);
    let got = gpu_attention(gpu, &data, (pos0, m, window));
    for t in 0..m {
        for kvh in 0..KV_HEADS {
            check_head(&d, &data, &got, (pos0, m, window), (t, kvh));
        }
    }
}

#[test]
fn attention_matches_the_cpu_for_full_and_sliding_layers() {
    let Some(gpu) = gpu() else { return };
    for (pos0, m) in [(0, 1), (0, 70), (33, 40), (100, 3), (0, 129)] {
        for window in [0, 5, 40] {
            attention_case(&gpu, pos0, m, window, 100 + (pos0 * 7 + m) as u64);
        }
    }
}

#[test]
fn attention_refuses_shapes_it_does_not_implement() {
    let Some(gpu) = gpu() else { return };
    let (q, c, s, o) = (gpu.zeros(512), gpu.zeros(64), gpu.zeros(8), gpu.zeros(512));
    let mut rec = gpu.recorder();
    let shape = |kv_width, q_width| AttentionShape {
        m: 1,
        pos0: 0,
        window: 0,
        kv_width,
        q_width,
        scale: 0.125,
    };
    let bufs = AttentionBufs { queries: &q, keys: &c, values: &c, sinks: &s, out: &o };
    assert!(rec.attention(shape(64, 512), bufs).is_ok());
    assert!(rec.attention(shape(64, 256), bufs).is_err()); // group is not 8
    assert!(rec.attention(shape(60, 480), bufs).is_err()); // head dim is not 64
    rec.submit().unwrap();
}
