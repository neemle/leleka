//! The mixture-of-experts pieces on the GPU against the CPU decoder: quantize, the expert activation with
//! quantization, router top-k, the grouped expert products and the weighted combine.
//!
//! Skipped (with a message) when the machine has no GPU adapter.

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::simd::{e8m0_half, f16_to_f32};
use leleka_gptoss::ops;
use leleka_igpu::{Buf, Gpu, GpuActivations, GpuMatrix, MoePlan, SwigluParams, WeightKind};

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

/// Compare GPU Q8_0 activations with the CPU blocks: scales within half rounding, values within one step,
/// and at most 1% of the values off by one.
fn compare_quantized(gpu: &Gpu, act: &leleka_igpu::GpuActivations, cpu: &[u8], what: &str) {
    let (words, scales) = gpu.read_activations(act).unwrap();
    let blocks = cpu.len() / 34;
    let mut flips = 0usize;
    for b in 0..blocks {
        let blk = &cpu[b * 34..(b + 1) * 34];
        let want = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        assert!(
            scales[b] == want,
            "{what}: block {b} scale {} vs {want}",
            scales[b]
        );
        for i in 0..32 {
            let g = words[b * 8 + i / 4].to_le_bytes()[i % 4] as i8;
            let c = blk[2 + i] as i8;
            let diff = (i32::from(g) - i32::from(c)).abs();
            assert!(diff <= 1, "{what}: block {b} element {i}: {g} vs {c}");
            flips += usize::from(diff != 0);
        }
    }
    assert!(
        flips * 100 <= blocks * 32,
        "{what}: {flips} of {} values off by one",
        blocks * 32
    );
    eprintln!("{what}: {flips} of {} values off by one", blocks * 32);
}

#[test]
fn quantize_matches_the_cpu_quantizer() {
    let Some(gpu) = gpu() else { return };
    let d = Dispatch::best();
    let mut rng = Rng(11);
    let (rows, e) = (37usize, 2880usize);
    let x: Vec<f32> = (0..rows * e).map(|_| rng.unit() * 6.0).collect();
    let mut cpu = vec![0u8; rows * e / 32 * 34];
    d.quantize_q8_0(&x, &mut cpu).unwrap();
    let xb = gpu.buf_f32(&x);
    let act = gpu.new_activations(rows, e).unwrap();
    let mut rec = gpu.recorder();
    rec.quantize(&xb, rows, e, &act).unwrap();
    rec.submit().unwrap();
    compare_quantized(&gpu, &act, &cpu, "quantize");
}

#[test]
fn swiglu_quant_matches_the_cpu_activation() {
    let Some(gpu) = gpu() else { return };
    let d = Dispatch::best();
    let mut rng = Rng(12);
    let (rows, n) = (21usize, 2880usize);
    let gate: Vec<f32> = (0..rows * n).map(|_| rng.unit() * 12.0).collect();
    let up: Vec<f32> = (0..rows * n).map(|_| rng.unit() * 12.0).collect();
    let (alpha, limit) = (1.702f32, 7.0f32);
    let mut act = vec![0.0f32; rows * n];
    d.swiglu_oai(&gate, &up, alpha, limit, &mut act).unwrap();
    // the CPU kernel against the scalar definition, so a GPU/CPU gap can be attributed
    for i in (0..act.len()).step_by(997) {
        let want = ops::swiglu_oai(gate[i], up[i], alpha, limit);
        assert!((act[i] - want).abs() <= 1e-5 * (1.0 + want.abs()));
    }
    let mut cpu = vec![0u8; rows * n / 32 * 34];
    d.quantize_q8_0(&act, &mut cpu).unwrap();
    let (gb, ub) = (gpu.buf_f32(&gate), gpu.buf_f32(&up));
    let out = gpu.new_activations(rows, n).unwrap();
    let mut rec = gpu.recorder();
    rec.swiglu_quant(&gb, &ub, rows, n, SwigluParams { alpha, limit }, &out)
        .unwrap();
    rec.submit().unwrap();
    compare_quantized(&gpu, &out, &cpu, "swiglu");
}

const ROUTER_TOKENS: usize = 50;
const ROUTER_WIDTH: usize = 2880;

struct RouterInputs {
    h: Vec<f32>,
    w: Vec<f32>,
    bias: Vec<f32>,
}

fn draw_router_inputs(rng: &mut Rng) -> RouterInputs {
    let (m, e) = (ROUTER_TOKENS, ROUTER_WIDTH);
    let h: Vec<f32> = (0..m * e).map(|_| rng.unit()).collect();
    let w: Vec<f32> = (0..32 * e).map(|_| rng.unit() * 0.05).collect();
    let bias: Vec<f32> = (0..32).map(|_| rng.unit() * 0.5).collect();
    RouterInputs { h, w, bias }
}

fn run_gpu_router(gpu: &Gpu, r: &RouterInputs) -> (Vec<u32>, Vec<f32>) {
    let m = ROUTER_TOKENS;
    let (hb, wb, bb) = (gpu.buf_f32(&r.h), gpu.buf_f32(&r.w), gpu.buf_f32(&r.bias));
    let (ids, weights) = (gpu.zeros(m * 4), gpu.zeros(m * 4));
    let mut rec = gpu.recorder();
    rec.router(&hb, &wb, &bb, m, ROUTER_WIDTH, &ids, &weights)
        .unwrap();
    rec.submit().unwrap();
    (gpu.read_u32(&ids).unwrap(), gpu.read_f32(&weights).unwrap())
}

fn cpu_route(d: &Dispatch, r: &RouterInputs, t: usize) -> Vec<(usize, f32)> {
    let e = ROUTER_WIDTH;
    let mut logits = vec![0.0f32; 32];
    d.rows_dot(&r.h[t * e..(t + 1) * e], &r.w, e, 32, &mut logits)
        .unwrap();
    for (l, b) in logits.iter_mut().zip(&r.bias) {
        *l += b;
    }
    ops::route_top_k(&logits, 4)
}

fn assert_route(got_ids: &[u32], got_w: &[f32], want: &[(usize, f32)], t: usize) {
    for (slot, (ex, weight)) in want.iter().enumerate() {
        assert_eq!(got_ids[t * 4 + slot] as usize, *ex, "token {t} slot {slot}");
        assert!(
            (got_w[t * 4 + slot] - weight).abs() <= 1e-5,
            "token {t} slot {slot}: {} vs {weight}",
            got_w[t * 4 + slot]
        );
    }
}

#[test]
fn router_picks_the_cpu_experts_and_weights() {
    let Some(gpu) = gpu() else { return };
    let d = Dispatch::best();
    let mut rng = Rng(13);
    let r = draw_router_inputs(&mut rng);
    let (got_ids, got_w) = run_gpu_router(&gpu, &r);
    for t in 0..ROUTER_TOKENS {
        let want = cpu_route(&d, &r, t);
        assert_route(&got_ids, &got_w, &want, t);
    }
}

fn mxfp4_rows(rng: &mut Rng, rows: usize, blocks: usize) -> Vec<u8> {
    let mut v = Vec::new();
    for _ in 0..rows * blocks {
        v.push(112 + (rng.next() % 24) as u8);
        v.extend((0..16).map(|_| rng.next() as u8));
    }
    v
}

/// Exact reference of one output: integer block sums from the CPU kernel times the scales, in f64.
fn reference(d: &Dispatch, w: &[u8], a: &[u8], blocks: usize) -> (f64, f64) {
    let mut sums = vec![0i32; blocks];
    d.mxfp4_q8_0_block_sums(w, a, &mut sums).unwrap();
    let (mut exact, mut magnitude) = (0f64, 0f64);
    for b in 0..blocks {
        let sa = f64::from(f16_to_f32(u16::from_le_bytes([a[b * 34], a[b * 34 + 1]])));
        let term = f64::from(sums[b]) * sa * f64::from(e8m0_half(w[b * 17]));
        exact += term;
        magnitude += term.abs();
    }
    (exact, magnitude)
}

const EXPERTS: usize = 6;
const COLUMNS: usize = 40;
const BLOCKS: usize = 5;
const TOKENS: usize = 70;
const USED: usize = 4;
const WIDTH: usize = 64; // width of the expert outputs for the combine

struct Grouped {
    w: Vec<u8>,
    wm: GpuMatrix,
    bias: Vec<f32>,
    bb: Buf,
    a: Vec<u8>,
    am: GpuActivations,
    chosen: Vec<u32>,
}

/// Each token picks `USED` distinct experts.
fn pick_experts(rng: &mut Rng) -> Vec<u32> {
    let mut chosen = Vec::new();
    for _ in 0..TOKENS {
        let mut picks = Vec::new();
        while picks.len() < USED {
            let ex = (rng.next() % EXPERTS as u64) as u32;
            if !picks.contains(&ex) {
                picks.push(ex);
            }
        }
        chosen.extend(picks);
    }
    chosen
}

fn arrange_grouped(gpu: &Gpu, d: &Dispatch, rng: &mut Rng) -> Grouped {
    let (n, blocks, m) = (COLUMNS, BLOCKS, TOKENS);
    let w = mxfp4_rows(rng, EXPERTS * n, blocks);
    let wm = gpu
        .upload_matrix(WeightKind::Mxfp4, EXPERTS * n, blocks * 32, &w)
        .unwrap();
    let bias: Vec<f32> = (0..EXPERTS * n).map(|_| rng.unit()).collect();
    let bb = gpu.buf_f32(&bias);
    let x: Vec<f32> = (0..m * blocks * 32).map(|_| rng.unit() * 4.0).collect();
    let mut a = vec![0u8; m * blocks * 34];
    d.quantize_q8_0(&x, &mut a).unwrap();
    let am = gpu.upload_activations(m, blocks * 32, &a).unwrap();
    let chosen = pick_experts(rng);
    Grouped {
        w,
        wm,
        bias,
        bb,
        a,
        am,
        chosen,
    }
}

fn run_grouped_products(gpu: &Gpu, g: &Grouped, plan: &MoePlan) -> Vec<f32> {
    let out = gpu.zeros(plan.entries() * COLUMNS);
    let mut rec = gpu.recorder();
    rec.moe_matmul(&g.wm, &g.am, plan, true, Some(&g.bb), &out)
        .unwrap();
    rec.submit().unwrap();
    gpu.read_f32(&out).unwrap()
}

fn assert_expert_column(d: &Dispatch, g: &Grouped, got: &[f32], at: (usize, usize, usize, usize)) {
    let (entry, ex, t, c) = at;
    let (n, blocks) = (COLUMNS, BLOCKS);
    let wrow = &g.w[(ex * n + c) * blocks * 17..(ex * n + c + 1) * blocks * 17];
    let arow = &g.a[t * blocks * 34..(t + 1) * blocks * 34];
    let (exact, magnitude) = reference(d, wrow, arow, blocks);
    let want = exact + f64::from(g.bias[ex * n + c]);
    let tolerance = magnitude * (blocks as f64 + 8.0) * 2f64.powi(-23) + 1e-6;
    let gv = f64::from(got[entry * n + c]);
    assert!(
        (gv - want).abs() <= tolerance,
        "expert {ex} token {t} column {c}: gpu {gv} vs {want} (tolerance {tolerance})"
    );
}

/// Entry order: by expert, tokens ascending, slots ascending.
fn assert_products(d: &Dispatch, g: &Grouped, got: &[f32], entries: usize) {
    let mut entry = 0usize;
    for ex in 0..EXPERTS {
        for (i, pick) in g.chosen.iter().enumerate() {
            if *pick as usize != ex {
                continue;
            }
            for c in 0..COLUMNS {
                assert_expert_column(d, g, got, (entry, ex, i / USED, c));
            }
            entry += 1;
        }
    }
    assert_eq!(entry, entries);
}

struct CombineInputs {
    down: Vec<f32>,
    weights: Vec<f32>,
    resid: Vec<f32>,
}

/// The combine: down outputs are random, weights random; result = x + sum over slots in order.
fn draw_combine_inputs(rng: &mut Rng, entries: usize) -> CombineInputs {
    let down: Vec<f32> = (0..entries * WIDTH).map(|_| rng.unit()).collect();
    let weights: Vec<f32> = (0..TOKENS * USED).map(|_| rng.unit().abs()).collect();
    let resid: Vec<f32> = (0..TOKENS * WIDTH).map(|_| rng.unit()).collect();
    CombineInputs {
        down,
        weights,
        resid,
    }
}

fn run_gpu_combine(gpu: &Gpu, plan: &MoePlan, c: &CombineInputs) -> Vec<f32> {
    let (db, wb, xb) = (
        gpu.buf_f32(&c.down),
        gpu.buf_f32(&c.weights),
        gpu.buf_f32(&c.resid),
    );
    let mut rec = gpu.recorder();
    rec.moe_combine(&db, plan, &wb, &xb, WIDTH).unwrap();
    rec.submit().unwrap();
    gpu.read_f32(&xb).unwrap()
}

fn expert_starts(chosen: &[u32]) -> Vec<usize> {
    let mut start = vec![0usize; EXPERTS];
    let mut total = 0;
    for (ex, first) in start.iter_mut().enumerate() {
        *first = total;
        total += chosen.iter().filter(|p| **p as usize == ex).count();
    }
    start
}

/// Entry index of each (token, slot): count earlier picks of the same expert.
fn entry_of_choices(chosen: &[u32]) -> Vec<usize> {
    let start = expert_starts(chosen);
    let mut next = [0usize; EXPERTS];
    let mut entry_of = vec![0usize; chosen.len()];
    for (i, pick) in chosen.iter().enumerate() {
        entry_of[i] = start[*pick as usize] + next[*pick as usize];
        next[*pick as usize] += 1;
    }
    entry_of
}

fn assert_combined(got: &[f32], c: &CombineInputs, entry_of: &[usize]) {
    let e = WIDTH;
    for t in 0..TOKENS {
        for r in 0..e {
            let mut acc = 0.0f32;
            for s in 0..USED {
                acc += c.weights[t * USED + s] * c.down[entry_of[t * USED + s] * e + r];
            }
            let want = c.resid[t * e + r] + acc;
            assert!(
                (got[t * e + r] - want).abs() <= 1e-5 * (1.0 + want.abs()),
                "token {t} element {r}: {} vs {want}",
                got[t * e + r]
            );
        }
    }
}

#[test]
fn grouped_expert_products_and_combine_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let d = Dispatch::best();
    let mut rng = Rng(14);
    let g = arrange_grouped(&gpu, &d, &mut rng);
    let plan = gpu.plan_moe(&g.chosen, USED, EXPERTS).unwrap();
    assert_eq!(plan.entries(), TOKENS * USED);
    let got = run_grouped_products(&gpu, &g, &plan);
    assert_products(&d, &g, &got, plan.entries());

    let c = draw_combine_inputs(&mut rng, plan.entries());
    let got = run_gpu_combine(&gpu, &plan, &c);
    assert_combined(&got, &c, &entry_of_choices(&g.chosen));
}

#[test]
fn bad_plans_are_refused() {
    let Some(gpu) = gpu() else { return };
    assert!(gpu.plan_moe(&[0, 1, 2], 2, 4).is_err()); // not a multiple of the slots
    assert!(gpu.plan_moe(&[0, 9], 2, 4).is_err()); // expert out of range
    assert!(gpu.plan_moe(&[0, 1], 0, 4).is_err());
}
