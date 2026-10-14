//! The mixture-of-experts pieces on the GPU against the CPU decoder: quantize, the expert activation with
//! quantization, router top-k, the grouped expert products and the weighted combine.
//!
//! Skipped (with a message) when the machine has no GPU adapter.

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::simd::{e8m0_half, f16_to_f32};
use leleka_gptoss::ops;
use leleka_igpu::{Gpu, SwigluParams, WeightKind};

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
            (scales[b] - want).abs() <= 2e-3 * want.abs(),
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

#[test]
fn router_picks_the_cpu_experts_and_weights() {
    let Some(gpu) = gpu() else { return };
    let d = Dispatch::best();
    let mut rng = Rng(13);
    let (m, e) = (50usize, 2880usize);
    let h: Vec<f32> = (0..m * e).map(|_| rng.unit()).collect();
    let w: Vec<f32> = (0..32 * e).map(|_| rng.unit() * 0.05).collect();
    let bias: Vec<f32> = (0..32).map(|_| rng.unit() * 0.5).collect();
    let (hb, wb, bb) = (gpu.buf_f32(&h), gpu.buf_f32(&w), gpu.buf_f32(&bias));
    let (ids, weights) = (gpu.zeros(m * 4), gpu.zeros(m * 4));
    let mut rec = gpu.recorder();
    rec.router(&hb, &wb, &bb, m, e, &ids, &weights).unwrap();
    rec.submit().unwrap();
    let (got_ids, got_w) = (gpu.read_u32(&ids).unwrap(), gpu.read_f32(&weights).unwrap());
    for t in 0..m {
        let mut logits = vec![0.0f32; 32];
        d.rows_dot(&h[t * e..(t + 1) * e], &w, e, 32, &mut logits)
            .unwrap();
        for (l, b) in logits.iter_mut().zip(&bias) {
            *l += b;
        }
        let want = ops::route_top_k(&logits, 4);
        for (slot, (ex, weight)) in want.iter().enumerate() {
            assert_eq!(got_ids[t * 4 + slot] as usize, *ex, "token {t} slot {slot}");
            assert!(
                (got_w[t * 4 + slot] - weight).abs() <= 1e-5,
                "token {t} slot {slot}: {} vs {weight}",
                got_w[t * 4 + slot]
            );
        }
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

#[test]
fn grouped_expert_products_and_combine_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let d = Dispatch::best();
    let mut rng = Rng(14);
    let (experts, n, blocks, m, used) = (6usize, 40usize, 5usize, 70usize, 4usize);
    let e = 64usize; // width of the expert outputs for the combine
    let w = mxfp4_rows(&mut rng, experts * n, blocks);
    let wm = gpu
        .upload_matrix(WeightKind::Mxfp4, experts * n, blocks * 32, &w)
        .unwrap();
    let bias: Vec<f32> = (0..experts * n).map(|_| rng.unit()).collect();
    let bb = gpu.buf_f32(&bias);
    let x: Vec<f32> = (0..m * blocks * 32).map(|_| rng.unit() * 4.0).collect();
    let mut a = vec![0u8; m * blocks * 34];
    d.quantize_q8_0(&x, &mut a).unwrap();
    let am = gpu.upload_activations(m, blocks * 32, &a).unwrap();
    // each token picks `used` distinct experts
    let mut chosen = Vec::new();
    for _ in 0..m {
        let mut picks = Vec::new();
        while picks.len() < used {
            let ex = (rng.next() % experts as u64) as u32;
            if !picks.contains(&ex) {
                picks.push(ex);
            }
        }
        chosen.extend(picks);
    }
    let plan = gpu.plan_moe(&chosen, used, experts).unwrap();
    assert_eq!(plan.entries(), m * used);
    let out = gpu.zeros(plan.entries() * n);
    let mut rec = gpu.recorder();
    rec.moe_matmul(&wm, &am, &plan, true, Some(&bb), &out)
        .unwrap();
    rec.submit().unwrap();
    let got = gpu.read_f32(&out).unwrap();
    // entry order: by expert, tokens ascending, slots ascending
    let mut entry = 0usize;
    for ex in 0..experts {
        for (i, pick) in chosen.iter().enumerate() {
            if *pick as usize != ex {
                continue;
            }
            let t = i / used;
            for c in 0..n {
                let wrow = &w[(ex * n + c) * blocks * 17..(ex * n + c + 1) * blocks * 17];
                let arow = &a[t * blocks * 34..(t + 1) * blocks * 34];
                let (exact, magnitude) = reference(&d, wrow, arow, blocks);
                let want = exact + f64::from(bias[ex * n + c]);
                let tolerance = magnitude * (blocks as f64 + 8.0) * 2f64.powi(-23) + 1e-6;
                let g = f64::from(got[entry * n + c]);
                assert!(
                    (g - want).abs() <= tolerance,
                    "expert {ex} token {t} column {c}: gpu {g} vs {want} (tolerance {tolerance})"
                );
            }
            entry += 1;
        }
    }
    assert_eq!(entry, plan.entries());

    // the combine: down outputs are random, weights random; result = x + sum over slots in order
    let down: Vec<f32> = (0..plan.entries() * e).map(|_| rng.unit()).collect();
    let weights: Vec<f32> = (0..m * used).map(|_| rng.unit().abs()).collect();
    let resid: Vec<f32> = (0..m * e).map(|_| rng.unit()).collect();
    let (db, wb, xb) = (
        gpu.buf_f32(&down),
        gpu.buf_f32(&weights),
        gpu.buf_f32(&resid),
    );
    let mut rec = gpu.recorder();
    rec.moe_combine(&db, &plan, &wb, &xb, e).unwrap();
    rec.submit().unwrap();
    let got = gpu.read_f32(&xb).unwrap();
    // entry index of each (token, slot): count earlier picks of the same expert
    let mut next = vec![0usize; experts];
    let mut start = vec![0usize; experts];
    let mut total = 0;
    for (ex, first) in start.iter_mut().enumerate() {
        *first = total;
        total += chosen.iter().filter(|p| **p as usize == ex).count();
    }
    let mut entry_of = vec![0usize; chosen.len()];
    for (i, pick) in chosen.iter().enumerate() {
        entry_of[i] = start[*pick as usize] + next[*pick as usize];
        next[*pick as usize] += 1;
    }
    for t in 0..m {
        for r in 0..e {
            let mut acc = 0.0f32;
            for s in 0..used {
                acc += weights[t * used + s] * down[entry_of[t * used + s] * e + r];
            }
            let want = resid[t * e + r] + acc;
            assert!(
                (got[t * e + r] - want).abs() <= 1e-5 * (1.0 + want.abs()),
                "token {t} element {r}: {} vs {want}",
                got[t * e + r]
            );
        }
    }
}

#[test]
fn bad_plans_are_refused() {
    let Some(gpu) = gpu() else { return };
    assert!(gpu.plan_moe(&[0, 1, 2], 2, 4).is_err()); // not a multiple of the slots
    assert!(gpu.plan_moe(&[0, 9], 2, 4).is_err()); // expert out of range
    assert!(gpu.plan_moe(&[0, 1], 0, 4).is_err());
}
