//! Tests of the gpt-oss CPU ops against f64 references: RMS norm, YaRN RoPE (range, rotation, norm), attention with
//! sinks and head groups across kernel levels, expert routing softmax, and the clamped SwiGLU.

use super::*;

#[test]
fn rms_norm_matches_an_f64_formula() {
    let x: Vec<f32> = (0..2880)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.07)
        .collect();
    let w: Vec<f32> = (0..2880).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let mut out = vec![0.0; 2880];
    rms_norm(&x, &w, 1e-5, &mut out);
    let mean: f64 = x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / 2880.0;
    for i in 0..2880 {
        let expected = f64::from(x[i]) / (mean + 1e-5).sqrt() * f64::from(w[i]);
        assert!(
            (f64::from(out[i]) - expected).abs() <= 2e-6 * expected.abs().max(1.0),
            "element {i}"
        );
    }
}

#[test]
fn yarn_correction_range_for_gpt_oss() {
    // n_dims 64, original context 4096, base 150000: values computed independently in f64.
    let y = Yarn::gpt_oss(150000.0, 32.0, 4096);
    let corr = |n_rot: f64| {
        64.0 * (4096.0 / (n_rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * 150000f64.ln())
    };
    let expected = [corr(32.0).floor().max(0.0), corr(1.0).ceil().min(63.0)];
    let got = y.corr_dims(64);
    assert_eq!([f64::from(got[0]), f64::from(got[1])], expected);
    assert!(got[0] < got[1]);
}

#[test]
fn rotation_at_position_zero_is_the_scaled_identity() {
    let y = Yarn::gpt_oss(150000.0, 32.0, 4096);
    let mut r = vec![(0.0, 0.0); 32];
    y.rotation(0, 64, &mut r);
    let m = 1.0 + 0.1 * 32f32.ln();
    for (c, s) in r {
        assert!((c - m).abs() < 1e-6 && s.abs() < 1e-6);
    }
}

#[test]
fn rotation_matches_the_closed_form_for_the_first_and_last_pairs() {
    let y = Yarn::gpt_oss(150000.0, 32.0, 4096);
    let mut r = vec![(0.0, 0.0); 32];
    let pos = 1234u32;
    y.rotation(pos, 64, &mut r);
    let mscale = 1.0 + 0.1 * 32f64.ln();
    let corr = y.corr_dims(64);
    for i in [0usize, 5, 17, 31] {
        let extrap = f64::from(pos) * 150000f64.powf(-2.0 * i as f64 / 64.0);
        let ramp = 1.0
            - ((i as f64 - f64::from(corr[0]))
                / (f64::from(corr[1]) - f64::from(corr[0])).max(0.001))
            .clamp(0.0, 1.0);
        let theta = extrap / 32.0 * (1.0 - ramp) + extrap * ramp;
        let (c, s) = r[i];
        // f32 angle recurrence versus the f64 closed form: allow the accumulated f32 error.
        assert!(
            (f64::from(c) - theta.cos() * mscale).abs() < 5e-3,
            "pair {i} cos"
        );
        assert!(
            (f64::from(s) - theta.sin() * mscale).abs() < 5e-3,
            "pair {i} sin"
        );
    }
}

#[test]
fn rope_preserves_the_norm_up_to_the_magnitude_scale() {
    let y = Yarn::gpt_oss(150000.0, 32.0, 4096);
    let mut r = vec![(0.0, 0.0); 32];
    y.rotation(777, 64, &mut r);
    let mut head: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin()).collect();
    let before: f32 = head.iter().map(|v| v * v).sum::<f32>().sqrt();
    rope_neox(&mut head, &r);
    let after: f32 = head.iter().map(|v| v * v).sum::<f32>().sqrt();
    let m = 1.0 + 0.1 * 32f32.ln();
    assert!((after / before - m).abs() < 1e-4);
}

fn flat<const N: usize>(rows: &[[f32; N]]) -> Vec<f32> {
    rows.iter().flatten().copied().collect()
}

/// Round to half precision and back: what the cache holds, so references can use the same values.
fn round_half(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|v| leleka_cpu_sys::simd::f16_to_f32(leleka_cpu_sys::simd::f32_to_f16(*v)))
        .collect()
}

fn to_bits(values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .map(|v| leleka_cpu_sys::simd::f32_to_f16(*v))
        .collect()
}

/// One `attend_with_sink` run at one kernel level.
fn attend_at(dispatch: &Dispatch, head: Head, kv: KvRows) -> Vec<f32> {
    let mut scores = vec![0.0f32; kv.n.max(1)];
    let mut out = vec![9.0f32; head.query.len()];
    attend_with_sink(head, kv, dispatch, &mut scores, &mut out).unwrap();
    out
}

/// Runs `attend_with_sink` at every kernel level this machine supports.
fn attend_everywhere(head: Head, keys: &[f32], values: &[f32], stride: usize, n: usize) -> Vec<Vec<f32>> {
    let Head { query, scale, sink } = head;
    let (keys, values) = (to_bits(keys), to_bits(values));
    let mut results = Vec::new();
    for isa in leleka_cpu_kernels::Isa::ALL {
        let Ok(dispatch) = Dispatch::with_isa(isa) else {
            continue;
        };
        let kv = KvRows {
            keys: &keys,
            values: &values,
            stride,
            n,
        };
        results.push(attend_at(&dispatch, Head { query, scale, sink }, kv));
    }
    results
}

#[test]
fn attention_with_a_huge_sink_attends_to_nothing_and_a_very_negative_sink_is_plain_softmax() {
    let q = [1.0f32, 0.0];
    let ks = flat(&[[1.0f32, 0.0], [0.0, 1.0], [2.0, 0.0]]);
    let vs = flat(&[[1.0f32, 10.0], [2.0, 20.0], [3.0, 30.0]]);
    for out in attend_everywhere(Head { query: &q, scale: 1.0, sink: 1000.0 }, &ks, &vs, 2, 3) {
        assert!(
            out.iter().all(|v| v.abs() < 1e-6),
            "sink absorbs all weight: {out:?}"
        );
    }
    let e: Vec<f64> = [1.0f64, 0.0, 2.0].iter().map(|s| s.exp()).collect();
    let z: f64 = e.iter().sum();
    let expected0 = (e[0] * 1.0 + e[1] * 2.0 + e[2] * 3.0) / z;
    for out in attend_everywhere(Head { query: &q, scale: 1.0, sink: -1000.0 }, &ks, &vs, 2, 3) {
        assert!((f64::from(out[0]) - expected0).abs() < 1e-5);
    }
}

#[test]
fn attention_with_a_finite_sink_matches_an_f64_reference() {
    let q = [0.3f32, -0.7, 0.2];
    let ks: Vec<[f32; 3]> = (0..6)
        .map(|i| [(i as f32).sin(), (i as f32 * 0.5).cos(), 0.1 * i as f32])
        .collect();
    let vs: Vec<[f32; 3]> = (0..6).map(|i| [i as f32, -(i as f32), 1.0]).collect();
    let sink = 0.8f32;
    let scale = 0.125f32;
    // positions 1..6: the slices begin at position 1
    let (kf, vf) = (round_half(&flat(&ks)), round_half(&flat(&vs)));
    let logits: Vec<f64> = (1..6)
        .map(|p| {
            (0..3)
                .map(|d| f64::from(q[d]) * f64::from(kf[p * 3 + d]))
                .sum::<f64>()
                * f64::from(scale)
        })
        .collect();
    let m = logits.iter().cloned().fold(f64::from(sink), f64::max);
    let z: f64 = logits.iter().map(|l| (l - m).exp()).sum::<f64>() + (f64::from(sink) - m).exp();
    for out in attend_everywhere(Head { query: &q, scale, sink }, &kf[3..], &vf[3..], 3, 5) {
        for d in 0..3 {
            let expected: f64 = (1..6)
                .map(|p| (logits[p - 1] - m).exp() / z * f64::from(vf[p * 3 + d]))
                .sum();
            assert!((f64::from(out[d]) - expected).abs() < 1e-5, "dim {d}");
        }
    }
}

/// xorshift values in `[-spread / 2, spread / 2)`.
fn uniform_source(seed: u64, spread: f32) -> impl FnMut() -> f32 {
    let mut state = seed;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * spread
    }
}

/// Queries, sinks and the half-precision cache of the grouped-heads test.
struct GroupCase {
    queries: Vec<f32>,
    sinks: Vec<f32>,
    keys: Vec<u16>,
    values: Vec<u16>,
    dims: (usize, usize, usize, usize), // head width, stride, positions, heads
}

impl GroupCase {
    fn new() -> Self {
        let (hd, stride, n, heads) = (64usize, 128usize, 100usize, 4usize);
        let mut rnd = uniform_source(0xABCD, 3.0);
        let queries: Vec<f32> = (0..heads * hd).map(|_| rnd()).collect();
        let sinks: Vec<f32> = (0..heads).map(|_| rnd()).collect();
        let ks: Vec<f32> = (0..(n - 1) * stride + hd).map(|_| rnd()).collect();
        let vs: Vec<f32> = (0..(n - 1) * stride + hd).map(|_| rnd()).collect();
        let (keys, values) = (to_bits(&ks), to_bits(&vs));
        GroupCase {
            queries,
            sinks,
            keys,
            values,
            dims: (hd, stride, n, heads),
        }
    }

    fn kv(&self) -> KvRows<'_> {
        KvRows {
            keys: &self.keys,
            values: &self.values,
            stride: self.dims.1,
            n: self.dims.2,
        }
    }

    /// The grouped kernel's output for all heads.
    fn grouped(&self, dispatch: &Dispatch) -> Vec<f32> {
        let (hd, _stride, n, heads) = self.dims;
        let mut grouped = vec![0.0f32; heads * hd];
        let group = Group {
            queries: &self.queries,
            sinks: &self.sinks,
            scale: 0.125,
        };
        let mut scores = vec![0.0; heads * n];
        attend_group_with_sink(group, self.kv(), dispatch, &mut scores, &mut grouped).unwrap();
        grouped
    }

    /// The grouped kernel equals the single-head kernel head by head.
    fn check(&self, isa: leleka_cpu_kernels::Isa, dispatch: &Dispatch) {
        let (hd, heads) = (self.dims.0, self.dims.3);
        let grouped = self.grouped(dispatch);
        for g in 0..heads {
            let head = Head {
                query: &self.queries[g * hd..(g + 1) * hd],
                scale: 0.125,
                sink: self.sinks[g],
            };
            let single = attend_at(dispatch, head, self.kv());
            assert_eq!(
                &grouped[g * hd..(g + 1) * hd],
                &single[..],
                "{isa} head {g}"
            );
        }
    }
}

#[test]
fn a_group_of_heads_equals_the_same_heads_one_at_a_time() {
    let case = GroupCase::new();
    for isa in leleka_cpu_kernels::Isa::ALL {
        let Ok(dispatch) = Dispatch::with_isa(isa) else {
            continue;
        };
        case.check(isa, &dispatch);
    }
}

#[test]
fn attention_over_a_realistic_cache_agrees_across_kernel_levels() {
    // 64-wide heads at the cache stride of a KV head pair, 300 positions
    let (hd, stride, n) = (64usize, 128usize, 300usize);
    let mut rnd = uniform_source(0x1234_5678, 4.0);
    let q: Vec<f32> = (0..hd).map(|_| rnd()).collect();
    let ks: Vec<f32> = round_half(
        &(0..(n - 1) * stride + hd)
            .map(|_| rnd())
            .collect::<Vec<_>>(),
    );
    let vs: Vec<f32> = round_half(
        &(0..(n - 1) * stride + hd)
            .map(|_| rnd())
            .collect::<Vec<_>>(),
    );
    let results = attend_everywhere(Head { query: &q, scale: 0.125, sink: 0.5 }, &ks, &vs, stride, n);
    assert!(!results.is_empty());
    for out in &results[1..] {
        for (a, b) in results[0].iter().zip(out) {
            assert!((a - b).abs() < 2e-5 * (1.0 + a.abs()), "{a} vs {b}");
        }
    }
    assert_matches_f64_softmax(&results[0], (&q, &ks, &vs), (hd, stride, n));
}

/// Against an f64 softmax with sink 0.5 and scale 0.125.
fn assert_matches_f64_softmax(
    result: &[f32],
    (q, ks, vs): (&[f32], &[f32], &[f32]),
    (hd, stride, n): (usize, usize, usize),
) {
    let scale = 0.125f64;
    let logits: Vec<f64> = (0..n)
        .map(|i| {
            (0..hd)
                .map(|j| f64::from(q[j]) * f64::from(ks[i * stride + j]))
                .sum::<f64>()
                * scale
        })
        .collect();
    let m = logits.iter().cloned().fold(0.5f64, f64::max);
    let z: f64 = logits.iter().map(|l| (l - m).exp()).sum::<f64>() + (0.5f64 - m).exp();
    for j in 0..hd {
        let expected: f64 = (0..n)
            .map(|i| (logits[i] - m).exp() / z * f64::from(vs[i * stride + j]))
            .sum();
        assert!(
            (f64::from(result[j]) - expected).abs() < 1e-4 * (1.0 + expected.abs()),
            "column {j}"
        );
    }
}

#[test]
fn routing_picks_the_largest_logits_and_softmaxes_only_those() {
    let logits = [0.1f32, 2.0, -1.0, 2.0, 0.5, 1.0];
    let r = route_top_k(&logits, 3);
    assert_eq!(r.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![1, 3, 5]);
    let sum: f32 = r.iter().map(|(_, w)| w).sum();
    assert!((sum - 1.0).abs() < 1e-6);
    let e: Vec<f64> = [2.0f64, 2.0, 1.0].iter().map(|v| v.exp()).collect();
    let z: f64 = e.iter().sum();
    assert!((f64::from(r[0].1) - e[0] / z).abs() < 1e-6);
    assert!((f64::from(r[2].1) - e[2] / z).abs() < 1e-6);
}

#[test]
fn swiglu_oai_matches_the_definition_including_both_clamps() {
    let f = |g: f64, l: f64| {
        let x = g.min(7.0);
        let y = l.clamp(-7.0, 7.0);
        x * (1.0 / (1.0 + (-1.702 * x).exp())) * (y + 1.0)
    };
    for (g, l) in [
        (0.0, 0.0),
        (1.0, 2.0),
        (-3.0, 0.5),
        (9.0, 1.0),
        (2.0, 20.0),
        (2.0, -20.0),
        (-20.0, 3.0),
    ] {
        let got = f64::from(swiglu_oai(g as f32, l as f32, 1.702, 7.0));
        assert!(
            (got - f(g, l)).abs() < 1e-5 * f(g, l).abs().max(1.0),
            "gate {g} linear {l}"
        );
    }
    // The gate is clamped only from above.
    assert!(swiglu_oai(-50.0, 1.0, 1.702, 7.0).abs() < 1e-6);
}
