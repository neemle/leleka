//! The synthetic model: its tensors, quantized weights and reference layers.

#[allow(unused_imports)]
use super::*;

pub(super) fn build_world(seed: u64) -> World {
    let mut r = Lcg(seed);
    let mut t = Vec::new();
    let embd = q8(
        &mut t,
        "token_embd.weight",
        &[E as u64, VOCAB as u64],
        &r.vec(E * VOCAB, 0.5),
    );
    let output = q8(
        &mut t,
        "output.weight",
        &[E as u64, VOCAB as u64],
        &r.vec(E * VOCAB, 0.5),
    );
    let output_norm = f32t(
        &mut t,
        "output_norm.weight",
        &[E as u64],
        (0..E).map(|_| 1.0 + r.gauss(0.1)).collect(),
    );
    let mut layers = Vec::new();
    for l in 0..BLOCKS {
        let n = |s: &str| format!("blk.{l}.{s}");
        layers.push(RefLayer {
            attn_norm: f32t(
                &mut t,
                &n("attn_norm.weight"),
                &[E as u64],
                (0..E).map(|_| 1.0 + r.gauss(0.1)).collect(),
            ),
            wq: q8(&mut t, &n("attn_q.weight"), &[E as u64, QW as u64], &r.vec(E * QW, 0.3)),
            wk: q8(&mut t, &n("attn_k.weight"), &[E as u64, KW as u64], &r.vec(E * KW, 0.3)),
            wv: q8(&mut t, &n("attn_v.weight"), &[E as u64, KW as u64], &r.vec(E * KW, 0.3)),
            wo: q8(
                &mut t,
                &n("attn_output.weight"),
                &[QW as u64, E as u64],
                &r.vec(QW * E, 0.3),
            ),
            bq: f32t(&mut t, &n("attn_q.bias"), &[QW as u64], r.vec(QW, 0.1)),
            bk: f32t(&mut t, &n("attn_k.bias"), &[KW as u64], r.vec(KW, 0.1)),
            bv: f32t(&mut t, &n("attn_v.bias"), &[KW as u64], r.vec(KW, 0.1)),
            bo: f32t(&mut t, &n("attn_output.bias"), &[E as u64], r.vec(E, 0.1)),
            sinks: f32t(&mut t, &n("attn_sinks.weight"), &[HEADS as u64], r.vec(HEADS, 1.0)),
            post_norm: f32t(
                &mut t,
                &n("post_attention_norm.weight"),
                &[E as u64],
                (0..E).map(|_| 1.0 + r.gauss(0.1)).collect(),
            ),
            router_w: f32t(
                &mut t,
                &n("ffn_gate_inp.weight"),
                &[E as u64, NEXP as u64],
                r.vec(E * NEXP, 0.5),
            ),
            router_b: f32t(&mut t, &n("ffn_gate_inp.bias"), &[NEXP as u64], r.vec(NEXP, 0.2)),
            gate: mx(
                &mut t,
                &n("ffn_gate_exps.weight"),
                &[E as u64, FF as u64, NEXP as u64],
                &r.vec(E * FF * NEXP, 0.4),
            ),
            up: mx(
                &mut t,
                &n("ffn_up_exps.weight"),
                &[E as u64, FF as u64, NEXP as u64],
                &r.vec(E * FF * NEXP, 0.4),
            ),
            down: mx(
                &mut t,
                &n("ffn_down_exps.weight"),
                &[FF as u64, E as u64, NEXP as u64],
                &r.vec(FF * E * NEXP, 0.4),
            ),
            gate_b: f32t(
                &mut t,
                &n("ffn_gate_exps.bias"),
                &[FF as u64, NEXP as u64],
                r.vec(FF * NEXP, 0.1),
            ),
            up_b: f32t(
                &mut t,
                &n("ffn_up_exps.bias"),
                &[FF as u64, NEXP as u64],
                r.vec(FF * NEXP, 0.1),
            ),
            down_b: f32t(
                &mut t,
                &n("ffn_down_exps.bias"),
                &[E as u64, NEXP as u64],
                r.vec(E * NEXP, 0.1),
            ),
        });
    }
    World {
        file: build_gguf(&t),
        embd,
        output,
        output_norm,
        layers,
    }
}

// ---------------------------------------------------------------- independent f64 reference ----
