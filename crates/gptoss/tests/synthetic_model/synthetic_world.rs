//! The synthetic model: its tensors, quantized weights and reference layers.

#[allow(unused_imports)]
use super::*;

/// The norm weights: one around 1.
fn norm_weights(r: &mut Lcg) -> Vec<f32> {
    (0..E).map(|_| 1.0 + r.gauss(0.1)).collect()
}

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
    let norm = norm_weights(&mut r);
    let output_norm = f32t(&mut t, "output_norm.weight", &[E as u64], norm);
    let mut layers = Vec::new();
    for l in 0..BLOCKS {
        layers.push(build_layer(&mut t, &mut r, l));
    }
    World {
        file: build_gguf(&t),
        embd,
        output,
        output_norm,
        layers,
    }
}

/// One block's tensors, drawn from `r` in the order of the layer's fields.
fn build_layer(t: &mut Vec<Tensor>, r: &mut Lcg, l: usize) -> RefLayer {
    let mut layer = RefLayer::default();
    fill_attention(&mut layer, t, r, l);
    fill_router(&mut layer, t, r, l);
    fill_experts(&mut layer, t, r, l);
    layer
}

fn fill_attention(layer: &mut RefLayer, t: &mut Vec<Tensor>, r: &mut Lcg, l: usize) {
    let n = |s: &str| format!("blk.{l}.{s}");
    let norm = norm_weights(r);
    layer.attn_norm = f32t(t, &n("attn_norm.weight"), &[E as u64], norm);
    layer.wq = q8(t, &n("attn_q.weight"), &[E as u64, QW as u64], &r.vec(E * QW, 0.3));
    layer.wk = q8(t, &n("attn_k.weight"), &[E as u64, KW as u64], &r.vec(E * KW, 0.3));
    layer.wv = q8(t, &n("attn_v.weight"), &[E as u64, KW as u64], &r.vec(E * KW, 0.3));
    layer.wo = q8(t, &n("attn_output.weight"), &[QW as u64, E as u64], &r.vec(QW * E, 0.3));
    layer.bq = f32t(t, &n("attn_q.bias"), &[QW as u64], r.vec(QW, 0.1));
    layer.bk = f32t(t, &n("attn_k.bias"), &[KW as u64], r.vec(KW, 0.1));
    layer.bv = f32t(t, &n("attn_v.bias"), &[KW as u64], r.vec(KW, 0.1));
    layer.bo = f32t(t, &n("attn_output.bias"), &[E as u64], r.vec(E, 0.1));
    layer.sinks = f32t(t, &n("attn_sinks.weight"), &[HEADS as u64], r.vec(HEADS, 1.0));
}

fn fill_router(layer: &mut RefLayer, t: &mut Vec<Tensor>, r: &mut Lcg, l: usize) {
    let n = |s: &str| format!("blk.{l}.{s}");
    let norm = norm_weights(r);
    layer.post_norm = f32t(t, &n("post_attention_norm.weight"), &[E as u64], norm);
    let dims = [E as u64, NEXP as u64];
    layer.router_w = f32t(t, &n("ffn_gate_inp.weight"), &dims, r.vec(E * NEXP, 0.5));
    layer.router_b = f32t(t, &n("ffn_gate_inp.bias"), &[NEXP as u64], r.vec(NEXP, 0.2));
}

fn fill_experts(layer: &mut RefLayer, t: &mut Vec<Tensor>, r: &mut Lcg, l: usize) {
    let n = |s: &str| format!("blk.{l}.{s}");
    let (efn, fen) = ([E as u64, FF as u64, NEXP as u64], [FF as u64, E as u64, NEXP as u64]);
    layer.gate = mx(t, &n("ffn_gate_exps.weight"), &efn, &r.vec(E * FF * NEXP, 0.4));
    layer.up = mx(t, &n("ffn_up_exps.weight"), &efn, &r.vec(E * FF * NEXP, 0.4));
    layer.down = mx(t, &n("ffn_down_exps.weight"), &fen, &r.vec(FF * E * NEXP, 0.4));
    let (ff_ne, e_ne) = ([FF as u64, NEXP as u64], [E as u64, NEXP as u64]);
    layer.gate_b = f32t(t, &n("ffn_gate_exps.bias"), &ff_ne, r.vec(FF * NEXP, 0.1));
    layer.up_b = f32t(t, &n("ffn_up_exps.bias"), &ff_ne, r.vec(FF * NEXP, 0.1));
    layer.down_b = f32t(t, &n("ffn_down_exps.bias"), &e_ne, r.vec(E * NEXP, 0.1));
}

// ---------------------------------------------------------------- independent f64 reference ----
