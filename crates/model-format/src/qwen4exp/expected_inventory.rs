//! The closed inventory of tensors a Qwen4Exp artifact must hold, built from the compiled shape and the way the files
//! pack it: per-layer common, full-attention, linear-attention, layer-1 PLE and next-token predictor tensors with their
//! names, dimensions and pinned GGUF kinds, plus the routed-expert roles of Flash-Next.

use super::{ExpectedTensor, GlobalRole, LayerRole, PinnedModel, TensorRole};
use leleka_model_profile::{Geometry, TensorLayout};

/// (role, name suffix, dimensions, GGUF kind pinned for it if any) of a tensor of every layer or of one family of
/// layers.
type LayerEntry = (LayerRole, &'static str, Vec<u64>, Option<u32>);

/// The widths of a compiled shape, as tensor dimensions state them.
struct Widths {
    layout: TensorLayout,
    emb: u64,
    hc: u64,
    g: Geometry,
}

impl Widths {
    fn of(model: &PinnedModel) -> Self {
        let g = *model.geometry;
        let (emb, hc) = (u64::from(g.embedding_length), u64::from(g.hc_width()));
        Self { layout: model.files.tensor_layout, emb, hc, g }
    }

    /// The pinned kind of a tensor that the two packings of the published files store differently.
    fn by_layout(&self, split: u32, merged: u32) -> Option<u32> {
        Some(match self.layout {
            TensorLayout::Split => split,
            TensorLayout::Merged => merged,
        })
    }
}

fn global_tensors(w: &Widths) -> [(GlobalRole, &'static str, Vec<u64>, Option<u32>); 5] {
    let (vocab, rank) = (u64::from(w.g.vocab_size), u64::from(w.g.hc_low_rank));
    [
        (GlobalRole::TokenEmbedding, "token_embd.weight", vec![w.emb, vocab], None),
        (GlobalRole::Output, "output.weight", vec![w.emb, vocab], None),
        (GlobalRole::OutputHcDown, "output_hc_down.weight", vec![w.hc, rank], None),
        (GlobalRole::OutputHcNorm, "output_hc_norm.weight", vec![w.hc], Some(0)),
        (GlobalRole::OutputHcUp, "output_hc_up.weight", vec![rank, w.hc], None),
    ]
}

fn hyper_connection_tensors(w: &Widths) -> Vec<LayerEntry> {
    let (rank, count) = (u64::from(w.g.hc_low_rank), u64::from(w.g.hc_count));
    let mut entries = vec![
        (LayerRole::HcAttnUp, "hc_attn_up.weight", vec![rank, w.hc], None),
        (LayerRole::HcAttnNorm, "hc_attn_norm.weight", vec![w.hc], Some(0)),
        (LayerRole::HcFfnUp, "hc_ffn_up.weight", vec![rank, w.hc], None),
        (LayerRole::HcFfnNorm, "hc_ffn_norm.weight", vec![w.hc], Some(0)),
    ];
    match w.layout {
        TensorLayout::Split => entries.extend([
            (LayerRole::HcAttnDown, "hc_attn_down.weight", vec![w.hc, rank], None),
            (LayerRole::HcAttnInject, "hc_attn_inject.weight", vec![w.hc, count], None),
            (LayerRole::HcFfnDown, "hc_ffn_down.weight", vec![w.hc, rank], None),
            (LayerRole::HcFfnInject, "hc_ffn_inject.weight", vec![w.hc, count], None),
        ]),
        TensorLayout::Merged => entries.extend([
            (LayerRole::HcAttnDownInject, "hc_attn_down_inject.weight", vec![w.hc, rank + count], None),
            (LayerRole::HcFfnDownInject, "hc_ffn_down_inject.weight", vec![w.hc, rank + count], None),
        ]),
    }
    entries
}

fn feed_forward_tensors(w: &Widths) -> [LayerEntry; 8] {
    let (experts, ff, shared) =
        (u64::from(w.g.expert_count), u64::from(w.g.expert_feed_forward), u64::from(w.g.shared_feed_forward));
    let gate = w.by_layout(30, 0);
    [
        (LayerRole::FfnGateInp, "ffn_gate_inp.weight", vec![w.emb, experts], gate),
        (LayerRole::FfnGateInpShared, "ffn_gate_inp_shexp.weight", vec![w.emb], gate),
        (LayerRole::FfnGateShared, "ffn_gate_shexp.weight", vec![w.emb, shared], None),
        (LayerRole::FfnUpShared, "ffn_up_shexp.weight", vec![w.emb, shared], None),
        (LayerRole::FfnDownShared, "ffn_down_shexp.weight", vec![shared, w.emb], None),
        (LayerRole::FfnGateExperts, "ffn_gate_exps.weight", vec![w.emb, ff, experts], None),
        (LayerRole::FfnUpExperts, "ffn_up_exps.weight", vec![w.emb, ff, experts], None),
        (LayerRole::FfnDownExperts, "ffn_down_exps.weight", vec![ff, w.emb, experts], None),
    ]
}

/// The tensors of the layers with full attention (every fourth layer, and the predictor block).
fn full_attention_tensors(w: &Widths) -> [LayerEntry; 10] {
    let (head, kv) = (u64::from(w.g.attention_head_dim), u64::from(w.g.attention_kv_width()));
    let (q, out) = (u64::from(w.g.attention_q_width()), u64::from(w.g.attention_output_width()));
    let (key, query) = (u64::from(w.g.indexer_key_length), u64::from(w.g.indexer_query_width()));
    [
        (LayerRole::AttnQ, "attn_q.weight", vec![w.emb, q], None),
        (LayerRole::AttnK, "attn_k.weight", vec![w.emb, kv], None),
        (LayerRole::AttnV, "attn_v.weight", vec![w.emb, kv], None),
        (LayerRole::AttnOutput, "attn_output.weight", vec![out, w.emb], None),
        (LayerRole::AttnQNorm, "attn_q_norm.weight", vec![head], Some(0)),
        (LayerRole::AttnKNorm, "attn_k_norm.weight", vec![head], Some(0)),
        (LayerRole::IndexerQProj, "indexer.q_proj.weight", vec![w.emb, query], None),
        (LayerRole::IndexerKProj, "indexer.k_proj.weight", vec![w.emb, key], None),
        (LayerRole::IndexerQNorm, "indexer.q_norm.weight", vec![key], Some(0)),
        (LayerRole::IndexerKNorm, "indexer.k_norm.weight", vec![key], Some(0)),
    ]
}

/// The projections of a linear-attention layer: Q/K/V with the gate, and beta with alpha, in the way the files pack
/// them.
fn linear_projections(w: &Widths) -> Vec<LayerEntry> {
    let (conv, value) = (u64::from(w.g.ssm_conv_channels()), u64::from(w.g.ssm_value_width()));
    let heads = u64::from(w.g.ssm_value_heads);
    match w.layout {
        TensorLayout::Split => vec![
            (LayerRole::AttnQkv, "attn_qkv.weight", vec![w.emb, conv], None),
            (LayerRole::AttnGate, "attn_gate.weight", vec![w.emb, value], None),
            (LayerRole::SsmAlpha, "ssm_alpha.weight", vec![w.emb, heads], None),
            (LayerRole::SsmBeta, "ssm_beta.weight", vec![w.emb, heads], None),
        ],
        TensorLayout::Merged => vec![
            (LayerRole::AttnQkvGate, "attn_qkv_gate.weight", vec![w.emb, conv + value], None),
            (LayerRole::SsmBetaAlpha, "ssm_beta_alpha.weight", vec![w.emb, 2 * heads], None),
        ],
    }
}

/// The tensors of the layers with linear attention (the SSM family).
fn linear_attention_tensors(w: &Widths) -> Vec<LayerEntry> {
    let (conv, value) = (u64::from(w.g.ssm_conv_channels()), u64::from(w.g.ssm_value_width()));
    let (heads, state) = (u64::from(w.g.ssm_value_heads), u64::from(w.g.ssm_state_size));
    let mut entries = linear_projections(w);
    entries.extend([
        (LayerRole::SsmOut, "ssm_out.weight", vec![value, w.emb], None),
        (LayerRole::SsmConv1d, "ssm_conv1d.weight", vec![u64::from(w.g.ssm_conv_kernel), conv], None),
        (LayerRole::SsmA, "ssm_a", vec![heads], Some(0)),
        (LayerRole::SsmDtBias, "ssm_dt.bias", vec![heads], Some(0)),
        (LayerRole::SsmNorm, "ssm_norm.weight", vec![state], Some(0)),
    ]);
    entries
}

/// The extra tensors of layer 1.
fn ple_layer_tensors(w: &Widths) -> [LayerEntry; 6] {
    let kernel = u64::from(w.g.ssm_conv_kernel);
    [
        (LayerRole::PleConv1d, "ple_conv1d.weight", vec![kernel, w.hc], w.by_layout(1, 30)),
        (LayerRole::PleKey, "ple_key.weight", vec![w.emb, w.hc], Some(30)),
        (LayerRole::PleNormConv, "ple_norm_conv.weight", vec![w.hc], Some(0)),
        (LayerRole::PleNormKey, "ple_norm_key.weight", vec![w.hc], Some(0)),
        (LayerRole::PleNormQuery, "ple_norm_query.weight", vec![w.hc], Some(0)),
        (LayerRole::PleValue, "ple_value.weight", vec![w.emb, w.emb], Some(30)),
    ]
}

/// The extra tensors of the next-token predictor block.
fn predictor_tensors(w: &Widths) -> [LayerEntry; 6] {
    let rank = u64::from(w.g.hc_low_rank);
    [
        (LayerRole::NextnEhProj, "nextn.eh_proj.weight", vec![2 * w.emb, w.emb], None),
        (LayerRole::NextnEnorm, "nextn.enorm.weight", vec![w.emb], Some(0)),
        (LayerRole::NextnHcHeadDown, "nextn.hc_head_down.weight", vec![w.hc, rank], None),
        (LayerRole::NextnHcHeadNorm, "nextn.hc_head_norm.weight", vec![w.hc], Some(0)),
        (LayerRole::NextnHcHeadUp, "nextn.hc_head_up.weight", vec![rank, w.hc], None),
        (LayerRole::NextnHnorm, "nextn.hnorm.weight", vec![w.hc], Some(0)),
    ]
}

/// The gate, up and down routed-expert tensors of every trunk layer, in layer order.
pub(super) fn expert_roles(layers: u8) -> impl Iterator<Item = TensorRole> {
    (0..layers).flat_map(|layer| {
        [LayerRole::FfnGateExperts, LayerRole::FfnUpExperts, LayerRole::FfnDownExperts]
            .map(|role| TensorRole::Layer { layer, role })
    })
}

fn expected_tensor(
    role: TensorRole,
    name: String,
    dimensions: Vec<u64>,
    shard: u8,
    kind: Option<u32>,
) -> ExpectedTensor {
    ExpectedTensor { role, name, dimensions, shard, kind }
}

pub(super) fn expected_inventory(model: &PinnedModel) -> Vec<ExpectedTensor> {
    let w = Widths::of(model);
    let mut expected = Vec::with_capacity(model.tensor_total() as usize);
    for (role, name, dimensions, kind) in global_tensors(&w) {
        expected.push(expected_tensor(TensorRole::Global(role), name.to_owned(), dimensions, 0, kind));
    }
    expected.push(expected_tensor(
        TensorRole::Global(GlobalRole::PerLayerTokenEmbedding),
        "per_layer_token_embd.weight".to_owned(),
        vec![u64::from(w.g.ple_row_width), model.files.ngram.table_rows],
        1,
        Some(20),
    ));
    for layer in 0..w.g.file_blocks() {
        push_layer(&mut expected, &w, layer);
    }
    expected
}

/// The tensors of one block: the common ones, the attention family of the block, the PLE ones of layer 1, and the
/// predictor ones of a block past the trunk.
fn push_layer(expected: &mut Vec<ExpectedTensor>, w: &Widths, layer: u32) {
    let predictor = layer >= w.g.trunk_layers;
    let mut entries = hyper_connection_tensors(w);
    entries.extend(feed_forward_tensors(w));
    if predictor || w.g.is_full_attention(layer) {
        entries.extend(full_attention_tensors(w));
    } else {
        entries.extend(linear_attention_tensors(w));
    }
    if layer == 1 {
        entries.extend(ple_layer_tensors(w));
    }
    if predictor {
        entries.extend(predictor_tensors(w));
    }
    for (role, name, dimensions, kind) in entries {
        let role = TensorRole::Layer { layer: layer as u8, role };
        expected.push(expected_tensor(role, format!("blk.{layer}.{name}"), dimensions, 0, kind));
    }
}
