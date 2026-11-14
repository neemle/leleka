//! The closed inventory of tensors a Qwen4Exp artifact must hold: per-layer common, full-attention, linear-attention
//! and layer-1 PLE tensors with their names, dimensions and pinned GGUF kinds, plus the routed-expert roles.

use super::{ExpectedTensor, GlobalRole, LayerRole, TensorRole};

/// (role, name suffix, dimensions, GGUF kind pinned for it if any) of a tensor of every layer or of one family of
/// layers.
type LayerEntry = (LayerRole, &'static str, &'static [u64], Option<u32>);

const GLOBAL_TENSORS: [(GlobalRole, &str, &[u64], Option<u32>); 5] = [
    (GlobalRole::TokenEmbedding, "token_embd.weight", &[2560, 248320], None),
    (GlobalRole::Output, "output.weight", &[2560, 248320], None),
    (GlobalRole::OutputHcDown, "output_hc_down.weight", &[10240, 320], None),
    (GlobalRole::OutputHcNorm, "output_hc_norm.weight", &[10240], Some(0)),
    (GlobalRole::OutputHcUp, "output_hc_up.weight", &[320, 10240], None),
];

const COMMON_LAYER_TENSORS: [LayerEntry; 16] = [
    (LayerRole::HcAttnDown, "hc_attn_down.weight", &[10240, 320], None),
    (LayerRole::HcAttnUp, "hc_attn_up.weight", &[320, 10240], None),
    (LayerRole::HcAttnInject, "hc_attn_inject.weight", &[10240, 4], None),
    (LayerRole::HcAttnNorm, "hc_attn_norm.weight", &[10240], Some(0)),
    (LayerRole::HcFfnDown, "hc_ffn_down.weight", &[10240, 320], None),
    (LayerRole::HcFfnUp, "hc_ffn_up.weight", &[320, 10240], None),
    (LayerRole::HcFfnInject, "hc_ffn_inject.weight", &[10240, 4], None),
    (LayerRole::HcFfnNorm, "hc_ffn_norm.weight", &[10240], Some(0)),
    (LayerRole::FfnGateInp, "ffn_gate_inp.weight", &[2560, 512], Some(30)),
    (LayerRole::FfnGateInpShared, "ffn_gate_inp_shexp.weight", &[2560], Some(30)),
    (LayerRole::FfnGateShared, "ffn_gate_shexp.weight", &[2560, 640], None),
    (LayerRole::FfnUpShared, "ffn_up_shexp.weight", &[2560, 640], None),
    (LayerRole::FfnDownShared, "ffn_down_shexp.weight", &[640, 2560], None),
    (LayerRole::FfnGateExperts, "ffn_gate_exps.weight", &[2560, 640, 512], None),
    (LayerRole::FfnUpExperts, "ffn_up_exps.weight", &[2560, 640, 512], None),
    (LayerRole::FfnDownExperts, "ffn_down_exps.weight", &[640, 2560, 512], None),
];

/// The tensors of the layers with full attention (every fourth layer).
const FULL_ATTENTION_TENSORS: [LayerEntry; 10] = [
    (LayerRole::AttnQ, "attn_q.weight", &[2560, 12288], None),
    (LayerRole::AttnK, "attn_k.weight", &[2560, 512], None),
    (LayerRole::AttnV, "attn_v.weight", &[2560, 512], None),
    (LayerRole::AttnOutput, "attn_output.weight", &[6144, 2560], None),
    (LayerRole::AttnQNorm, "attn_q_norm.weight", &[256], Some(0)),
    (LayerRole::AttnKNorm, "attn_k_norm.weight", &[256], Some(0)),
    (LayerRole::IndexerQProj, "indexer.q_proj.weight", &[2560, 512], None),
    (LayerRole::IndexerKProj, "indexer.k_proj.weight", &[2560, 128], None),
    (LayerRole::IndexerQNorm, "indexer.q_norm.weight", &[128], Some(0)),
    (LayerRole::IndexerKNorm, "indexer.k_norm.weight", &[128], Some(0)),
];

/// The tensors of the layers with linear attention (the SSM family).
const LINEAR_ATTENTION_TENSORS: [LayerEntry; 9] = [
    (LayerRole::AttnQkv, "attn_qkv.weight", &[2560, 10240], None),
    (LayerRole::AttnGate, "attn_gate.weight", &[2560, 6144], None),
    (LayerRole::SsmOut, "ssm_out.weight", &[6144, 2560], None),
    (LayerRole::SsmConv1d, "ssm_conv1d.weight", &[4, 10240], None),
    (LayerRole::SsmAlpha, "ssm_alpha.weight", &[2560, 48], None),
    (LayerRole::SsmBeta, "ssm_beta.weight", &[2560, 48], None),
    (LayerRole::SsmA, "ssm_a", &[48], Some(0)),
    (LayerRole::SsmDtBias, "ssm_dt.bias", &[48], Some(0)),
    (LayerRole::SsmNorm, "ssm_norm.weight", &[128], Some(0)),
];

/// The extra tensors of layer 1.
const PLE_LAYER_TENSORS: [LayerEntry; 6] = [
    (LayerRole::PleConv1d, "ple_conv1d.weight", &[4, 10240], Some(1)),
    (LayerRole::PleKey, "ple_key.weight", &[2560, 10240], Some(30)),
    (LayerRole::PleNormConv, "ple_norm_conv.weight", &[10240], Some(0)),
    (LayerRole::PleNormKey, "ple_norm_key.weight", &[10240], Some(0)),
    (LayerRole::PleNormQuery, "ple_norm_query.weight", &[10240], Some(0)),
    (LayerRole::PleValue, "ple_value.weight", &[2560, 2560], Some(30)),
];

/// The gate, up and down routed-expert tensors of every layer, in layer order.
pub(super) fn expert_roles() -> impl Iterator<Item = TensorRole> {
    (0..48).flat_map(|layer| {
        [LayerRole::FfnGateExperts, LayerRole::FfnUpExperts, LayerRole::FfnDownExperts]
            .map(|role| TensorRole::Layer { layer, role })
    })
}

fn expected_tensor(role: TensorRole, name: String, dimensions: &[u64], shard: u8, kind: Option<u32>) -> ExpectedTensor {
    ExpectedTensor { role, name, dimensions: dimensions.to_vec(), shard, kind }
}

pub(super) fn expected_inventory() -> Vec<ExpectedTensor> {
    let mut expected = Vec::with_capacity(1224);
    for &(role, name, dimensions, kind) in &GLOBAL_TENSORS {
        expected.push(expected_tensor(TensorRole::Global(role), name.to_owned(), dimensions, 0, kind));
    }
    expected.push(expected_tensor(
        TensorRole::Global(GlobalRole::PerLayerTokenEmbedding),
        "per_layer_token_embd.weight".to_owned(),
        &[160, 320_001_536],
        1,
        Some(20),
    ));
    for layer in 0..48u8 {
        push_layer(&mut expected, layer);
    }
    expected
}

/// The tensors of one layer: the common ones, the attention family of the layer, and the PLE ones of layer 1.
fn push_layer(expected: &mut Vec<ExpectedTensor>, layer: u8) {
    let prefix = format!("blk.{layer}.");
    let family: &[LayerEntry] = if layer % 4 == 3 { &FULL_ATTENTION_TENSORS } else { &LINEAR_ATTENTION_TENSORS };
    let extra: &[LayerEntry] = if layer == 1 { &PLE_LAYER_TENSORS } else { &[] };
    for &(role, name, dimensions, kind) in COMMON_LAYER_TENSORS.iter().chain(family).chain(extra) {
        let role = TensorRole::Layer { layer, role };
        expected.push(expected_tensor(role, format!("{prefix}{name}"), dimensions, 0, kind));
    }
}
