//! The shapes of the compiled kernel sets that streaming and expert retention admit: whole matrices and routed banks.

use super::{LayerRole, TRELLIS_EXPERT_KIND};
use leleka_model_profile::{Geometry, KERNEL_SETS, KernelSet, QWEN4_35B};

type MatrixRow = (&'static [LayerRole], [u32; 2]);

pub(super) struct WholeMatrix {
    pub(super) dimensions: Vec<u64>,
    pub(super) routed: bool,
}

impl WholeMatrix {
    pub(super) fn dense([columns, rows]: [u32; 2]) -> Self {
        Self { dimensions: vec![u64::from(columns), u64::from(rows)], routed: false }
    }
}

/// The trunk layers of the compiled set a file with this layout belongs to: the layers that have routed experts.
pub(super) fn expert_layers(file_blocks: u32, experts: u32, embedding: u32) -> Option<u8> {
    let set = KERNEL_SETS.into_iter().find(|set| {
        let g = &set.geometry;
        g.file_blocks() == file_blocks && g.expert_count == experts && g.embedding_length == embedding
    })?;
    u8::try_from(set.geometry.trunk_layers).ok()
}

fn expert_dimensions(g: &Geometry, role: LayerRole) -> Option<[u64; 3]> {
    let (embedding, forward) = (u64::from(g.embedding_length), u64::from(g.expert_feed_forward));
    let experts = u64::from(g.expert_count);
    match role {
        LayerRole::FfnGateExperts | LayerRole::FfnUpExperts => Some([embedding, forward, experts]),
        LayerRole::FfnDownExperts => Some([forward, embedding, experts]),
        _ => None,
    }
}

fn expert_kinds(set: &KernelSet, role: LayerRole) -> &'static [u32] {
    let down = role == LayerRole::FfnDownExperts;
    match (set.id == QWEN4_35B.id, down) {
        // 8 (Q8_0) and 200 (trellis rows) are the forms a bank built from expert weight files is served in.
        (true, true) => &[8, 18, 21, 22, TRELLIS_EXPERT_KIND],
        (true, false) => &[8, 16, 17, 18, 21, 22, 29, TRELLIS_EXPERT_KIND],
        (false, true) => &[20, 42],
        (false, false) => &[18, 21, 22, 23],
    }
}

/// True when a compiled set has a routed bank of this layer, role, GGUF kind and dimensions.
pub(super) fn is_expert_bank(layer: u8, role: LayerRole, kind: u32, dimensions: &[u64]) -> bool {
    KERNEL_SETS.into_iter().any(|set| {
        u32::from(layer) < set.geometry.trunk_layers
            && expert_kinds(set, role).contains(&kind)
            && expert_dimensions(&set.geometry, role).is_some_and(|wanted| wanted == dimensions)
    })
}

fn feed_forward_rows(g: &Geometry) -> [MatrixRow; 3] {
    use LayerRole as L;
    let (emb, shared) = (g.embedding_length, g.shared_feed_forward);
    [
        (&[L::FfnGateShared, L::FfnUpShared], [emb, shared]),
        (&[L::FfnDownShared], [shared, emb]),
        (&[L::FfnGateInp], [emb, g.expert_count]),
    ]
}

fn linear_rows(g: &Geometry) -> [MatrixRow; 5] {
    use LayerRole as L;
    let (emb, conv, value) = (g.embedding_length, g.ssm_conv_channels(), g.ssm_value_width());
    [
        (&[L::AttnQkv], [emb, conv]),
        (&[L::AttnGate], [emb, value]),
        (&[L::AttnQkvGate], [emb, conv + value]),
        (&[L::SsmConv1d], [g.ssm_conv_kernel, conv]),
        (&[L::SsmOut], [value, emb]),
    ]
}

fn full_attention_rows(g: &Geometry) -> [MatrixRow; 5] {
    use LayerRole as L;
    let emb = g.embedding_length;
    [
        (&[L::AttnOutput], [g.attention_output_width(), emb]),
        (&[L::AttnQ], [emb, g.attention_q_width()]),
        (&[L::AttnK, L::AttnV], [emb, g.attention_kv_width()]),
        (&[L::IndexerQProj], [emb, g.indexer_query_width()]),
        (&[L::IndexerKProj], [emb, g.indexer_key_length]),
    ]
}

fn connection_rows(g: &Geometry) -> [MatrixRow; 3] {
    use LayerRole as L;
    let (width, rank) = (g.hc_width(), g.hc_low_rank);
    [
        (&[L::HcAttnDown, L::HcFfnDown], [width, rank]),
        (&[L::HcAttnUp, L::HcFfnUp], [rank, width]),
        (&[L::HcAttnDownInject, L::HcFfnDownInject], [width, rank + g.hc_count]),
    ]
}

fn ple_matrix(set: &KernelSet, layer: u8, role: LayerRole, kind: u32) -> Option<WholeMatrix> {
    let g = &set.geometry;
    let conv_kind = if set.id == QWEN4_35B.id { 30 } else { 1 };
    let dimensions = match (layer, role) {
        (1, LayerRole::PleKey) if kind == 30 => [g.embedding_length, g.hc_width()],
        (1, LayerRole::PleValue) if kind == 30 => [g.embedding_length, g.embedding_length],
        (1, LayerRole::PleConv1d) if kind == conv_kind => [g.ssm_conv_kernel, g.hc_width()],
        _ => return None,
    };
    Some(WholeMatrix::dense(dimensions))
}

/// The whole matrix a set has for a layer role, if it streams that role whole.
pub(super) fn layer_matrix(set: &KernelSet, layer: u8, role: LayerRole, kind: u32) -> Option<WholeMatrix> {
    let g = &set.geometry;
    if let Some(dimensions) = expert_dimensions(g, role) {
        return Some(WholeMatrix { dimensions: dimensions.to_vec(), routed: true });
    }
    ple_matrix(set, layer, role, kind).or_else(|| {
        let rows = feed_forward_rows(g).into_iter().chain(linear_rows(g));
        let mut rows = rows.chain(full_attention_rows(g)).chain(connection_rows(g));
        rows.find(|row| row.0.contains(&role)).map(|row| WholeMatrix::dense(row.1))
    })
}

#[cfg(test)]
mod tests;
