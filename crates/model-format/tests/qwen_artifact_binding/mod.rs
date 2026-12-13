//! Independent SDET143 component oracles. [SEC][UC-143] adversarial cases.
//! Logical extents are not opened real model files; miniature owners never pass pins.
use super::*;
mod fixtures;
use fixtures::{Meta, TinyOwner};
#[path = "../qwen_rows_sdet/mod.rs"]
mod qwen_rows_sdet;

fn profile_values() -> BTreeMap<String, MetadataValue> {
    fixtures::metadata()
        .into_iter()
        .filter_map(|(key, value)| {
            if !key.starts_with("qwen4exp.") {
                return None;
            }
            let value = match value {
                Meta::U64(v) => MetadataValue::Unsigned(v),
                Meta::F32(v) => MetadataValue::Float(f64::from(v)),
                Meta::U64s(v) => MetadataValue::UnsignedArray(v),
                _ => panic!("unexpected profile value"),
            };
            Some((key, value))
        })
        .collect()
}

fn synthetic_tokenizer() -> TokenizerMetadata {
    TokenizerMetadata {
        model: "gpt2".to_owned(),
        pre: "qwen35".to_owned(),
        tokens: (0..248320).map(|i| format!("synthetic_{i}")).collect(),
        merges: vec![],
        token_types: None,
        special_ids: BTreeMap::from([
            ("tokenizer.ggml.bos_token_id".to_owned(), 248044),
            ("tokenizer.ggml.padding_token_id".to_owned(), 248044),
            ("tokenizer.ggml.eos_token_id".to_owned(), 248046),
        ]),
        chat_template: "synthetic template".to_owned(),
    }
}

fn snapshots() -> [MetadataSnapshot; 2] {
    let values = profile_values();
    let tokenizer = synthetic_tokenizer();
    [
        MetadataSnapshot {
            architecture: Some("qwen4exp".to_owned()),
            split_no: Some(0),
            split_count: Some(2),
            split_tensors_count: Some(1224),
            values,
            tokenizer: Some(tokenizer),
        },
        MetadataSnapshot {
            architecture: None,
            split_no: Some(1),
            split_count: Some(2),
            split_tensors_count: Some(1224),
            values: BTreeMap::new(),
            tokenizer: None,
        },
    ]
}
fn validate(
    indexes: &[TensorIndex; 2],
    metadata: &[MetadataSnapshot; 2],
) -> Result<ValidatedBindingView, BindingError> {
    validate_logical_views([
        LogicalShardView { index: &indexes[0], metadata: metadata[0].clone() },
        LogicalShardView { index: &indexes[1], metadata: metadata[1].clone() },
    ])
}
fn failure(indexes: &[TensorIndex; 2], metadata: &[MetadataSnapshot; 2]) -> BindingError {
    match validate(indexes, metadata) {
        Ok(_) => panic!("invalid logical binding published"),
        Err(error) => error,
    }
}
const GLOBAL_ROLES: [(&str, GlobalRole); 6] = [
    ("token_embd.weight", GlobalRole::TokenEmbedding),
    ("output.weight", GlobalRole::Output),
    ("output_hc_down.weight", GlobalRole::OutputHcDown),
    ("output_hc_norm.weight", GlobalRole::OutputHcNorm),
    ("output_hc_up.weight", GlobalRole::OutputHcUp),
    ("per_layer_token_embd.weight", GlobalRole::PerLayerTokenEmbedding),
];

const LAYER_ROLES: [(&str, LayerRole); 41] = [
    ("hc_attn_down.weight", LayerRole::HcAttnDown),
    ("hc_attn_up.weight", LayerRole::HcAttnUp),
    ("hc_attn_inject.weight", LayerRole::HcAttnInject),
    ("hc_attn_norm.weight", LayerRole::HcAttnNorm),
    ("hc_ffn_down.weight", LayerRole::HcFfnDown),
    ("hc_ffn_up.weight", LayerRole::HcFfnUp),
    ("hc_ffn_inject.weight", LayerRole::HcFfnInject),
    ("hc_ffn_norm.weight", LayerRole::HcFfnNorm),
    ("ffn_gate_inp.weight", LayerRole::FfnGateInp),
    ("ffn_gate_inp_shexp.weight", LayerRole::FfnGateInpShared),
    ("ffn_gate_shexp.weight", LayerRole::FfnGateShared),
    ("ffn_up_shexp.weight", LayerRole::FfnUpShared),
    ("ffn_down_shexp.weight", LayerRole::FfnDownShared),
    ("ffn_gate_exps.weight", LayerRole::FfnGateExperts),
    ("ffn_up_exps.weight", LayerRole::FfnUpExperts),
    ("ffn_down_exps.weight", LayerRole::FfnDownExperts),
    ("attn_qkv.weight", LayerRole::AttnQkv),
    ("attn_gate.weight", LayerRole::AttnGate),
    ("ssm_out.weight", LayerRole::SsmOut),
    ("ssm_conv1d.weight", LayerRole::SsmConv1d),
    ("ssm_alpha.weight", LayerRole::SsmAlpha),
    ("ssm_beta.weight", LayerRole::SsmBeta),
    ("ssm_a", LayerRole::SsmA),
    ("ssm_dt.bias", LayerRole::SsmDtBias),
    ("ssm_norm.weight", LayerRole::SsmNorm),
    ("attn_q.weight", LayerRole::AttnQ),
    ("attn_k.weight", LayerRole::AttnK),
    ("attn_v.weight", LayerRole::AttnV),
    ("attn_output.weight", LayerRole::AttnOutput),
    ("attn_q_norm.weight", LayerRole::AttnQNorm),
    ("attn_k_norm.weight", LayerRole::AttnKNorm),
    ("indexer.q_proj.weight", LayerRole::IndexerQProj),
    ("indexer.k_proj.weight", LayerRole::IndexerKProj),
    ("indexer.q_norm.weight", LayerRole::IndexerQNorm),
    ("indexer.k_norm.weight", LayerRole::IndexerKNorm),
    ("ple_conv1d.weight", LayerRole::PleConv1d),
    ("ple_key.weight", LayerRole::PleKey),
    ("ple_norm_conv.weight", LayerRole::PleNormConv),
    ("ple_norm_key.weight", LayerRole::PleNormKey),
    ("ple_norm_query.weight", LayerRole::PleNormQuery),
    ("ple_value.weight", LayerRole::PleValue),
];

fn role(name: &str) -> TensorRole {
    if let Some(&(_, global)) = GLOBAL_ROLES.iter().find(|(known, _)| *known == name) {
        return TensorRole::Global(global);
    }
    let remainder = name.strip_prefix("blk.").unwrap();
    let (layer, name) = remainder.split_once('.').unwrap();
    let Some(&(_, role)) = LAYER_ROLES.iter().find(|(known, _)| *known == name) else {
        panic!("unexpected independent fixture role");
    };
    TensorRole::Layer { layer: layer.parse().unwrap(), role }
}

/// The two synthetic shard owners: every packed format as a rank-2 row, an expert bank, a large row and a PLE table.
fn miniature_fixtures() -> (TinyOwner, TinyOwner) {
    let mut rows = fixtures::FORMATS
        .iter()
        .map(|&(kind, _, _)| (format!("fixture.kind{kind}"), kind, vec![256, 3]))
        .collect::<Vec<_>>();
    rows.push(("fixture.expert".to_owned(), 14, vec![256, 3, 2]));
    rows.push(("fixture.large".to_owned(), 0, vec![32768, 3]));
    let first = TinyOwner::new(0, &rows, fixtures::metadata());
    let second = TinyOwner::new(1, &[("fixture.ple".to_owned(), 20, vec![160, 5])], BTreeMap::new());
    (first, second)
}

fn assert_owners_index_the_fixture_tensors(owners: &[VerifiedGgufFile; 2], fixtures: [&TinyOwner; 2]) {
    for (owner, fixture) in owners.iter().zip(fixtures) {
        for (actual, expected) in owner.index().tensors.iter().zip(&fixture.tensors) {
            assert_eq!(actual.dimensions, expected.dimensions);
            assert_eq!((actual.kind, actual.offset, actual.bytes), (expected.kind, expected.offset, expected.bytes));
        }
    }
}

fn miniature_roles(owners: &[VerifiedGgufFile; 2]) -> BTreeMap<TensorRole, ResolvedTensor> {
    let mut roles = BTreeMap::new();
    for (i, &(kind, _, _)) in fixtures::FORMATS.iter().enumerate() {
        let role = TensorRole::Layer { layer: i as u8, role: LayerRole::FfnUpShared };
        roles.insert(role, resolved(&owners[0], 0, i));
        assert_eq!(owners[0].index().tensors[i].kind, kind);
    }
    roles.insert(TensorRole::Layer { layer: 0, role: LayerRole::FfnUpExperts }, resolved(&owners[0], 0, 13));
    roles.insert(TensorRole::Global(GlobalRole::Output), resolved(&owners[0], 0, 14));
    roles.insert(TensorRole::Global(GlobalRole::PerLayerTokenEmbedding), resolved(&owners[1], 1, 0));
    roles
}

fn miniature() -> (Qwen4ExpArtifact, [TinyOwner; 2]) {
    let metadata = snapshots();
    let topology = topology(&metadata[0]).unwrap();
    let (first, second) = miniature_fixtures();
    let owners = [first.open(), second.open()];
    assert_owners_index_the_fixture_tensors(&owners, [&first, &second]);
    let roles = miniature_roles(&owners);
    (
        Qwen4ExpArtifact {
            shards: owners,
            topology,
            tokenizer: metadata.into_iter().next().unwrap().tokenizer.unwrap(),
            roles,
            resident_experts: None,
            expert_override: None,
            expert_form: None,
        },
        [first, second],
    )
}
fn resolved(owner: &VerifiedGgufFile, shard: u8, number: usize) -> ResolvedTensor {
    let index = owner.index();
    let t = &index.tensors[number];
    ResolvedTensor {
        shard,
        tensor_number: number,
        name: t.name.clone(),
        kind: t.kind,
        dimensions: t.dimensions.clone(),
        absolute_start: index.summary.data_start + t.offset,
        byte_length: t.bytes,
        file_size: index.summary.file_size,
    }
}

fn split_probe_owner(shard: u64, tensor_count: usize, placeholder_key: bool) -> TinyOwner {
    let rows = (0..tensor_count).map(|number| (format!("fixture.tensor.{number}"), 0, vec![1])).collect::<Vec<_>>();
    let mut metadata = BTreeMap::from([("general.architecture".to_owned(), Meta::Text("not-qwen4exp".to_owned()))]);
    if placeholder_key {
        // Same byte length as split.no; changed to that key only after open.
        metadata.insert("zzzzzzzz".to_owned(), Meta::U16(7));
    }
    TinyOwner::new(shard, &rows, metadata)
}

fn bind_after_identity_error(owners: [VerifiedGgufFile; 2]) -> BindingError {
    match Qwen4ExpArtifact::bind_after_identity(owners) {
        Ok(_) => panic!("unexpectedly admitted split-probe owners"),
        Err(error) => error,
    }
}

// Literal little-endian encodings of [1, -2, +0, -0]. No product conversion
// generates the expected bytes; the verified owners contain these exact inputs.
const RANK1_VECTOR_BYTES: [(u32, &[u8]); 3] = [
    (0, &[0, 0, 128, 63, 0, 0, 0, 192, 0, 0, 0, 0, 0, 0, 0, 128]),
    (1, &[0, 60, 0, 192, 0, 0, 0, 128]),
    (30, &[128, 63, 0, 192, 0, 0, 0, 128]),
];
const RANK1_ROLE: TensorRole = TensorRole::Global(GlobalRole::OutputHcNorm);

fn rank1_vector_owner(kind: u32, expected: &[u8]) -> (Qwen4ExpArtifact, [TinyOwner; 2]) {
    let mut first = TinyOwner::new(0, &[("fixture.vector".to_owned(), kind, vec![4])], BTreeMap::new());
    assert_eq!(first.payloads[0].len(), expected.len());
    let payload_start = first.bytes.len() - expected.len();
    first.bytes[payload_start..].copy_from_slice(expected);
    first.payloads[0].copy_from_slice(expected);
    std::fs::write(&first.path, &first.bytes).unwrap();
    let second = TinyOwner::new(1, &[("fixture.unused".to_owned(), 0, vec![1])], BTreeMap::new());
    let owners = [first.open(), second.open()];
    assert_eq!(owners[0].index().tensors[0].dimensions, [4]);
    let roles = BTreeMap::from([(RANK1_ROLE, resolved(&owners[0], 0, 0))]);
    let metadata = snapshots();
    (
        Qwen4ExpArtifact {
            shards: owners,
            topology: topology(&metadata[0]).unwrap(),
            tokenizer: metadata.into_iter().next().unwrap().tokenizer.unwrap(),
            roles,
            resident_experts: None,
            expert_override: None,
            expert_form: None,
        },
        [first, second],
    )
}

mod large_rows_chunk_by_stream;
mod production_identity_bytes_match;
mod sec_uc143_inventory_missing_extra;
