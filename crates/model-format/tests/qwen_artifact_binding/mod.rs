//! Independent SDET143 component oracles. [SEC][UC-143] adversarial cases.
//! Logical extents are not opened real model files; miniature owners never pass pins.
use super::*;
mod fixtures;
use fixtures::{Meta, TinyOwner};
#[path = "../qwen_rows_sdet/mod.rs"]
mod qwen_rows_sdet;

#[test]
fn production_identity_bytes_match_the_canonical_verified_shard_digests() {
    // Literal identities from STRA-143 Speck v4 and independently verified
    // source shards; this is not a fixture pin or an artifact admission bypass.
    let expected = [
        (
            54_817_524_224,
            "4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3",
        ),
        (
            28_800_138_432,
            "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113",
        ),
    ];
    for ((actual_size, digest), (expected_size, expected_hex)) in
        PINNED_IDENTITIES.iter().zip(expected)
    {
        let actual_hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(*actual_size, expected_size);
        assert_eq!(actual_hex, expected_hex);
    }
}

#[test]
fn legacy_profile_check_ignores_well_formed_unrelated_tokenizer_value_types() {
    for field in ["tokenizer.ggml.tokens", "tokenizer.ggml.bos_token_id"] {
        let mut metadata = fixtures::metadata();
        metadata.insert(
            field.to_owned(),
            Meta::Text("synthetic unrelated field".to_owned()),
        );
        let fixture = TinyOwner::new(0, &[("fixture.profile".to_owned(), 0, vec![1])], metadata);
        crate::gguf::check_flash_next_profile(&fixture.path).unwrap();
        assert!(
            crate::gguf::tokenizer_metadata(&fixture.path).is_err(),
            "tokenizer reader must reject {field}"
        );
    }
}

fn snapshots() -> [MetadataSnapshot; 2] {
    let values = fixtures::metadata()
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
        .collect();
    let tokenizer = TokenizerMetadata {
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
    };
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
        LogicalShardView {
            index: &indexes[0],
            metadata: metadata[0].clone(),
        },
        LogicalShardView {
            index: &indexes[1],
            metadata: metadata[1].clone(),
        },
    ])
}
fn failure(indexes: &[TensorIndex; 2], metadata: &[MetadataSnapshot; 2]) -> BindingError {
    match validate(indexes, metadata) {
        Ok(_) => panic!("invalid logical binding published"),
        Err(error) => error,
    }
}
fn role(name: &str) -> TensorRole {
    let global = match name {
        "token_embd.weight" => Some(GlobalRole::TokenEmbedding),
        "output.weight" => Some(GlobalRole::Output),
        "output_hc_down.weight" => Some(GlobalRole::OutputHcDown),
        "output_hc_norm.weight" => Some(GlobalRole::OutputHcNorm),
        "output_hc_up.weight" => Some(GlobalRole::OutputHcUp),
        "per_layer_token_embd.weight" => Some(GlobalRole::PerLayerTokenEmbedding),
        _ => None,
    };
    if let Some(global) = global {
        return TensorRole::Global(global);
    }
    let remainder = name.strip_prefix("blk.").unwrap();
    let (layer, name) = remainder.split_once('.').unwrap();
    let role = match name {
        "hc_attn_down.weight" => LayerRole::HcAttnDown,
        "hc_attn_up.weight" => LayerRole::HcAttnUp,
        "hc_attn_inject.weight" => LayerRole::HcAttnInject,
        "hc_attn_norm.weight" => LayerRole::HcAttnNorm,
        "hc_ffn_down.weight" => LayerRole::HcFfnDown,
        "hc_ffn_up.weight" => LayerRole::HcFfnUp,
        "hc_ffn_inject.weight" => LayerRole::HcFfnInject,
        "hc_ffn_norm.weight" => LayerRole::HcFfnNorm,
        "ffn_gate_inp.weight" => LayerRole::FfnGateInp,
        "ffn_gate_inp_shexp.weight" => LayerRole::FfnGateInpShared,
        "ffn_gate_shexp.weight" => LayerRole::FfnGateShared,
        "ffn_up_shexp.weight" => LayerRole::FfnUpShared,
        "ffn_down_shexp.weight" => LayerRole::FfnDownShared,
        "ffn_gate_exps.weight" => LayerRole::FfnGateExperts,
        "ffn_up_exps.weight" => LayerRole::FfnUpExperts,
        "ffn_down_exps.weight" => LayerRole::FfnDownExperts,
        "attn_qkv.weight" => LayerRole::AttnQkv,
        "attn_gate.weight" => LayerRole::AttnGate,
        "ssm_out.weight" => LayerRole::SsmOut,
        "ssm_conv1d.weight" => LayerRole::SsmConv1d,
        "ssm_alpha.weight" => LayerRole::SsmAlpha,
        "ssm_beta.weight" => LayerRole::SsmBeta,
        "ssm_a" => LayerRole::SsmA,
        "ssm_dt.bias" => LayerRole::SsmDtBias,
        "ssm_norm.weight" => LayerRole::SsmNorm,
        "attn_q.weight" => LayerRole::AttnQ,
        "attn_k.weight" => LayerRole::AttnK,
        "attn_v.weight" => LayerRole::AttnV,
        "attn_output.weight" => LayerRole::AttnOutput,
        "attn_q_norm.weight" => LayerRole::AttnQNorm,
        "attn_k_norm.weight" => LayerRole::AttnKNorm,
        "indexer.q_proj.weight" => LayerRole::IndexerQProj,
        "indexer.k_proj.weight" => LayerRole::IndexerKProj,
        "indexer.q_norm.weight" => LayerRole::IndexerQNorm,
        "indexer.k_norm.weight" => LayerRole::IndexerKNorm,
        "ple_conv1d.weight" => LayerRole::PleConv1d,
        "ple_key.weight" => LayerRole::PleKey,
        "ple_norm_conv.weight" => LayerRole::PleNormConv,
        "ple_norm_key.weight" => LayerRole::PleNormKey,
        "ple_norm_query.weight" => LayerRole::PleNormQuery,
        "ple_value.weight" => LayerRole::PleValue,
        _ => panic!("unexpected independent fixture role"),
    };
    TensorRole::Layer {
        layer: layer.parse().unwrap(),
        role,
    }
}

#[test]
fn complete_1224_logical_manifest_matches_all_roles_locations_and_13_formats() {
    let indexes = fixtures::logical_indexes();
    let metadata = snapshots();
    let actual = validate(&indexes, &metadata).unwrap();
    assert_eq!(actual.roles.len(), 1224);
    let mut kinds = BTreeSet::new();
    for (shard, index) in indexes.iter().enumerate() {
        for (number, expected) in index.tensors.iter().enumerate() {
            let found = &actual.roles[&role(&expected.name)];
            assert_eq!(
                (found.shard(), found.tensor_number()),
                (shard as u8, number)
            );
            assert_eq!(found.name(), expected.name);
            assert_eq!(found.dimensions(), expected.dimensions);
            assert_eq!(found.kind(), expected.kind);
            assert_eq!(
                found.byte_length(),
                fixtures::byte_len(expected.kind, &expected.dimensions)
            );
            assert_eq!(
                found.absolute_start(),
                index.summary.data_start + expected.offset
            );
            kinds.insert(found.kind());
        }
    }
    assert_eq!(kinds, fixtures::FORMATS.iter().map(|x| x.0).collect());
    for layer in 0..48 {
        let qsa = TensorRole::Layer {
            layer,
            role: LayerRole::AttnQ,
        };
        let gdn = TensorRole::Layer {
            layer,
            role: LayerRole::AttnQkv,
        };
        assert_eq!(actual.roles.contains_key(&qsa), layer % 4 == 3);
        assert_eq!(actual.roles.contains_key(&gdn), layer % 4 != 3);
    }
    assert_eq!(
        actual.tokenizer.special_ids["tokenizer.ggml.eos_token_id"],
        248046
    );
    assert_eq!(actual.topology.ple_eos_token_id, 248044);
    assert_eq!(actual.tokenizer.tokens.len(), 248320);
    println!(
        "complete logical manifest:1224 roles,13 formats,36GDN/12QSA; no real pinned-bind claim"
    );
}

#[test]
fn typed_topology_retains_all_frozen_scalar_and_array_values() {
    let indexes = fixtures::logical_indexes();
    let metadata = snapshots();
    let actual = validate(&indexes, &metadata).unwrap();
    let t = &actual.topology;
    assert_eq!(t.architecture, "qwen4exp");
    assert_eq!(t.context_length(), 262144);
    assert_eq!(
        [
            t.block_count,
            t.embedding_length,
            t.full_attention_interval,
            t.expert_count,
            t.expert_used_count,
            t.expert_feed_forward_length,
            t.expert_shared_feed_forward_length
        ],
        [48, 2560, 4, 512, 10, 640, 640]
    );
    assert_eq!(
        [
            t.attention_head_count,
            t.attention_head_count_kv,
            t.attention_key_length,
            t.attention_value_length,
            t.hc_count,
            t.hc_low_rank
        ],
        [24, 2, 256, 256, 4, 320]
    );
    assert_eq!(
        [
            t.rope_dimension_count,
            t.indexer_head_count,
            t.indexer_key_length,
            t.indexer_top_k,
            t.ssm_conv_kernel,
            t.ssm_state_size,
            t.ssm_group_count,
            t.ssm_time_step_rank,
            t.ssm_inner_size,
            t.per_layer_embedding_length
        ],
        [64, 4, 128, 2048, 4, 128, 16, 48, 6144, 160]
    );
    assert_eq!(
        [
            t.ple_ngram_size,
            t.ple_heads_per_ngram,
            t.ple_conv_kernel,
            t.ple_eos_token_id,
            t.ple_image_token_id
        ],
        [3, 8, 4, 248044, 248056]
    );
    assert_eq!(t.compression_ratios, [0, 0, 0, 4].repeat(12));
    assert_eq!(t.rope_dimension_sections, [11, 11, 10, 0]);
    assert_eq!(t.ple_layers, [1]);
    assert_eq!(t.rope_frequency_base, 10_000_000.);
    assert_eq!(t.rms_epsilon, f64::from(0.000001f32));
    for (key, actual) in [
        ("ple.head_offsets", &t.ple_head_offsets),
        ("ple.head_vocab_sizes", &t.ple_head_vocab_sizes),
        ("ple.layer_multipliers", &t.ple_layer_multipliers),
    ] {
        let Meta::U64s(expected) = fixtures::metadata()
            .remove(&format!("qwen4exp.{key}"))
            .unwrap()
        else {
            panic!()
        };
        assert_eq!(actual, &expected);
    }
}

#[test]
fn sec_uc143_every_profile_field_missing_or_mismatched_fails_before_publication() {
    // [SEC][UC-143] field omission/type confusion/fixed-value mismatch.
    let indexes = fixtures::logical_indexes();
    let mut metadata = snapshots();
    let keys = metadata[0].values.keys().cloned().collect::<Vec<_>>();
    for key in keys {
        let original = metadata[0].values.remove(&key).unwrap();
        assert!(
            matches!(failure(&indexes, &metadata), BindingError::Metadata(_)),
            "missing {key}"
        );
        metadata[0].values.insert(
            key.clone(),
            MetadataValue::Text("malicious type confusion".to_owned()),
        );
        assert!(
            matches!(failure(&indexes, &metadata), BindingError::Metadata(_)),
            "type {key}"
        );
        let changed = match &original {
            MetadataValue::Unsigned(v) => MetadataValue::Unsigned(v + 1),
            MetadataValue::Float(_) => MetadataValue::Float(f64::NAN),
            MetadataValue::UnsignedArray(v) => {
                let mut v = v.clone();
                v[0] += 1;
                MetadataValue::UnsignedArray(v)
            }
            _ => panic!(),
        };
        metadata[0].values.insert(key.clone(), changed);
        assert!(
            matches!(failure(&indexes, &metadata), BindingError::Metadata(_)),
            "value {key}"
        );
        metadata[0].values.insert(key, original);
    }
}

#[test]
fn sec_uc143_split_topology_tokenizer_role_error_precedence_and_safe_messages() {
    // [SEC][UC-143] multiple faults must expose deterministic first category.
    let mut indexes = fixtures::logical_indexes();
    let mut metadata = snapshots();
    indexes[0].summary.split_no = Some(1);
    metadata[0].values.clear();
    indexes[0].tensors[0].name = "../../secret\0payload".to_owned();
    assert!(matches!(
        failure(&indexes, &metadata),
        BindingError::Split("split.no")
    ));
    indexes[0].summary.split_no = Some(0);
    assert!(matches!(
        failure(&indexes, &metadata),
        BindingError::Metadata(_)
    ));
    metadata = snapshots();
    metadata[0]
        .tokenizer
        .as_mut()
        .unwrap()
        .special_ids
        .insert("tokenizer.ggml.eos_token_id".to_owned(), 248044);
    assert!(matches!(
        failure(&indexes, &metadata),
        BindingError::Tokenizer(_)
    ));
    metadata = snapshots();
    let error = failure(&indexes, &metadata);
    assert!(matches!(error, BindingError::Role(_)));
    assert!(!error.to_string().contains("secret"));
    assert!(!error.to_string().contains("payload"));
    assert!(!error.to_string().contains("../"));
}

#[test]
fn sec_uc143_split_identity_and_tokenizer_special_ids_reject_independently() {
    // [SEC][UC-143] both owners and separate PLE/tokenizer EOS contracts.
    for shard in 0..2 {
        for field in 0..5 {
            let mut indexes = fixtures::logical_indexes();
            let mut metadata = snapshots();
            match field {
                0 => metadata[shard].split_no = Some(9),
                1 => indexes[shard].summary.split_count = Some(3),
                2 => metadata[shard].split_tensors_count = Some(1225),
                3 => {
                    indexes[shard].tensors.pop();
                }
                _ => metadata[shard].architecture = Some("other".to_owned()),
            };
            assert!(matches!(
                failure(&indexes, &metadata),
                BindingError::Split(_) | BindingError::Metadata(_)
            ));
        }
    }
    let indexes = fixtures::logical_indexes();
    let mut metadata = snapshots();
    for key in ["bos", "padding", "eos"] {
        let key = format!("tokenizer.ggml.{key}_token_id");
        let token = metadata[0].tokenizer.as_mut().unwrap();
        let previous = token.special_ids.insert(key.clone(), 1).unwrap();
        assert!(matches!(
            failure(&indexes, &metadata),
            BindingError::Tokenizer(_)
        ));
        metadata[0]
            .tokenizer
            .as_mut()
            .unwrap()
            .special_ids
            .insert(key, previous);
    }
    metadata[0].tokenizer = None;
    assert!(matches!(
        failure(&indexes, &metadata),
        BindingError::Tokenizer(_)
    ));
}

#[test]
fn sec_uc143_inventory_missing_extra_duplicate_wrong_family_shard_shape_kind_and_range() {
    // [SEC][UC-143] adversarial closed inventory with zero published partial object.
    let metadata = snapshots();
    for case in 0..10 {
        let mut indexes = fixtures::logical_indexes();
        match case {
            0 => indexes[0].tensors[0].name = "unregistered.weight".to_owned(),
            1 => indexes[1].tensors[0].name = indexes[0].tensors[0].name.clone(),
            2 => {
                let t = indexes[0]
                    .tensors
                    .iter_mut()
                    .find(|t| t.name == "blk.0.attn_qkv.weight")
                    .unwrap();
                t.name = "blk.0.attn_q.weight".to_owned();
            }
            3 => {
                let a = indexes[0].tensors[0].name.clone();
                indexes[0].tensors[0].name = "per_layer_token_embd.weight".to_owned();
                indexes[1].tensors[0].name = a;
            }
            4 => indexes[0].tensors[0].dimensions[1] += 1,
            5 => indexes[0].tensors[0].kind = 24,
            6 => {
                indexes[0]
                    .tensors
                    .iter_mut()
                    .find(|t| t.name == "blk.0.ffn_gate_inp.weight")
                    .unwrap()
                    .kind = 0
            }
            7 => indexes[0].tensors[0].bytes -= 1,
            8 => indexes[0].tensors[0].offset = u64::MAX,
            _ => indexes[0].summary.file_size = 4097,
        };
        let error = failure(&indexes, &metadata);
        assert!(
            match case {
                0..=3 => matches!(error, BindingError::Role(_)),
                4..=7 => matches!(error, BindingError::Geometry(_)),
                _ => matches!(error, BindingError::Range(_)),
            },
            "case {case}: {error}"
        );
    }
}

fn miniature() -> (Qwen4ExpArtifact, [TinyOwner; 2]) {
    let metadata = snapshots();
    let topology = topology(&metadata[0]).unwrap();
    let mut rows = fixtures::FORMATS
        .iter()
        .map(|&(kind, _, _)| (format!("fixture.kind{kind}"), kind, vec![256, 3]))
        .collect::<Vec<_>>();
    rows.push(("fixture.expert".to_owned(), 14, vec![256, 3, 2]));
    rows.push(("fixture.large".to_owned(), 0, vec![32768, 3]));
    let first = TinyOwner::new(0, &rows, fixtures::metadata());
    let second = TinyOwner::new(
        1,
        &[("fixture.ple".to_owned(), 20, vec![160, 5])],
        BTreeMap::new(),
    );
    let owners = [first.open(), second.open()];
    for (owner, fixture) in owners.iter().zip([&first, &second]) {
        for (actual, expected) in owner.index().tensors.iter().zip(&fixture.tensors) {
            assert_eq!(actual.dimensions, expected.dimensions);
            assert_eq!(
                (actual.kind, actual.offset, actual.bytes),
                (expected.kind, expected.offset, expected.bytes)
            );
        }
    }
    let mut roles = BTreeMap::new();
    for (i, &(kind, _, _)) in fixtures::FORMATS.iter().enumerate() {
        let role = TensorRole::Layer {
            layer: i as u8,
            role: LayerRole::FfnUpShared,
        };
        roles.insert(role, resolved(&owners[0], 0, i));
        assert_eq!(owners[0].index().tensors[i].kind, kind);
    }
    roles.insert(
        TensorRole::Layer {
            layer: 0,
            role: LayerRole::FfnUpExperts,
        },
        resolved(&owners[0], 0, 13),
    );
    roles.insert(
        TensorRole::Global(GlobalRole::Output),
        resolved(&owners[0], 0, 14),
    );
    roles.insert(
        TensorRole::Global(GlobalRole::PerLayerTokenEmbedding),
        resolved(&owners[1], 1, 0),
    );
    (
        Qwen4ExpArtifact {
            shards: owners,
            topology,
            tokenizer: metadata.into_iter().next().unwrap().tokenizer.unwrap(),
            roles,
            resident_experts: None,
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

#[test]
fn actual_public_bind_rejects_minis_at_identity_before_split_or_metadata() {
    let a = TinyOwner::new(
        1,
        &[("fixture.pin".to_owned(), 0, vec![1])],
        BTreeMap::new(),
    );
    let b = TinyOwner::new(
        0,
        &[("fixture.pin".to_owned(), 0, vec![1])],
        BTreeMap::new(),
    );
    let error = match Qwen4ExpArtifact::bind(a.open(), b.open()) {
        Ok(_) => panic!("public pins bypassed"),
        Err(error) => error,
    };
    assert!(matches!(error, BindingError::Identity(0)));
    assert_eq!(error.to_string(), "artifact identity rejected for shard 0");
}

fn split_probe_owner(shard: u64, tensor_count: usize, placeholder_key: bool) -> TinyOwner {
    let rows = (0..tensor_count)
        .map(|number| (format!("fixture.tensor.{number}"), 0, vec![1]))
        .collect::<Vec<_>>();
    let mut metadata = BTreeMap::from([(
        "general.architecture".to_owned(),
        Meta::Text("not-qwen4exp".to_owned()),
    )]);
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

#[test]
fn sec_uc143_production_orchestrator_rejects_fresh_split_faults_before_profile() {
    // The opened index is valid first. Same-size in-place edits are controlled
    // fixture fault injection so split_snapshot observes data different from
    // the retained index summary; this is not an immutability guarantee.
    for shard in 0..2 {
        for (field, expected_error) in [
            ("split.no", "split.no"),
            ("split.count", "split.count"),
            ("split.tensors.count", "split.tensors.count"),
        ] {
            for missing in [false, true] {
                let first = split_probe_owner(0, 1223, false);
                let second = split_probe_owner(1, 1, false);
                let owners = [first.open(), second.open()];
                let fixtures = [&first, &second];
                let before = std::fs::metadata(&fixtures[shard].path).unwrap().len();
                if missing {
                    fixtures[shard]
                        .replace_metadata_key_after_open(field, &"x".repeat(field.len()));
                } else {
                    match field {
                        "split.no" => {
                            fixtures[shard].set_metadata_u16_after_open(field, (1 - shard) as u16)
                        }
                        "split.count" => fixtures[shard].set_metadata_u16_after_open(field, 3),
                        "split.tensors.count" => {
                            fixtures[shard].set_metadata_i32_after_open(field, 1225)
                        }
                        _ => unreachable!(),
                    }
                }
                assert_eq!(
                    std::fs::metadata(&fixtures[shard].path).unwrap().len(),
                    before
                );
                // The open-time index still reports the original valid split.
                assert_eq!(owners[shard].index().summary.split_no, Some(shard as u64));
                let error = bind_after_identity_error(owners);
                assert!(
                    matches!(error, BindingError::Split(actual) if actual == expected_error),
                    "shard {shard}, field {field}, missing={missing}: {error}"
                );
            }
        }
    }
}

#[test]
fn sec_uc143_production_orchestrator_preserves_index_precedence_and_valid_continuation() {
    // A later fresh-metadata defect must not mask the earlier indexed count
    // gate, on either shard.
    for (counts, invalid_shard) in [((1222, 1), 0usize), ((1223, 2), 1usize)] {
        let first = split_probe_owner(0, counts.0, false);
        let second = split_probe_owner(1, counts.1, false);
        let owners = [first.open(), second.open()];
        let fixtures = [&first, &second];
        fixtures[invalid_shard].set_metadata_u16_after_open("split.count", 3);
        let error = bind_after_identity_error(owners);
        assert!(matches!(error, BindingError::Split("indexed_tensor_count")));
    }

    // Valid fresh split metadata proceeds past split admission to the selected
    // later profile failure, rather than being rejected by the split phase.
    let first = split_probe_owner(0, 1223, false);
    let second = split_probe_owner(1, 1, false);
    let error = bind_after_identity_error([first.open(), second.open()]);
    assert!(matches!(
        error,
        BindingError::Metadata("general.architecture")
    ));
}

#[test]
fn sec_uc143_production_orchestrator_rejects_duplicate_split_key_after_open() {
    let first = split_probe_owner(0, 1223, true);
    let second = split_probe_owner(1, 1, false);
    let owners = [first.open(), second.open()];
    let before = std::fs::metadata(&first.path).unwrap().len();
    first.replace_metadata_key_after_open("zzzzzzzz", "split.no");
    assert_eq!(std::fs::metadata(&first.path).unwrap().len(), before);

    let error = bind_after_identity_error(owners);
    assert_eq!(error.to_string(), "GGUF stream I/O failed");
    match error {
        BindingError::Io(source) => assert!(
            source
                .to_string()
                .contains("duplicate GGUF metadata key: split.no")
        ),
        _ => panic!("duplicate split key did not fail in the parser stage"),
    }
}

#[test]
fn sec_uc143_both_replaced_paths_preserve_owned_metadata_and_rank2_rank3_ple_bytes() {
    // [SEC][UC-143] reopen/substitution attack on BOTH original filenames.
    let (mut artifact, fixtures) = miniature();
    for fixture in &fixtures {
        fixture.replace_path();
    }
    let snapshot = artifact.shards[0].metadata_snapshot().unwrap();
    assert_eq!(snapshot.architecture.as_deref(), Some("qwen4exp"));
    assert_eq!(
        snapshot.tokenizer.unwrap().tokens[248046],
        "synthetic_248046"
    );
    let secondary = artifact.shards[1].metadata_snapshot().unwrap();
    assert!(secondary.architecture.is_none());
    assert!(secondary.tokenizer.is_none());
    assert_eq!(secondary.split_no, Some(1));
    for (number, &(kind, _, _)) in fixtures::FORMATS.iter().enumerate() {
        for row in [0, 2] {
            let mut actual = Vec::new();
            artifact
                .stream_row(
                    TensorRole::Layer {
                        layer: number as u8,
                        role: LayerRole::FfnUpShared,
                    },
                    row,
                    |chunk| {
                        assert!(chunk.len() <= 65536);
                        actual.extend_from_slice(chunk);
                        Ok(())
                    },
                )
                .unwrap();
            let width = fixtures::byte_len(kind, &[256]);
            assert_eq!(
                actual,
                &fixtures[0].payloads[number][(row * width) as usize..((row + 1) * width) as usize]
            );
        }
    }
    for expert in 0..2 {
        for row in 0..3 {
            let mut actual = Vec::new();
            artifact
                .stream_expert_row(
                    TensorRole::Layer {
                        layer: 0,
                        role: LayerRole::FfnUpExperts,
                    },
                    expert,
                    row,
                    |chunk| {
                        actual.extend_from_slice(chunk);
                        Ok(())
                    },
                )
                .unwrap();
            let start = ((expert * 3 + row) * 210) as usize;
            assert_eq!(actual, fixtures[0].payloads[13][start..start + 210]);
        }
    }
    for row in [0, 4] {
        let mut actual = Vec::new();
        artifact
            .stream_row(
                TensorRole::Global(GlobalRole::PerLayerTokenEmbedding),
                row,
                |chunk| {
                    actual.extend_from_slice(chunk);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(
            actual,
            fixtures[1].payloads[0][row as usize * 90..(row as usize + 1) * 90]
        );
    }
}

#[test]
fn large_rows_chunk_by_stream_buffer_abort_immediately_then_recover_exact_cursor() {
    let (mut artifact, fixtures) = miniature();
    let role = TensorRole::Global(GlobalRole::Output);
    let mut sizes = Vec::new();
    let mut actual = Vec::new();
    // Production buffers 16 MiB, so a 128 KiB row arrives as one chunk.
    artifact
        .stream_row(role, 1, |chunk| {
            sizes.push(chunk.len());
            actual.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    assert_eq!(sizes, [131072]);
    assert_eq!(actual, fixtures[0].payloads[14][131072..262144]);
    // Shrink the stream buffer to 64 KiB so each row spans two chunks.
    sizes.clear();
    actual.clear();
    crate::gguf::with_test_stream_buffer(65536, || {
        artifact
            .stream_row(role, 1, |chunk| {
                sizes.push(chunk.len());
                actual.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
    });
    assert_eq!(sizes, [65536, 65536]);
    assert_eq!(actual, fixtures[0].payloads[14][131072..262144]);
    let mut callbacks = 0;
    let error = crate::gguf::with_test_stream_buffer(65536, || {
        artifact
            .stream_row(role, 0, |chunk| {
                callbacks += 1;
                assert_eq!(chunk, &fixtures[0].payloads[14][..65536]);
                Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "synthetic callback abort",
                ))
            })
            .unwrap_err()
    });
    assert_eq!(callbacks, 1);
    assert!(matches!(error, BindingError::Io(_)));
    assert_eq!(
        error.source().unwrap().to_string(),
        "synthetic callback abort"
    );
    let mut recovered = Vec::new();
    artifact
        .stream_row(role, 2, |chunk| {
            recovered.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    assert_eq!(recovered, fixtures[0].payloads[14][262144..393216]);
}

#[test]
fn sec_uc143_invalid_role_rank_row_expert_and_file_size_fail_before_callback() {
    // [SEC][UC-143] malicious rank/index/size cannot deliver partial bytes.
    let (mut artifact, fixtures) = miniature();
    let plain = TensorRole::Global(GlobalRole::Output);
    let expert = TensorRole::Layer {
        layer: 0,
        role: LayerRole::FfnUpExperts,
    };
    let mut calls = 0;
    assert!(
        artifact
            .stream_row(plain, 3, |_| {
                calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert!(
        artifact
            .stream_row(expert, 0, |_| {
                calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert!(
        artifact
            .stream_expert_row(plain, 0, 0, |_| {
                calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert!(
        artifact
            .stream_expert_row(expert, 2, 0, |_| {
                calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert!(
        artifact
            .stream_expert_row(expert, 0, u64::MAX, |_| {
                calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert!(
        artifact
            .stream_row(
                TensorRole::Layer {
                    layer: 48,
                    role: LayerRole::SsmA
                },
                0,
                |_| {
                    calls += 1;
                    Ok(())
                }
            )
            .is_err()
    );
    assert_eq!(calls, 0);
    std::fs::OpenOptions::new()
        .write(true)
        .open(&fixtures[0].path)
        .unwrap()
        .set_len(32)
        .unwrap();
    assert!(
        artifact
            .stream_row(plain, 0, |_| {
                calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert_eq!(calls, 0);
}

#[test]
fn sec_uc143_checked_row_planner_refuses_alignment_product_tensor_and_file_overflow() {
    // [SEC][UC-143] pure corrupted descriptor probes never require huge files.
    let (artifact, _fixtures) = miniature();
    let base = artifact.roles[&TensorRole::Global(GlobalRole::Output)].clone();
    for case in 0..11 {
        let mut tensor = base.clone();
        match case {
            0 => tensor.kind = u32::MAX,
            1 => {
                tensor.kind = 14;
                tensor.dimensions[0] = 255;
            }
            2 => tensor.dimensions[0] = 0,
            3 => {
                tensor.dimensions[0] = u64::MAX;
                tensor.dimensions[1] = 2;
            }
            4 => tensor.absolute_start = u64::MAX,
            5 => tensor.byte_length = 1,
            6 => tensor.file_size = 1,
            7 => tensor.dimensions = vec![32768],
            8 => tensor.byte_length -= 1,
            9 => tensor.dimensions[1] = u64::MAX,
            _ => tensor.byte_length += 1,
        };
        assert!(
            plan_row(&tensor, 0, None).is_err(),
            "malformed descriptor case{case}"
        );
    }
    let mut tensor = base;
    tensor.dimensions = vec![256, u64::MAX, 2];
    tensor.kind = 14;
    tensor.byte_length = u64::MAX;
    assert!(plan_row(&tensor, 0, Some(1)).is_err());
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
    let mut first = TinyOwner::new(
        0,
        &[("fixture.vector".to_owned(), kind, vec![4])],
        BTreeMap::new(),
    );
    assert_eq!(first.payloads[0].len(), expected.len());
    let payload_start = first.bytes.len() - expected.len();
    first.bytes[payload_start..].copy_from_slice(expected);
    first.payloads[0].copy_from_slice(expected);
    std::fs::write(&first.path, &first.bytes).unwrap();
    let second = TinyOwner::new(
        1,
        &[("fixture.unused".to_owned(), 0, vec![1])],
        BTreeMap::new(),
    );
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
        },
        [first, second],
    )
}

#[test]
fn sec_uc143_rank1_float_vectors_stream_literal_bytes_from_retained_fd() {
    // [SEC][UC-143] replacement filenames cannot substitute verified vectors.
    for (kind, expected) in RANK1_VECTOR_BYTES {
        let (mut artifact, fixtures) = rank1_vector_owner(kind, expected);
        fixtures[0].replace_path();
        let mut actual = Vec::new();
        let mut callbacks = 0;
        artifact
            .stream_row(RANK1_ROLE, 0, |chunk| {
                callbacks += 1;
                actual.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(callbacks, 1);
        assert_eq!(actual, expected, "rank1 kind {kind}");
    }
}

#[test]
fn sec_uc143_rank1_float_vectors_refuse_row_and_expert_before_callback() {
    // [SEC][UC-143] a vector is exactly one row and has no expert axis.
    for (kind, expected) in RANK1_VECTOR_BYTES {
        let (mut artifact, _fixtures) = rank1_vector_owner(kind, expected);
        let mut callbacks = 0;
        for row in [1, u64::MAX] {
            let error = artifact
                .stream_row(RANK1_ROLE, row, |_| {
                    callbacks += 1;
                    Ok(())
                })
                .unwrap_err();
            assert!(matches!(error, BindingError::Range("row_index")));
        }
        for expert in [0, 1, u64::MAX] {
            let error = artifact
                .stream_expert_row(RANK1_ROLE, expert, 0, |_| {
                    callbacks += 1;
                    Ok(())
                })
                .unwrap_err();
            assert!(matches!(error, BindingError::Role("rank_mismatch")));
        }
        assert_eq!(callbacks, 0, "rank1 kind {kind}");
    }
}

#[test]
fn sec_uc143_rank1_float_vectors_refuse_kind_extent_and_bounds_before_callback() {
    // [SEC][UC-143] corrupted private descriptors cannot leak partial bytes.
    for (kind, expected) in RANK1_VECTOR_BYTES {
        let (mut artifact, _fixtures) = rank1_vector_owner(kind, expected);
        let base = artifact.roles[&RANK1_ROLE].clone();
        let mut callbacks = 0;
        for case in 0..4 {
            let mut tensor = base.clone();
            match case {
                0 => {
                    tensor.kind = 14;
                    tensor.dimensions = vec![256];
                    tensor.byte_length = 210;
                }
                1 => tensor.byte_length += 1,
                2 => tensor.absolute_start = u64::MAX,
                _ => tensor.file_size = tensor.absolute_start + tensor.byte_length - 1,
            }
            artifact.roles.insert(RANK1_ROLE, tensor);
            let error = artifact
                .stream_row(RANK1_ROLE, 0, |_| {
                    callbacks += 1;
                    Ok(())
                })
                .unwrap_err();
            assert!(match case {
                0 => matches!(error, BindingError::Geometry("kind")),
                1 => matches!(error, BindingError::Geometry("indexed_byte_count")),
                _ => matches!(error, BindingError::Range("file_bounds")),
            });
        }
        assert_eq!(callbacks, 0, "rank1 kind {kind}");
    }
}

#[test]
fn sec_uc143_rank1_float_vectors_refuse_retained_file_truncation_before_callback() {
    // [SEC][UC-143] retained FD size is checked before delivering vector data.
    for (kind, expected) in RANK1_VECTOR_BYTES {
        let (mut artifact, fixtures) = rank1_vector_owner(kind, expected);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&fixtures[0].path)
            .unwrap()
            .set_len(32)
            .unwrap();
        let mut callbacks = 0;
        let error = artifact
            .stream_row(RANK1_ROLE, 0, |_| {
                callbacks += 1;
                Ok(())
            })
            .unwrap_err();
        assert!(matches!(error, BindingError::Io(_)));
        assert_eq!(callbacks, 0, "rank1 kind {kind}");
    }
}
