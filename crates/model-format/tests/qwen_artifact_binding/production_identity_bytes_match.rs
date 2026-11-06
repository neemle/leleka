//! Tests of mod by topic (moved out of the test file by STRA-338): production_identity_bytes_match_the_canonical_verified_shard_digests, legacy_profile_check_ignores_well_formed_unrelated_tokenizer_value_types, complete_1224_logical_manifest_matches_all_roles_locations_and_13_formats, typed_topology_retains_all_frozen_scalar_and_array_values ....

#[allow(unused_imports)]
use super::*;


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
