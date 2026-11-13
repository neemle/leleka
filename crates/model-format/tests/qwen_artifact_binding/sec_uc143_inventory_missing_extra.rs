//! Tests of mod by topic (moved out of the test file by STRA-338):
//! sec_uc143_inventory_missing_extra_duplicate_wrong_family_shard_shape_kind_and_range,
//! actual_public_bind_rejects_minis_at_identity_before_split_or_metadata,
//! sec_uc143_production_orchestrator_rejects_fresh_split_faults_before_profile,
//! sec_uc143_production_orchestrator_preserves_index_precedence_and_valid_continuation ....

use super::{
    BTreeMap, BindingError, GlobalRole, LayerRole, Qwen4ExpArtifact, TensorIndex, TensorRole, TinyOwner,
    bind_after_identity_error, failure, fixtures, miniature, snapshots, split_probe_owner,
};

type Inventory = [TensorIndex; 2];

/// Adversarial edits of the closed inventory: cases 0..=3 break the roles, 4..=7 the geometry, 8 and 9 the ranges.
const INVENTORY_CORRUPTIONS: [fn(&mut Inventory); 10] = [
    |i| i[0].tensors[0].name = "unregistered.weight".to_owned(),
    |i| i[1].tensors[0].name = i[0].tensors[0].name.clone(),
    |i| {
        let t = i[0].tensors.iter_mut().find(|t| t.name == "blk.0.attn_qkv.weight").unwrap();
        t.name = "blk.0.attn_q.weight".to_owned();
    },
    |i| {
        let a = i[0].tensors[0].name.clone();
        i[0].tensors[0].name = "per_layer_token_embd.weight".to_owned();
        i[1].tensors[0].name = a;
    },
    |i| i[0].tensors[0].dimensions[1] += 1,
    |i| i[0].tensors[0].kind = 24,
    |i| i[0].tensors.iter_mut().find(|t| t.name == "blk.0.ffn_gate_inp.weight").unwrap().kind = 0,
    |i| i[0].tensors[0].bytes -= 1,
    |i| i[0].tensors[0].offset = u64::MAX,
    |i| i[0].summary.file_size = 4097,
];

fn assert_inventory_error_class(case: usize, error: &BindingError) {
    assert!(
        match case {
            0..=3 => matches!(error, BindingError::Role(_)),
            4..=7 => matches!(error, BindingError::Geometry(_)),
            _ => matches!(error, BindingError::Range(_)),
        },
        "case {case}: {error}"
    );
}

#[test]
fn sec_uc143_inventory_missing_extra_duplicate_wrong_family_shard_shape_kind_and_range() {
    // [SEC][UC-143] adversarial closed inventory with zero published partial object.
    let metadata = snapshots();
    for (case, corrupt) in INVENTORY_CORRUPTIONS.iter().enumerate() {
        let mut indexes = fixtures::logical_indexes();
        corrupt(&mut indexes);
        let error = failure(&indexes, &metadata);
        assert_inventory_error_class(case, &error);
    }
}

#[test]
fn actual_public_bind_rejects_minis_at_identity_before_split_or_metadata() {
    let a = TinyOwner::new(1, &[("fixture.pin".to_owned(), 0, vec![1])], BTreeMap::new());
    let b = TinyOwner::new(0, &[("fixture.pin".to_owned(), 0, vec![1])], BTreeMap::new());
    let error = match Qwen4ExpArtifact::bind(a.open(), b.open()) {
        Ok(_) => panic!("public pins bypassed"),
        Err(error) => error,
    };
    assert!(matches!(error, BindingError::Identity(0)));
    assert_eq!(error.to_string(), "artifact identity rejected for shard 0");
}

/// Same-size in-place edit of one split field of an opened shard: removed (renamed away) or set to a wrong value.
fn inject_split_fault(fixture: &TinyOwner, field: &str, shard: usize, missing: bool) {
    if missing {
        fixture.replace_metadata_key_after_open(field, &"x".repeat(field.len()));
        return;
    }
    match field {
        "split.no" => fixture.set_metadata_u16_after_open(field, (1 - shard) as u16),
        "split.count" => fixture.set_metadata_u16_after_open(field, 3),
        "split.tensors.count" => fixture.set_metadata_i32_after_open(field, 1225),
        _ => unreachable!(),
    }
}

fn assert_split_fault_is_refused(shard: usize, field: &str, expected_error: &str, missing: bool) {
    let first = split_probe_owner(0, 1223, false);
    let second = split_probe_owner(1, 1, false);
    let owners = [first.open(), second.open()];
    let fixtures = [&first, &second];
    let before = std::fs::metadata(&fixtures[shard].path).unwrap().len();
    inject_split_fault(fixtures[shard], field, shard, missing);
    assert_eq!(std::fs::metadata(&fixtures[shard].path).unwrap().len(), before);
    // The open-time index still reports the original valid split.
    assert_eq!(owners[shard].index().summary.split_no, Some(shard as u64));
    let error = bind_after_identity_error(owners);
    assert!(
        matches!(error, BindingError::Split(actual) if actual == expected_error),
        "shard {shard}, field {field}, missing={missing}: {error}"
    );
}

#[test]
fn sec_uc143_production_orchestrator_rejects_fresh_split_faults_before_profile() {
    // The opened index is valid first. Same-size in-place edits are controlled
    // fixture fault injection so split_snapshot observes data different from
    // the retained index summary; this is not an immutability guarantee.
    for shard in 0..2 {
        for (field, expected_error) in
            [("split.no", "split.no"), ("split.count", "split.count"), ("split.tensors.count", "split.tensors.count")]
        {
            for missing in [false, true] {
                assert_split_fault_is_refused(shard, field, expected_error, missing);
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
    assert!(matches!(error, BindingError::Metadata("general.architecture")));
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
        BindingError::Io(source) => assert!(source.to_string().contains("duplicate GGUF metadata key: split.no")),
        _ => panic!("duplicate split key did not fail in the parser stage"),
    }
}

fn assert_replaced_paths_keep_the_owned_metadata(artifact: &mut Qwen4ExpArtifact) {
    let snapshot = artifact.shards[0].metadata_snapshot().unwrap();
    assert_eq!(snapshot.architecture.as_deref(), Some("qwen4exp"));
    assert_eq!(snapshot.tokenizer.unwrap().tokens[248046], "synthetic_248046");
    let secondary = artifact.shards[1].metadata_snapshot().unwrap();
    assert!(secondary.architecture.is_none());
    assert!(secondary.tokenizer.is_none());
    assert_eq!(secondary.split_no, Some(1));
}

fn assert_replaced_paths_stream_every_format(artifact: &mut Qwen4ExpArtifact, owner: &TinyOwner) {
    for (number, &(kind, _, _)) in fixtures::FORMATS.iter().enumerate() {
        for row in [0, 2] {
            let mut actual = Vec::new();
            artifact
                .stream_row(TensorRole::Layer { layer: number as u8, role: LayerRole::FfnUpShared }, row, |chunk| {
                    assert!(chunk.len() <= 65536);
                    actual.extend_from_slice(chunk);
                    Ok(())
                })
                .unwrap();
            let width = fixtures::byte_len(kind, &[256]);
            assert_eq!(actual, &owner.payloads[number][(row * width) as usize..((row + 1) * width) as usize]);
        }
    }
}

fn assert_replaced_paths_stream_rank3_expert_rows(artifact: &mut Qwen4ExpArtifact, owner: &TinyOwner) {
    for expert in 0..2 {
        for row in 0..3 {
            let mut actual = Vec::new();
            artifact
                .stream_expert_row(
                    TensorRole::Layer { layer: 0, role: LayerRole::FfnUpExperts },
                    expert,
                    row,
                    |chunk| {
                        actual.extend_from_slice(chunk);
                        Ok(())
                    },
                )
                .unwrap();
            let start = ((expert * 3 + row) * 210) as usize;
            assert_eq!(actual, owner.payloads[13][start..start + 210]);
        }
    }
}

fn assert_replaced_paths_stream_ple_rows(artifact: &mut Qwen4ExpArtifact, owner: &TinyOwner) {
    for row in [0, 4] {
        let mut actual = Vec::new();
        artifact
            .stream_row(TensorRole::Global(GlobalRole::PerLayerTokenEmbedding), row, |chunk| {
                actual.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(actual, owner.payloads[0][row as usize * 90..(row as usize + 1) * 90]);
    }
}

#[test]
fn sec_uc143_both_replaced_paths_preserve_owned_metadata_and_rank2_rank3_ple_bytes() {
    // [SEC][UC-143] reopen/substitution attack on BOTH original filenames.
    let (mut artifact, fixtures) = miniature();
    for fixture in &fixtures {
        fixture.replace_path();
    }
    assert_replaced_paths_keep_the_owned_metadata(&mut artifact);
    assert_replaced_paths_stream_every_format(&mut artifact, &fixtures[0]);
    assert_replaced_paths_stream_rank3_expert_rows(&mut artifact, &fixtures[0]);
    assert_replaced_paths_stream_ple_rows(&mut artifact, &fixtures[1]);
}
