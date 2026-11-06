//! Tests of mod by topic (moved out of the test file by STRA-338): tensor_classes_follow_gguf_name_suffixes, policy_levels_are_bounded_to_2_through_5, base_only_selection_hand_computed_expert_window_and_scratch, overlay_replaces_by_name_with_its_own_level_and_dial ....

#[allow(unused_imports)]
use super::*;


#[test]
fn tensor_classes_follow_gguf_name_suffixes() {
    for (name, class) in [
        ("blk.0.ffn_gate_exps.weight", TensorClass::RoutedExpert),
        ("blk.7.ffn_down_exps.weight", TensorClass::RoutedExpert),
        ("blk.0.ffn_up_shexp.weight", TensorClass::SharedExpert),
        ("blk.0.ffn_gate.weight", TensorClass::DenseFfn),
        ("blk.0.ffn_down.weight", TensorClass::DenseFfn),
        ("blk.0.attn_q.weight", TensorClass::Attention),
        ("blk.1.ssm_out.weight", TensorClass::Attention),
        ("token_embd.weight", TensorClass::Embedding),
        ("per_layer_token_embd.weight", TensorClass::Embedding),
        ("output.weight", TensorClass::Output),
        ("blk.0.ffn_gate_inp.weight", TensorClass::Other),
        ("output_norm.weight", TensorClass::Other),
    ] {
        assert_eq!(TensorClass::classify(name), class, "{name}");
    }
}

#[test]
fn policy_levels_are_bounded_to_2_through_5() {
    for level in [0u8, 1, 6, 7, 8, 255] {
        assert!(ClassLevels::uniform(level).is_err(), "{level}");
        assert!(uniform(2).with(TensorClass::Attention, level).is_err());
    }
    let levels = uniform(2)
        .with(TensorClass::RoutedExpert, 4)
        .unwrap()
        .with(TensorClass::Embedding, 5)
        .unwrap();
    assert_eq!(levels.level_for(TensorClass::RoutedExpert), 4);
    assert_eq!(levels.level_for(TensorClass::Embedding), 5);
    assert_eq!(levels.level_for(TensorClass::DenseFfn), 2);
}

#[test]
fn base_only_selection_hand_computed_expert_window_and_scratch() {
    let base = archive(
        1,
        &[
            (EXPERT, &[64, 32, 4], 32, 4, 2, 4),
            ("blk.3.attn_q.weight", &[64, 16], 32, 3, 2, 3),
        ],
    );
    let selector = KarLevelSelector::new(
        base,
        None,
        LevelPolicy {
            base: uniform(2).with(TensorClass::RoutedExpert, 3).unwrap(),
            overlay: uniform(4),
        },
    )
    .unwrap();
    let selection = selector.resolve(EXPERT).unwrap();
    assert_eq!(
        (selection.class, selection.slot, selection.level),
        (TensorClass::RoutedExpert, ArchiveSlot::Base, 3)
    );
    let rows = selection.expert(1, 2).unwrap();
    // Expert 1 = elements 2048..4096: 64 words, 64 groups (group 32).
    let g = rows.window.plan.params;
    assert_eq!((g.level, g.count, g.head32, g.head_group), (3, 2048, 0, 0));
    assert_eq!((g.window_words, g.window_groups), (64, 64));
    assert_eq!((g.scales_offset, g.planes_offset), (64, 192));
    assert_eq!(
        (g.plane_stride_words, g.packet_bytes),
        (64, 192 + 3 * 64 * 4)
    );
    assert_eq!(rows.window.plan.start, 2048);
    assert_eq!(
        (rows.shape.columns, rows.shape.rows, rows.shape.tokens),
        (64, 32, 2)
    );
    // Source ranges: book skip (2^3-2)*2 = 12 bytes into the books section.
    let r = selection.record;
    assert_eq!(rows.window.plan.book.archive_offset, r.books_offset + 12);
    assert_eq!(rows.window.plan.book.len, 16);
    assert_eq!(
        rows.window.plan.scales.archive_offset,
        r.scales_offset + 64 * 2
    );
    for (plane, range) in rows.window.plan.planes.iter().enumerate() {
        assert_eq!(
            range.archive_offset,
            r.planes_offset + plane as u64 * u64::from(r.plane_stride_bytes) + 64 * 4
        );
    }
    assert_eq!(rows.window.staged_source_bytes(), 16 + 128 + 3 * 256);
    // packet 960 + weights 8192 + input 512 + output 256 + status 4.
    let scratch = rows.scratch();
    assert_eq!(scratch.raw, 960 + 8192 + 512 + 256 + 4);
    assert_eq!(scratch.aligned, 1024 + 8192 + 512 + 256 + 256);
    // Decode-only scratch for the same window.
    assert_eq!(rows.window.scratch().raw, 960 + 8192 + 4);
    // An expert outside the tensor and an out-of-dial class are refused.
    assert!(selection.expert(4, 1).is_err());
    assert!(selection.rows(0, 32, 9).is_err()); // more than 8 tokens
    let attn = selector.resolve("blk.3.attn_q.weight").unwrap();
    assert_eq!(attn.level, 2);
    assert_eq!(attn.window(0, 1024).unwrap().plan.params.level, 2);
    assert!(matches!(
        selector.resolve("blk.9.nothing.weight"),
        Err(KarLevelsError::UnknownTensor(_))
    ));
}

#[test]
fn overlay_replaces_by_name_with_its_own_level_and_dial() {
    let specs: &[Spec] = &[
        (EXPERT, &[64, 32, 4], 32, 2, 2, 2),
        ("blk.3.ffn_down.weight", &[64, 32], 32, 2, 2, 2),
    ];
    let base = archive(1, specs);
    let overlay = archive(
        2,
        &[
            (EXPERT, &[64, 32, 4], 32, 4, 3, 4),
            ("blk.3.ffn_down.weight", &[64, 32], 32, 4, 3, 4),
        ],
    );
    let policy = LevelPolicy {
        base: uniform(2),
        overlay: uniform(3).with(TensorClass::RoutedExpert, 4).unwrap(),
    };
    let selector = KarLevelSelector::new(base, Some(overlay), policy).unwrap();
    let expert = selector.resolve(EXPERT).unwrap();
    assert_eq!((expert.slot, expert.level), (ArchiveSlot::Overlay, 4));
    let dense = selector.resolve("blk.3.ffn_down.weight").unwrap();
    assert_eq!((dense.slot, dense.level), (ArchiveSlot::Overlay, 3));
    // The overlay's record geometry, not the base's, drives the byte ranges.
    let from_overlay = expert.window(0, 1024).unwrap();
    assert_eq!(from_overlay.slot, ArchiveSlot::Overlay);
    assert_eq!(from_overlay.plan.planes.len(), 4);
    assert_eq!(
        selector.archive(ArchiveSlot::Overlay).unwrap().sha256(),
        &[2; 32]
    );
    assert_eq!(
        selector.archive(ArchiveSlot::Base).unwrap().sha256(),
        &[1; 32]
    );

    // A policy level outside the serving record's dial is refused at plan time.
    let strict = KarLevelSelector::new(
        archive(1, specs),
        Some(archive(
            2,
            &[
                (EXPERT, &[64, 32, 4], 32, 4, 3, 4),
                ("blk.3.ffn_down.weight", &[64, 32], 32, 4, 3, 4),
            ],
        )),
        LevelPolicy {
            base: uniform(2),
            overlay: uniform(2), // below the overlay dial 3..=4
        },
    )
    .unwrap();
    assert!(matches!(
        strict.resolve(EXPERT).unwrap().window(0, 64),
        Err(KarLevelsError::Window { .. })
    ));
    // Base level above the record's stored planes is likewise refused.
    let high = KarLevelSelector::new(
        archive(1, specs),
        None,
        LevelPolicy {
            base: uniform(3),
            overlay: uniform(3),
        },
    )
    .unwrap();
    assert!(high.resolve(EXPERT).unwrap().window(0, 64).is_err());
}

#[test]
fn inconsistent_overlays_are_rejected_before_any_selection() {
    let base = || archive(1, &[(EXPERT, &[64, 32, 4], 32, 2, 2, 2)]);
    let policy = LevelPolicy {
        base: uniform(2),
        overlay: uniform(3),
    };
    // Overlay of an unknown tensor.
    let orphan = archive(
        2,
        &[("blk.9.ffn_up_exps.weight", &[64, 32, 4], 32, 4, 3, 4)],
    );
    assert!(KarLevelSelector::new(base(), Some(orphan), policy).is_err());
    // Same name, different shape.
    let reshaped = archive(2, &[(EXPERT, &[64, 32, 5], 32, 4, 3, 4)]);
    assert!(KarLevelSelector::new(base(), Some(reshaped), policy).is_err());
    // The overlay cannot be the base archive itself.
    let same = archive(1, &[(EXPERT, &[64, 32, 4], 32, 4, 3, 4)]);
    assert!(KarLevelSelector::new(base(), Some(same), policy).is_err());
    // Duplicate names and sections that run past the archive are refused.
    let r = record(EXPERT, &[64, 32], 32, 2, 2, 2, 1024);
    assert!(ArchiveView::from_records([1; 32], 1 << 20, vec![r.clone(), r.clone()]).is_err());
    assert!(ArchiveView::from_records([1; 32], 1100, vec![r]).is_err());
}

#[test]
fn resident_prefix_matches_the_control_plane_formula_and_budget() {
    let base = archive(
        1,
        &[
            (EXPERT, &[64, 32, 4], 32, 4, 2, 4),
            ("blk.3.attn_q.weight", &[96, 7], 64, 3, 2, 3),
        ],
    );
    let sources: Vec<KarTensorSource> = base
        .records
        .values()
        .map(|r| KarTensorSource {
            name: r.name.clone(),
            dimensions: r.dimensions.clone(),
            dtype: 0,
            digest: [0; 32],
            offset: 0,
            section_bytes: r.section_bytes,
            storage_class: 0,
            n_elements: r.n_elements,
            planes_min: r.planes_min,
            planes_max: r.planes_max,
            section_offset: r.section_offset,
            planes_offset: r.planes_offset,
            plane_stride_bytes: r.plane_stride_bytes,
        })
        .collect();
    let selector = KarLevelSelector::new(
        base,
        None,
        LevelPolicy {
            base: uniform(3),
            overlay: uniform(3),
        },
    )
    .unwrap();
    let mut total = 0;
    for source in &sources {
        let selected = selector.resolve(&source.name).unwrap();
        let bytes = selected.resident_prefix_bytes().unwrap();
        assert_eq!(
            bytes,
            source.gpu_resident_bytes(3).unwrap(),
            "{}",
            source.name
        );
        total += bytes;
    }
    let names = sources.iter().map(|s| s.name.as_str());
    assert_eq!(
        selector.resident_bytes(names.clone(), total).unwrap(),
        total
    );
    assert!(matches!(
        selector.resident_bytes(names, total - 1),
        Err(KarLevelsError::Budget { .. })
    ));
}
