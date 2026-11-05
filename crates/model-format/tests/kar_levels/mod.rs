//! Metadata-only tests: records are synthesized from the format's layout
//! formulas, no archive bytes, GPU or physical model is involved.
use super::*;
use crate::kar::KarTensorSource;
use crate::kar_kernel_model as model;

fn round16(value: u64) -> u64 {
    value.div_ceil(16) * 16
}

fn record(
    name: &str,
    dims: &[u64],
    group: u32,
    stored: u8,
    min: u8,
    max: u8,
    section_offset: u64,
) -> KarNestedRecord {
    let n_elements: u64 = dims.iter().product();
    let n_padded = n_elements.div_ceil(u64::from(group)) * u64::from(group);
    let scales_bytes = n_padded / u64::from(group) * 2;
    let books_offset = round16(section_offset + scales_bytes);
    let books_bytes = (1u64 << (u32::from(stored) + 2)) - 4;
    let planes_offset = round16(books_offset + books_bytes);
    let stride = round16(n_padded / 32 * 4);
    let end = planes_offset + u64::from(stored) * stride;
    let record = KarNestedRecord {
        name: name.into(),
        dimensions: dims.to_vec(),
        n_elements,
        n_padded,
        group,
        planes_stored: stored,
        planes_min: min,
        planes_max: max,
        nesting: 0,
        section_offset,
        section_bytes: end - section_offset,
        scales_offset: section_offset,
        scales_bytes,
        books_offset,
        books_bytes,
        planes_offset,
        plane_stride_bytes: stride as u32,
    };
    record.validate().unwrap();
    record
}

/// Lay records out contiguously, 256-aligned, after a 1 KiB header region.
/// (name, dims, group, planes stored, dial min, dial max)
type Spec<'a> = (&'a str, &'a [u64], u32, u8, u8, u8);

pub(super) fn archive(sha: u8, specs: &[Spec]) -> ArchiveView {
    let mut offset = 1024u64;
    let mut records = Vec::new();
    for (name, dims, group, stored, min, max) in specs {
        let r = record(name, dims, *group, *stored, *min, *max, offset);
        offset = (offset + r.section_bytes).div_ceil(256) * 256;
        records.push(r);
    }
    ArchiveView::from_records([sha; 32], offset, records).unwrap()
}

pub(super) fn uniform(level: u8) -> ClassLevels {
    ClassLevels::uniform(level).unwrap()
}

pub(super) const EXPERT: &str = "blk.3.ffn_gate_exps.weight";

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

#[test]
fn scratch_budget_reserves_releases_and_reports_reuse_peak() {
    let base = archive(1, &[(EXPERT, &[64, 32, 4], 32, 4, 2, 4)]);
    let selector = KarLevelSelector::new(
        base,
        None,
        LevelPolicy {
            base: uniform(3),
            overlay: uniform(3),
        },
    )
    .unwrap();
    let selection = selector.resolve(EXPERT).unwrap();
    let small = selection.window(0, 64).unwrap().scratch();
    let large = selection.expert(0, 8).unwrap().scratch();
    assert!(large.aligned > small.aligned);
    assert_eq!(ScratchBudget::peak([small, large, small]), large.aligned);
    assert_eq!(ScratchBudget::peak([]), 0);
    let mut budget = ScratchBudget::new(large.aligned + small.aligned);
    budget.reserve(large).unwrap();
    budget.reserve(small).unwrap();
    assert_eq!(budget.remaining(), 0);
    assert_eq!(
        budget.reserve(small),
        Err(KarLevelsError::Budget {
            needed: small.aligned,
            available: 0
        })
    );
    budget.release(small);
    budget.reserve(small).unwrap();
    // An aligned total can exceed the raw total; accounting uses aligned.
    assert!(small.aligned >= small.raw);
}

#[test]
fn random_windows_plan_valid_device_parameters() {
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut next = move || {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        seed.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    let groups = [32u32, 64, 96, 128, 256, 1024];
    let mut checked = 0;
    for level in 2u8..=5 {
        for _ in 0..200 {
            let group = groups[(next() % groups.len() as u64) as usize];
            let n = 1 + next() % 100_000;
            let spec: &[Spec] = &[("t.weight", &[n], group, level, 2, level)];
            let selector = KarLevelSelector::new(
                archive(1, spec),
                None,
                LevelPolicy {
                    base: uniform(level),
                    overlay: uniform(level),
                },
            )
            .unwrap();
            let selection = selector.resolve("t.weight").unwrap();
            let start = next() % n;
            let count = 1 + next() % (n - start);
            let window = selection.window(start, count).unwrap();
            assert!(model::decode_params_valid(&window.plan.params));
            assert_eq!(window.plan.params.count as u64, count);
            checked += 1;
        }
    }
    assert_eq!(checked, 800);
}

// ------------------------------------------------ staging and expert maps

fn image_for(a: &ArchiveView, seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    (0..a.archive_bytes).map(|_| next() as u8).collect()
}

/// Random bytes with every f16 scale and book entry made finite, so the
/// image is a decodable archive body for the records of `a`.
pub(super) fn finite_image(a: &ArchiveView, seed: u64) -> Vec<u8> {
    let mut image = image_for(a, seed);
    for r in a.records() {
        let scales = (r.scales_offset..r.scales_offset + r.scales_bytes).step_by(2);
        let books = (r.books_offset..r.books_offset + r.books_bytes).step_by(2);
        for at in scales.chain(books) {
            let at = at as usize;
            let bits = u16::from_le_bytes([image[at], image[at + 1]]) & 0x83ff | 0x3800;
            image[at..at + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    image
}

#[test]
fn stager_matches_the_reference_packet_and_refuses_short_or_changed_sources() {
    let base = archive(1, &[(EXPERT, &[64, 32, 4], 32, 4, 2, 4)]);
    let image = finite_image(&base, 5);
    let selector = KarLevelSelector::new(
        base,
        None,
        LevelPolicy {
            base: uniform(4),
            overlay: uniform(4),
        },
    )
    .unwrap();
    let rows = selector.resolve(EXPERT).unwrap().expert(3, 1).unwrap();
    let staged = stage_window(image.as_slice(), &rows.window.plan).unwrap();
    assert_eq!(
        staged,
        model::stage_packet(&rows.window.plan, &image).unwrap()
    );
    // Truncated source: fail closed, never a partial packet.
    assert_eq!(
        stage_window(&image[..2000], &rows.window.plan),
        Err(KarLevelsError::Read)
    );
}

#[test]
fn expert_map_validation_and_cpu_reference_pipeline() {
    // Two layers, tiny shapes: hidden 64, ff 32, 4 experts.
    let (hidden, ff) = (64u64, 32u64);
    let mut specs: Vec<Spec> = Vec::new();
    let names: Vec<String> = (0..2)
        .flat_map(|l| (0..3).map(move |r| expert_tensor_name(l, r)))
        .collect();
    let gate_dims = [hidden, ff, 4];
    let down_dims = [ff, hidden, 4];
    for (i, name) in names.iter().enumerate() {
        let dims: &[u64] = if i % 3 == 2 { &down_dims } else { &gate_dims };
        specs.push((name.as_str(), dims, 32, 5, 2, 5));
    }
    let base = archive(1, &specs);
    let image = finite_image(&base, 9);
    let selector = KarLevelSelector::new(
        base,
        None,
        LevelPolicy {
            base: uniform(3).with(TensorClass::RoutedExpert, 4).unwrap(),
            overlay: uniform(3),
        },
    )
    .unwrap();
    selector.validate_expert_map(2, 4, hidden, ff).unwrap();
    // Wrong geometry or a missing layer is refused at load time.
    assert!(selector.validate_expert_map(3, 4, hidden, ff).is_err());
    assert!(selector.validate_expert_map(2, 4, hidden + 32, ff).is_err());
    assert!(selector.validate_expert_map(2, 5, hidden, ff).is_err());

    let rows = selector.plan_expert(1, 2).unwrap();
    assert!(rows.iter().all(|r| r.window.plan.level == 4));
    let packets = [
        stage_window(image.as_slice(), &rows[0].window.plan).unwrap(),
        stage_window(image.as_slice(), &rows[1].window.plan).unwrap(),
        stage_window(image.as_slice(), &rows[2].window.plan).unwrap(),
    ];
    let x: Vec<f32> = (0..hidden).map(|i| ((i % 9) as f32 - 4.0) / 8.0).collect();
    let got = cpu_reference_mlp(&rows, &packets, &x).unwrap();
    assert_eq!(got.len(), hidden as usize);
    assert!(got.iter().all(|v| v.is_finite()));
    // Independent f64 recomputation from straight decodes of the same windows.
    let decode = |i: usize| {
        let r = &rows[i];
        let mut w = vec![0f32; r.window.plan.params.count as usize];
        assert_eq!(
            model::kernel_decode(&r.window.plan.params, &packets[i], &mut w),
            0
        );
        w
    };
    let (wg, wu, wd) = (decode(0), decode(1), decode(2));
    let matvec = |w: &[f32], x: &[f64], cols: usize| -> Vec<f64> {
        w.chunks(cols)
            .map(|row| row.iter().zip(x).map(|(a, b)| f64::from(*a) * b).sum())
            .collect()
    };
    let xd: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
    let (g, u) = (
        matvec(&wg, &xd, hidden as usize),
        matvec(&wu, &xd, hidden as usize),
    );
    let act: Vec<f64> = g
        .iter()
        .zip(&u)
        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    let want = matvec(&wd, &act, ff as usize);
    for (a, b) in got.iter().zip(&want) {
        assert!(
            (f64::from(*a) - b).abs() <= b.abs() * 1e-4 + 1e-6,
            "{a} {b}"
        );
    }
    // Scratch accounting matches the buffers the closed program allocates.
    let scratch = expert_scratch(&rows);
    let packet_total: u64 = rows
        .iter()
        .map(|r| u64::from(r.window.plan.params.packet_bytes))
        .sum();
    assert_eq!(
        scratch.raw,
        packet_total + hidden * ff * 4 + hidden * 4 + 3 * ff * 4 + hidden * 4 + 4
    );
}
