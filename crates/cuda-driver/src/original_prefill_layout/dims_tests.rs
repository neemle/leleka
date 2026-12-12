//! The prefill arena of each kernel set: the Flash-Next carve is pinned byte for byte (the values were taken from the
//! carve before it read its widths from `Dims`), the Qwen4 carve is checked against the widths of its own shape.

use super::{OriginalPrefillLayout, PrefillKvStage, PrefillLayoutOptions, PrefillPhase};
use leleka_model_profile::{FLASH_NEXT, KernelSet, QWEN4_35B};

fn options(set: &KernelSet, capacity: usize) -> PrefillLayoutOptions {
    let model = set.geometry.dims();
    PrefillLayoutOptions {
        model,
        capacity,
        n_expert: model.experts,
        qsa_heads: model.heads,
        qsa_selection: model.selection(),
        qsa_max_blocks: 512,
        mmq_any: true,
        mmq_fallback: false,
        mmq_gu_max: 3_000_000,
        mmq_down_max: 1_500_000,
        max_expert_blob: 1 << 21,
        pinned_share: 1.0,
        stream_all_min: 1024,
        ring_override: None,
        gr_unfused: false,
        bf16x2: false,
        bf16x2_hc: false,
        kv_stage: PrefillKvStage::Int8 { rows: 4096, head_dim: model.head_dim, without_key: false },
        kv_stage_own: false,
    }
}

/// FNV-1a over every span of the carve and its totals.
fn fingerprint(layout: &OriginalPrefillLayout) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut feed = |word: u64| {
        for byte in word.to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    for span in layout.spans.iter().chain(&layout.separately_owned_spans) {
        span.name.bytes().for_each(|byte| feed(u64::from(byte)));
        feed(span.phase as u64);
        feed(span.offset as u64);
        feed(span.bytes as u64);
        feed(span.allocation_bytes as u64);
    }
    for total in [layout.borrowed_bytes, layout.source_bytes_needed, layout.shared_region_offset] {
        feed(total as u64);
    }
    feed(layout.shared_region_bytes as u64);
    feed(layout.ring_slots as u64);
    hash
}

#[test]
fn the_flash_next_carve_is_what_it_was() {
    // (capacity, fingerprint, borrowed bytes, source bytes needed)
    let pinned = [
        (1usize, 0x5f17_9ddb_f478_d63f_u64, 238_497_792usize, 246_927_104usize),
        (7, 0x293b_77e7_eef0_c76c, 240_183_808, 248_858_880),
        (64, 0x91db_08db_c247_1ded, 256_203_264, 267_212_288),
        (513, 0x4f42_1f5f_6931_8555, 413_681_920, 443_074_560),
        (8192, 0x06e3_0156_e360_c473, 4_236_948_224, 4_580_750_080),
    ];
    for (capacity, hash, borrowed, source) in pinned {
        let layout = options(&FLASH_NEXT, capacity).carve().unwrap();
        assert_eq!(
            (fingerprint(&layout), layout.borrowed_bytes, layout.source_bytes_needed),
            (hash, borrowed, source),
            "capacity {capacity}"
        );
    }
}

fn bytes(layout: &OriginalPrefillLayout, phase: PrefillPhase, name: &str) -> usize {
    layout.span(phase, name).unwrap_or_else(|| panic!("no span {name}")).bytes
}

#[test]
fn the_qwen4_carve_has_the_widths_of_its_shape_in_the_common_and_gdn_spans() {
    use PrefillPhase::{Common, Gdn};
    for t in [1usize, 7, 64, 513] {
        let layout = options(&QWEN4_35B, t).carve().unwrap();
        let b = |phase, name| bytes(&layout, phase, name);
        assert_eq!(b(Common, "R"), t * 8192 * 4, "t {t}");
        assert_eq!(b(Common, "emb"), t * 2048 * 4);
        assert_eq!(b(Common, "lo"), t * 256 * 4);
        assert_eq!(b(Common, "lo16"), t * 256 * 2);
        assert_eq!(b(Common, "inj"), t * 4 * 4);
        assert_eq!(b(Common, "mixed_h"), t * 2048 * 2);
        assert_eq!(b(Common, "ple_emb"), t * 2048 * 4);
        assert_eq!(b(Common, "ple_norm"), 8192 * 4);
        assert_eq!(b(Gdn, "qkv"), t * 8192 * 4);
        assert_eq!(b(Gdn, "z"), t * 4096 * 4);
        assert_eq!(b(Gdn, "ab"), t * 64 * 4);
        assert_eq!(b(Gdn, "gate"), t * 32 * 4);
    }
}

#[test]
fn the_qwen4_carve_has_the_widths_of_its_shape_in_the_attention_and_expert_spans() {
    use PrefillPhase::{Common, Moe, Qsa};
    for t in [1usize, 7, 64, 513] {
        let layout = options(&QWEN4_35B, t).carve().unwrap();
        let b = |phase, name| bytes(&layout, phase, name);
        assert_eq!(b(Qsa, "Kc"), t * 512 * 4, "t {t}");
        assert_eq!(b(Qsa, "Qf"), t * 8192 * 4);
        assert_eq!(b(Qsa, "q"), t * 4096 * 4);
        assert_eq!(b(Qsa, "idx_raw"), t * 128 * 4);
        assert_eq!(b(Qsa, "q_idx"), t * 512 * 4);
        assert_eq!(b(Qsa, "sel_ids"), t * 2051 * 4);
        assert_eq!(b(Moe, "Dm"), t * 8 * 2048 * 4);
        assert_eq!(b(Moe, "GU"), t * 8 * 1024 * 4);
        assert_eq!(b(Moe, "H"), t * 8 * 512 * 4);
        assert_eq!(b(Moe, "sgate"), t * 512 * 4);
        assert_eq!(b(Moe, "shared"), t * 2048 * 4);
        assert_eq!(b(Common, "dq_gu0"), 1024 * 2048 * 2);
        assert_eq!(b(Common, "dq_d0"), 2048 * 512 * 2);
    }
}

#[test]
fn every_span_of_either_carve_lies_in_its_arena_and_the_halves_share_one_region() {
    for set in [&FLASH_NEXT, &QWEN4_35B] {
        for t in [1usize, 7, 64, 513] {
            let layout = options(set, t).carve().unwrap();
            let region = layout.shared_region_offset..layout.shared_region_offset + layout.shared_region_bytes;
            let mut common_end = 0;
            for span in &layout.spans {
                assert!(span.bytes <= span.allocation_bytes, "{} t {t}", span.name);
                assert!(span.offset + span.allocation_bytes <= layout.borrowed_bytes, "{} t {t}", span.name);
                if span.phase == PrefillPhase::Common && span.name != "attention_moe_region" {
                    assert!(span.offset >= common_end || region.contains(&span.offset), "{} overlaps", span.name);
                    common_end = common_end.max(span.offset + span.allocation_bytes);
                } else if span.name != "attention_moe_region" {
                    assert!(region.contains(&span.offset), "{} t {t} starts outside the shared region", span.name);
                    assert!(span.offset + span.allocation_bytes <= region.end, "{} t {t} ends outside", span.name);
                }
            }
        }
    }
}

#[test]
fn the_widest_half_sizes_the_shared_region_under_both_shapes() {
    for set in [&FLASH_NEXT, &QWEN4_35B] {
        let layout = options(set, 64).carve().unwrap();
        let end = |phase| {
            layout
                .spans
                .iter()
                .filter(|s| s.phase == phase && s.offset >= layout.shared_region_offset)
                .map(|s| s.offset + s.allocation_bytes - layout.shared_region_offset)
                .max()
                .unwrap()
        };
        let widest = [PrefillPhase::Gdn, PrefillPhase::Qsa, PrefillPhase::Moe].map(end).into_iter().max().unwrap();
        assert!(widest <= layout.shared_region_bytes, "{}", set.id);
        assert!(layout.shared_region_bytes - widest < 256 + 256, "{}", set.id);
    }
}

#[test]
fn a_model_with_a_zero_width_is_refused() {
    let mut zero = options(&QWEN4_35B, 8);
    zero.model.hc_lr = 0;
    assert!(zero.carve().is_err());
}
