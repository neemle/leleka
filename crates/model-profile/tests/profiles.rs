use leleka_model_profile::{
    Catalog, DecodeSwitches, ExpertResidency, FLASH_NEXT, GpuGeneration, KERNEL_SETS, KernelSet, KernelSetRefusal,
    MeasuredHost, ModelProfile, NgramTableForm, ProfileError, QWEN4_35B, TensorLayout,
};

const FLASH_NEXT_PROFILE: &str = include_str!("../profiles/flash-next-sm120-32g.yaml");
const MANIFEST: &str = include_str!("../../../manifests/qwen3.8-flash-next-iq3-s.json");

fn digests(catalog: &Catalog) -> Vec<String> {
    let model = catalog.profiles().iter().find_map(|profile| profile.model.as_ref()).unwrap();
    model.shards.iter().map(|shard| shard.sha256.clone()).collect()
}

fn selected(catalog: &Catalog, compute_capability: (i32, i32), vram_mib: u32, ram_gib: u32) -> Option<String> {
    let owned = digests(catalog);
    let digests: Vec<&str> = owned.iter().map(String::as_str).collect();
    let host = MeasuredHost { compute_capability, vram_mib, ram_gib };
    catalog.select(&digests, host).map(|profile| profile.id.clone())
}

#[test]
fn four_profiles_ship_two_per_kernel_set_and_every_one_pins_its_files() {
    let catalog = Catalog::shipped();
    let of = |set: &str| catalog.profiles().iter().filter(|p| p.kernel_set == set).count();
    assert_eq!((of("flash-next"), of("qwen4-35b")), (2, 2));
    for profile in catalog.profiles() {
        assert!(profile.model.is_some(), "{}", profile.id);
    }
}

#[test]
fn the_model_digest_and_the_measured_host_pick_the_profile() {
    let catalog = Catalog::shipped();
    assert_eq!(selected(&catalog, (12, 0), 32_607, 125).as_deref(), Some("flash-next-sm120-32g"));
    assert_eq!(selected(&catalog, (8, 6), 16_384, 47).as_deref(), Some("flash-next-sm86-16g"));
    assert_eq!(selected(&catalog, (8, 6), 12_288, 47), None);
    assert_eq!(selected(&catalog, (7, 5), 16_384, 47), None);
    assert!(catalog.by_digests(&["0"]).is_none());
}

#[test]
fn an_operator_file_with_a_shipped_id_replaces_it_without_a_rebuild() {
    let mut catalog = Catalog::shipped();
    catalog.add(&FLASH_NEXT_PROFILE.replace("ram_gib_min: 100", "ram_gib_min: 64")).unwrap();
    assert_eq!(catalog.profiles().len(), 4);
    assert!(selected(&catalog, (12, 0), 32_607, 80).is_some());
}

#[test]
fn a_shared_file_with_unknown_keys_paths_or_unbounded_values_is_refused() {
    for (from, to) in [
        ("schema: 1", "schema: 1\nengine_env: x"),
        ("schema: 1", "schema: 1\nptx: kernels.ptx"),
        ("host_profile: rtx5090-32g", "host_profile: ../../etc/x"),
        ("kernel_set: flash-next", "kernel_set: mine"),
        ("ram_gib_min: 100", "ram_gib_min: 100000"),
        ("bytes: 54817524224", "bytes: 0"),
        ("sha256: 4c1e", "sha256: 4C1E"),
        ("level: 2", "level: 99"),
        ("form: gguf", "form: gguf\n      path: x"),
    ] {
        assert!(FLASH_NEXT_PROFILE.contains(from), "{from}");
        assert!(ModelProfile::parse(&FLASH_NEXT_PROFILE.replace(from, to)).is_err(), "{to}");
    }
}

#[test]
fn a_shape_without_a_kernel_set_is_refused_naming_the_key() {
    let text = FLASH_NEXT_PROFILE.replace("expert_count: 512", "expert_count: 384");
    let Err(ProfileError::KernelSet(KernelSetRefusal::Shape { mismatch, .. })) = ModelProfile::parse(&text) else {
        panic!("accepted");
    };
    assert_eq!(mismatch.to_string(), "expert_count=384, expected 512");
    let mut shape = QWEN4_35B.geometry;
    shape.hc_low_rank = 320;
    assert_eq!(
        KernelSet::for_shape(&shape).unwrap_err().to_string(),
        "no kernel set for this shape: hyper_connection.low_rank=320, expected 256 (qwen4-35b)"
    );
}

#[test]
fn the_kernel_set_is_chosen_by_shape_and_generation_and_both_sets_serve() {
    assert_eq!(FLASH_NEXT.require_device(12, 0), Ok(GpuGeneration::Sm120));
    assert_eq!(FLASH_NEXT.require_device(8, 6), Ok(GpuGeneration::Sm86));
    assert!(matches!(FLASH_NEXT.require_device(8, 0), Err(KernelSetRefusal::Device { .. })));
    assert_eq!(QWEN4_35B.require_device(12, 0), Ok(GpuGeneration::Sm120));
    assert_eq!(QWEN4_35B.require_device(8, 6), Ok(GpuGeneration::Sm86));
    assert!(matches!(QWEN4_35B.require_device(8, 0), Err(KernelSetRefusal::Device { .. })));
    assert!(KERNEL_SETS.into_iter().all(|set| set.refusal().is_none()));
    assert_eq!((FLASH_NEXT.absent.len(), QWEN4_35B.absent.len()), (0, 5));
}

#[test]
fn every_kernel_set_keeps_the_family_limits_of_the_kernels() {
    for set in KERNEL_SETS {
        let g = set.geometry;
        assert_eq!((g.ssm_state_size, g.ssm_group_count, g.attention_head_dim), (128, 16, 256));
        assert_eq!((g.hc_count, g.indexer_heads, g.indexer_key_length, g.full_attention_interval), (4, 4, 128, 4));
        assert_eq!((g.embedding_length % 256, g.expert_feed_forward % 64, g.expert_count % 32), (0, 0, 0));
        assert!(g.experts_used <= 16 && g.expert_count <= 512 && g.hc_low_rank % 64 == 0);
        assert_eq!(g.trunk_layers % g.full_attention_interval, 0);
    }
}

#[test]
fn derived_widths_and_counts_of_both_shapes() {
    let (a, b) = (FLASH_NEXT.geometry, QWEN4_35B.geometry);
    assert_eq!((a.full_attention_layers(), a.linear_attention_layers(), a.file_blocks()), (12, 36, 48));
    assert_eq!((b.full_attention_layers(), b.linear_attention_layers(), b.file_blocks()), (10, 30, 41));
    assert_eq!((a.hc_width(), a.ssm_conv_channels(), a.ssm_value_width()), (10_240, 10_240, 6_144));
    assert_eq!((b.hc_width(), b.ssm_conv_channels(), b.ssm_value_width()), (8_192, 8_192, 4_096));
    assert_eq!((a.attention_q_width(), a.attention_output_width()), (12_288, 6_144));
}

#[test]
fn the_pinned_files_ngram_tables_and_forms_are_those_of_the_tested_model() {
    let model = ModelProfile::parse(FLASH_NEXT_PROFILE).unwrap().model.unwrap();
    assert_eq!((model.ngram.hashed_rows(), model.ngram.table_rows), (320_001_446, 320_001_536));
    assert_eq!(model.ngram.head_offsets()[..3], [0, 20_000_003, 40_000_026]);
    assert_eq!(model.ngram.head_offsets()[15], 300_001_275);
    assert!(model.ngram_table.contains(&NgramTableForm::Gguf));
    assert!(model.ngram_table.iter().any(|form| matches!(form, NgramTableForm::Kar { level: 2, .. })));
    let manifest: serde_json::Value = serde_json::from_str(MANIFEST).unwrap();
    for (shard, file) in model.shards.iter().zip(manifest["files"].as_array().unwrap()) {
        assert_eq!(shard.bytes, file["size"].as_u64().unwrap());
        assert_eq!(shard.sha256.as_str(), file["sha256"].as_str().unwrap());
    }
}

#[test]
fn only_flash_next_has_a_kar_form_of_its_ngram_table() {
    let catalog = Catalog::shipped();
    assert!(catalog.pins_kar_ngram_table(FLASH_NEXT.id));
    assert!(!catalog.pins_kar_ngram_table(QWEN4_35B.id));
}

#[test]
fn the_qwen4_pins_are_those_of_the_published_file_headers() {
    let catalog = Catalog::shipped();
    let profile = catalog.profiles().iter().find(|p| p.id == "qwen4-35b-sm120-32g").unwrap();
    let model = profile.model.as_ref().unwrap();
    assert_eq!(model.shards.iter().map(|s| s.tensors).sum::<u32>(), 912);
    assert_eq!((model.ngram.hashed_rows(), model.ngram.table_rows), (160_003_086, 160_003_584));
    assert_eq!(model.ngram.head_offsets()[..3], [0, 10_000_019, 20_000_098]);
    assert_eq!(model.ngram.head_offsets()[15], 150_002_747);
    assert_eq!(model.tensor_layout, TensorLayout::Merged);
}

#[test]
fn every_shipped_profile_states_the_placement_its_kernel_set_compiles_in() {
    for profile in Catalog::shipped().profiles() {
        let stated = profile.placement.expect("a shipped profile states its placement");
        assert_eq!(stated, profile.compiled_kernel_set().unwrap().placement, "{}", profile.id);
        assert_eq!(profile.placement().unwrap(), stated);
    }
    // Flash-Next keeps today's hot subset; only Qwen4 lets the fit check keep every expert resident
    assert_eq!(FLASH_NEXT.placement.expert_residency, ExpertResidency::Subset);
    assert_eq!(QWEN4_35B.placement.expert_residency, ExpertResidency::Auto);
}

#[test]
fn every_shipped_profile_states_the_decode_switches_its_kernel_set_compiles_in() {
    for profile in Catalog::shipped().profiles() {
        let stated = profile.decode.expect("a shipped profile states its decode switches");
        assert_eq!(stated, profile.compiled_kernel_set().unwrap().decode, "{}", profile.id);
        assert_eq!(profile.decode().unwrap(), stated);
    }
    // Flash-Next records as before; Qwen4 runs the side streams and the chain hc reads (paired A/Bs on the 5090)
    assert_eq!(FLASH_NEXT.decode, DecodeSwitches::OFF);
    assert_eq!(QWEN4_35B.decode, DecodeSwitches { side_streams: true, chain_gr: true });
    let text = include_str!("../profiles/qwen4-35b-sm120-32g.yaml");
    for (from, to) in [("side_streams: true", "side_streams: 1"), ("side_streams: true", "side_streams: true\n  x: 1")]
    {
        assert!(ModelProfile::parse(&text.replace(from, to)).is_err(), "{to}");
    }
}

#[test]
fn a_placement_section_is_bounded_and_strict() {
    for (from, to) in [
        ("warm_rate_mib_s: 1024", "warm_rate_mib_s: 0"),
        ("context_tokens: 262144", "context_tokens: 1024"),
        ("kv_quant: int8", "kv_quant: int16"),
        ("safety_margin_mib: 512", "safety_margin_mib: 999999"),
        ("expert_residency: auto", "expert_residency: everything"),
        (
            "expert_residency: auto",
            "expert_residency: auto
  path: x",
        ),
    ] {
        let text = include_str!("../profiles/qwen4-35b-sm120-32g.yaml").replace(from, to);
        assert!(ModelProfile::parse(&text).is_err(), "{to}");
    }
}

#[test]
fn the_placement_comes_from_the_profile_that_suits_the_host_and_the_operators_file_wins() {
    let host = MeasuredHost { compute_capability: (12, 0), vram_mib: 32_607, ram_gib: 125 };
    let shipped = Catalog::shipped();
    assert_eq!(shipped.placement_for(&QWEN4_35B, &[], host), QWEN4_35B.placement);
    assert_eq!(shipped.placement_for(&FLASH_NEXT, &[], host).expert_residency, ExpertResidency::Subset);
    let mut operator = Catalog::shipped();
    let text = include_str!("../profiles/qwen4-35b-sm120-32g.yaml")
        .replace("safety_margin_mib: 512", "safety_margin_mib: 1024")
        .replace("context_tokens: 262144", "context_tokens: 524288");
    operator.add(&text).unwrap();
    let chosen = operator.placement_for(&QWEN4_35B, &[], host);
    assert_eq!((chosen.safety_margin_mib, chosen.context_tokens), (1024, 524_288));
    // another host class takes its own profile; a host no profile suits keeps the compiled values
    let laptop = MeasuredHost { compute_capability: (8, 6), vram_mib: 16_384, ram_gib: 32 };
    assert_eq!(operator.placement_for(&QWEN4_35B, &[], laptop), QWEN4_35B.placement);
    let tiny = MeasuredHost { compute_capability: (8, 6), vram_mib: 4_096, ram_gib: 8 };
    assert_eq!(operator.placement_for(&QWEN4_35B, &[], tiny), QWEN4_35B.placement);
    // digests that the profile does not pin skip it
    assert_eq!(operator.placement_for(&QWEN4_35B, &["00"], host), QWEN4_35B.placement);
}

#[test]
fn the_display_is_held_on_only_when_the_operators_profile_says_so() {
    let host = MeasuredHost { compute_capability: (8, 6), vram_mib: 16_384, ram_gib: 32 };
    let mut catalog = Catalog::shipped();
    assert!(catalog.profiles().iter().all(|profile| profile.while_working == Default::default()));
    assert_eq!(catalog.while_working_for(&QWEN4_35B, &[], host), Default::default());
    let shipped = include_str!("../profiles/qwen4-35b-sm86-16g.yaml");
    let switch = "keep_display_on_and_block_idle_lock: false";
    for bad in ["keep_display_on_and_block_idle_lock: 1", "keep_screen_on: true"] {
        assert!(ModelProfile::parse(&shipped.replace(switch, bad)).is_err(), "{bad}");
    }
    catalog.add(&shipped.replace(switch, "keep_display_on_and_block_idle_lock: true")).unwrap();
    assert!(catalog.while_working_for(&QWEN4_35B, &[], host).keep_display_on_and_block_idle_lock);
}
