//! Configured five PUBLIC cases on one actual Strata adaptive cache owner.
//! No Native inference replay; original paired quality/timing remains separately required.
use super::*;

#[test]
#[ignore = "ROOT five public requests on one admitted owner; paired Original required"]
fn pinned_five_public_cases_strata_adaptive_slots() {
    assert_eq!(env::var("LELEKA_STRA169_RUN_PUBLIC_CANDIDATE_ONLY").as_deref(), Ok("yes"));
    let baseline = baseline();
    let hardware = metadata();
    let root = path("LELEKA_STRA169_PAIR_OUTPUT");
    assert!(root.is_absolute() && !root.exists());
    assert_eq!(root.parent().unwrap().canonicalize().unwrap(), root.parent().unwrap());
    std::fs::create_dir(&root).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
    // One configured owner load and five fresh public sessions; no component
    // or Native inference replay is performed by this entry.
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD").unwrap().parse().unwrap();
    assert!((3..=1048576).contains(&fd));
    // Observation only. Missing/invalid inherited FD defers capture refusal;
    // the original later InheritedKarArchive gate remains authoritative.
    let observed_kar = std::fs::File::open(format!("/proc/self/fd/{fd}")).ok();
    let shard0_started = Instant::now();
    let (shard0, expert_capture) = Qwen4ExpArtifact::open_shard0_with_expert_capture_incremental(
        &path("LELEKA_STRA169_IQ3S_SHARD0"),
        SHARD0,
        observed_kar.as_ref(),
    )
    .expect("pinned shard0 failed");
    let shard0_digest_capture_ns = shard0_started.elapsed().as_nanos();
    drop(observed_kar);
    let shard1 = VerifiedGgufFile::open(&path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1).expect("pinned shard1 failed");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact failed");
    let m = artifact.tokenizer();
    let tokenizer =
        Tokenizer::from_vocabulary(&m.model, &m.pre, m.tokens.clone(), m.merges.clone(), m.token_types.clone())
            .expect("actual pinned tokenizer failed");
    let eos = *m.special_ids.get("tokenizer.ggml.eos_token_id").unwrap();
    let (req, ids, canonical) = request(&tokenizer);
    assert_eq!(ids, baseline.input_ids);
    assert_eq!(ids.len(), 202);
    save(
        &root,
        "BASELINE-ADMISSION.json",
        &json!({"baseline_sha256":BASELINE_SHA,"retained_run":"24993ad2-9c7c-4a90-bfac-3e6e0b5685c1","retained_source_sha256":"ea8b6183c4f9bb5851054f908913d87b06c896c6408e8b737b97da77e3aba7e1","actual_baseline_phase":"warm","model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,"renderer_source_sha256":sha(include_bytes!("../../../../crates/gateway-text/src/prompt.rs")),"framed_ids_match":true,"context_tokens":262144,"temperature_milli":0,"max_output_tokens":CAP,"historical_timing_used":false,"baseline_campaign_succeeded":false}),
    );
    save(&root, "PUBLIC-REQUEST.json", &canonical);
    save(
        &root,
        "FRAME.json",
        &json!({"renderer_source_sha256":sha(include_bytes!("../../../../crates/gateway-text/src/prompt.rs")),"framed_prompt":req.prompt,"framed_prompt_sha256":sha(req.prompt.as_bytes()),"input_token_ids":ids,"framed_count":ids.len(),"model_digest":MODEL_DIGEST,"max_output_tokens":CAP,"temperature_milli":0}),
    );
    let inherited =
        InheritedKarArchive::open(fd, path("LELEKA_STRA169_KAR_PROVENANCE")).expect("inherited sealed KAR failed");
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &path("LELEKA_STRA169_MTP_PACK"),
        &path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual KAR MTP binding failed");
    let mut profile_file = OpenOptions::new()
        .read(true)
        .custom_flags(0x20000)
        .open(path("LELEKA_STRA169_EXPERT_PROFILE"))
        .expect("ROOT pinned STRP profile required");
    assert!(profile_file.metadata().unwrap().is_file());
    assert_eq!(profile_file.metadata().unwrap().len(), 196_632);
    let mut profile_bytes = Vec::new();
    profile_bytes.try_reserve_exact(196_632).expect("bounded profile allocation failed");
    Read::by_ref(&mut profile_file).take(196_633).read_to_end(&mut profile_bytes).unwrap();
    assert_eq!(profile_bytes.len(), 196_632);
    crate::qwen_forward::moe_weight_cache::validate_ranked_profile(&profile_bytes)
        .expect("pure pinned profile admission failed before Driver");
    // Selected fresh binding only, before Driver/profile/session publication.
    let bank_started = Instant::now();
    let bank_admission = binding
        .adopt_resident_expert_capture(expert_capture)
        .expect("actual resident expert RAM bank admission failed");
    let bank_load_ns = bank_started.elapsed().as_nanos();
    let r = bank_admission;
    save(
        &root,
        "BANK-ADMISSION.json",
        &json!({"load_ns":bank_load_ns,"shard0_digest_capture_ns":shard0_digest_capture_ns,"source_transport":"same-fd-full-sha-opaque-capture","report":json!({"source_bytes":r.source_bytes,"charged_bytes":r.charged_bytes,"bank_count":r.bank_count,"source_cap_bytes":r.source_cap_bytes,"observed_mem_available_bytes":r.observed_mem_available_bytes,"future_headroom_bytes":r.future_headroom_bytes,"shard0_sha256_bytes":r.shard0_sha256,"completed_logical_copy_spans":r.copied_spans,"completed_logical_copy_bytes":r.copied_bytes,"disk_io_claim":false,"raw_bytes_only_not_finite_certificate":true})}),
    );
    // Reuse the already verified bound tokenizer; no long request or Native inference.
    let driver = Driver::load().expect("actual CUDA driver failed");
    let driver_version = driver.version();
    let device = driver.device(0).unwrap();
    let context = Rc::new(device.create_context(DEVICE_BUDGET).unwrap());
    let output = OutputStage::load_compact(&binding, context.as_ref()).unwrap();
    let mut kar = KarPleCache::new(context.as_ref(), binding.kar_ple_binding().unwrap()).unwrap();
    // Profile admission observes all eager Dense/QSA/router and MTP owners.
    let dense = DenseWeightCache::new_qsa_selected_router_gr_batch_qk_attention_mtp_journal(&binding, context.as_ref())
        .unwrap();
    let preload_started = Instant::now();
    let mut moe =
        MoeWeightCache::new_native_strata_adaptive_shared_permanent(&binding, context.as_ref(), &profile_bytes)
            .unwrap();
    let preload_ns = preload_started.elapsed().as_nanos();
    drop(profile_file);
    drop(profile_bytes);
    // Already qualified DirectDown/components are not replayed. Every case
    // gets a fresh target/draft; one genuine weight/cache owner load is shared.
    let candidate = catch_unwind(AssertUnwindSafe(|| {
        let mut inputs = Inputs {
            binding: &binding,
            output: &output,
            kar: &mut kar,
            moe: &mut moe,
            dense: &dense,
            tokenizer: &tokenizer,
            context: &context,
            eos,
            shared: Shared { ready: AtomicBool::new(true), shutdown: AtomicBool::new(false), active: Mutex::new(None) },
        };
        crate::qwen_forward::owner_wall_profile::arm().expect("actual owner wall profile admission failed");
        let (case_manifest, case_manifest_sha) = inputs.prepare_five_public_frames();
        fivecase_runtime::run_on_loaded_with_policy(
            &mut inputs,
            &case_manifest,
            &case_manifest_sha,
            "strata-adaptive-4-96-native-resident-CPU-miss-event-shared192-gdn-journal-incremental-capture",
        )
    }));
    let disabled = crate::qwen_forward::oracle_capture::disable(&output);
    let shared_tail_rows = moe.test_shared_tail_witness();
    let resident_queue_completions = moe.test_routed_resident_queue_completions();
    let output_reuse_completions = moe.test_routed_output_reuse_completions();
    let ephemeral_completions = moe.test_ephemeral_routed_completions();
    let adaptive_witness = moe.strata_adaptive_witness(&binding);
    let shared_witness = moe.strata_adaptive_shared_witness();
    let adaptive_json = adaptive_witness.as_ref().ok().map(|w| json!({
        "policy":"strata-frequency-slots-4-96-gain1.5-decay0.7",
        "initial_slots":w.initial_slots,"resident_slots":w.resident_slots,
        "pending_swaps":w.pending_swaps,"verified_windows":w.verified_windows,
        "routed_occurrences":w.routed_occurrences,"resident_occurrences":w.resident_occurrences,
        "cpu_occurrences":w.cpu_occurrences,"cpu_occurrences_metric":"nonresident eligibility, including ephemeral GPU share; not executed CPU count","preload_upload_bytes":w.preload_upload_bytes,
        "completed_swap_upload_bytes":w.completed_swap_upload_bytes,"completed_swaps":w.completed_swaps,
        "raw_slot_bytes":w.raw_slot_bytes,"preload_ns":preload_ns,
        "physical_layout":"three-whole-raw-Gate-Up-Down-owners-per-slot",
        "native_ephemeral_pcie_share_ported":false,"normal_defaults_changed":false
    }));
    let role_names =
        ["routed_gate", "routed_up", "routed_down", "shared_gate", "shared_up", "shared_down", "shared_scalar"];
    let shared_json = shared_witness.as_ref().ok().map(|w| json!({
        "descriptors":w.descriptors,"bytes":w.bytes,
        "roles":w.roles.iter().enumerate().map(|(i,c)| json!({"role":role_names[i],
            "hits":c.hits,"fills":c.fills,"source_read_bytes":c.source_read_bytes,
            "upload_bytes":c.upload_bytes,"evictions":c.evictions,"eviction_bytes":c.eviction_bytes})).collect::<Vec<_>>(),
        "preload_roles":w.preload_roles.iter().enumerate().map(|(i,c)| json!({"role":role_names[i],
            "hits":c.hits,"fills":c.fills,"source_read_bytes":c.source_read_bytes,
            "upload_bytes":c.upload_bytes,"evictions":c.evictions,"eviction_bytes":c.eviction_bytes})).collect::<Vec<_>>(),
        "request_roles":w.request_roles.iter().enumerate().map(|(i,c)| json!({"role":role_names[i],
            "hits":c.hits,"fills":c.fills,"source_read_bytes":c.source_read_bytes,
            "upload_bytes":c.upload_bytes,"evictions":c.evictions,"eviction_bytes":c.eviction_bytes})).collect::<Vec<_>>(),
        "inclusive_hits":w.inclusive_hits,"inclusive_misses":w.inclusive_misses,
        "inclusive_source_read_bytes":w.inclusive_source_read_bytes,
        "inclusive_upload_bytes":w.inclusive_upload_bytes,"inclusive_eviction_bytes":w.inclusive_eviction_bytes,
        "successful_bytes_reconcile":w.successful_bytes_reconcile,
        "adaptive_raw_slot_traffic_reported_separately":true,
        "counter_scope":"actual-shared-quartets; routed role fields exclude adaptive raw slots"
    }));
    let mtp_input_completions = moe.test_mtp_input_completions();
    let moe_closed = moe.close();
    let router_rows = dense.test_router_witness();
    let gr_batch_completions = dense.test_gr_batch_completions();
    let retained_scratch_witness = dense.test_retained_scratch_witness();
    let dense_closed = dense.close();
    drop(kar);
    let compact_head_completions = output.test_compact_completions();
    drop(output);
    let synchronized = context.synchronize();
    let allocated = context.allocated_bytes();
    let closed = match Rc::try_unwrap(context) {
        Ok(c) => Some(c.close()),
        Err(c) => {
            drop(c);
            None
        }
    };
    let bank_after = binding.resident_expert_source_report();
    drop(binding);
    drop(inherited);
    let owner_wall_profile = crate::qwen_forward::owner_wall_profile::drain();
    let cleanup_artifact = catch_unwind(AssertUnwindSafe(|| {
        let profile_rows = owner_wall_profile.as_ref().ok().map(|samples| {
            samples
                .iter()
                .map(|sample| {
                    json!({
                        "label":sample.label,"attempted_scope_count":sample.count,
                        "inclusive_owner_wall_ns":sample.total_ns,"max_scope_ns":sample.max_ns
                    })
                })
                .collect::<Vec<_>>()
        });
        save(
            &root,
            "OWNER-WALL.json",
            &json!({"schema":1,"valid":owner_wall_profile.is_ok(),
                "error":owner_wall_profile.as_ref().err(),"rows":profile_rows,
                "metadata":hardware,"owner_output_directory":root,
                "cache_before":candidate.as_ref().ok().map(|report|report.json_after_teardown()["cases"][0]["cache_before"].clone()),
                "cache_after":candidate.as_ref().ok().map(|report|report.json_after_teardown()["cases"].as_array().unwrap().last().unwrap()["cache_after"].clone()),
                "scope":"six fixed producer categories during actual owner generation; excludes loading, preload and helper",
                "drained_after_all_attempted_teardown":true,
                "counts":"attempted mixed scalar/group/role/drain invocations, including errors; not products or tokens",
                "clock":"inclusive CPU owner wall with existing completion waits; not GPU service time",
                "nested_totals_not_additive":true,"complete_request_accounting":false,
                "overhead":"one Instant pair and bounded TLS accounting per armed invocation; diagnostic run has instrumentation overhead",
                "additional_cuda_calls":0,"additional_tensor_reads":0,
                "performance_acceptance":false}),
        );
        if let Ok(Some(r)) = bank_after {
            save(
                &root,
                "BANK-COPIES.json",
                &json!({"source_bytes":r.source_bytes,"charged_bytes":r.charged_bytes,"bank_count":r.bank_count,"source_cap_bytes":r.source_cap_bytes,"observed_mem_available_bytes":r.observed_mem_available_bytes,"future_headroom_bytes":r.future_headroom_bytes,"shard0_sha256_bytes":r.shard0_sha256,"completed_logical_copy_spans":r.copied_spans,"completed_logical_copy_bytes":r.copied_bytes,"disk_io_claim":false,"raw_bytes_only_not_finite_certificate":true}),
            );
        }
        save(
            &root,
            "CLEANUP.json",
            &json!({"oracle_disabled":disabled.is_ok(),"moe_closed":moe_closed.is_ok(),"dense_closed":dense_closed.is_ok(),"synchronized":synchronized.is_ok(),"allocated":allocated,"context_closed":matches!(&closed,Some(Ok(()))),"generation_succeeded":candidate.is_ok(),"actual_strata_adaptive":adaptive_json,"actual_shared_permanent":shared_json,"actual_retained_scratch":retained_scratch_witness.as_ref().ok().map(|(bytes,rows)| json!({"bytes":bytes,"completed_qsa_rows":rows})),"actual_routed_resident_queue_completions":resident_queue_completions,"actual_reused_output_completions":output_reuse_completions,"actual_ephemeral_gpu_completions":ephemeral_completions.as_ref().ok(),"actual_queued_shared_tail_rows":shared_tail_rows,"actual_mtp_input_completions":mtp_input_completions,"actual_compact_head_completions":compact_head_completions,"actual_gr_batch_inject_completions":gr_batch_completions,"actual_router_scratch_rows":router_rows.as_ref().ok(),"actual_router_scratch_reuses":router_rows.as_ref().ok().map(|rows| rows.saturating_sub(1))}),
        );
    }));
    let candidate = match candidate {
        Ok(value) => value,
        Err(primary) => resume_unwind(primary),
    };
    if let Err(secondary) = cleanup_artifact {
        resume_unwind(secondary);
    }
    let five_json = candidate.json_after_teardown();
    save(&root, "FIVE-CASE.json", &five_json);
    assert!(disabled.is_ok() && moe_closed.is_ok() && dense_closed.is_ok() && synchronized.is_ok());
    assert_eq!(allocated, 0);
    assert!(matches!(closed, Some(Ok(()))));
    assert!(owner_wall_profile.is_ok(), "actual owner wall profile drain failed");
    assert!(
        adaptive_witness.as_ref().is_ok_and(|w| w.initial_slots > 0
            && w.resident_slots <= w.initial_slots
            && w.pending_swaps <= 96
            && w.verified_windows > 0
            && w.routed_occurrences > 0
            && w.resident_occurrences.checked_add(w.cpu_occurrences) == Some(w.routed_occurrences)
            && w.preload_upload_bytes > 0
            && w.raw_slot_bytes <= 24 * 1024 * 1024 * 1024),
        "actual adaptive slot/cadence/occurrence witness invalid"
    );
    assert!(
        shared_witness
            .as_ref()
            .is_ok_and(|w| w.descriptors == 192
                && w.roles[3..].iter().all(|role| role.evictions == 0 && role.eviction_bytes == 0)),
        "actual adaptive shared permanent role witness missing"
    );
    // Quality assertions follow every attempted teardown and preserve a primary
    // generation panic/error. There is no Native call or historical timing ratio.
    assert!(resident_queue_completions > 0, "actual completed resident queue+packet handoff did not execute");
    assert!(output_reuse_completions > 0, "actual reused whole-output bank did not execute");
    assert!(ephemeral_completions.is_ok_and(|count| count > 0), "actual ephemeral GPU triplet handoff did not execute");
    assert!(gr_batch_completions > 0, "actual retained GR batch injection did not complete");
    assert!(compact_head_completions > 0, "actual compact full-vocabulary head did not complete");
    assert!(mtp_input_completions > 0, "actual completed MTP input queue was not executed");
    assert!(shared_tail_rows > 0, "actual queued target shared tail was not executed");
    assert!(router_rows.as_ref().is_ok_and(|rows| *rows > 1), "actual router scratch was not reused");
    assert!(
        retained_scratch_witness.is_ok_and(|(bytes, rows)| bytes == 149504 && rows > 1),
        "actual retained scratch owner rows absent"
    );
    candidate.assert_after_teardown();
    let first = &five_json["cases"][0];
    assert_eq!(token_ids(&first["input_token_ids"]), baseline.input_ids);
    let parity = token_ids(&first["output_token_ids"]) == baseline.output_ids
        && first["text"].as_str() == Some(baseline.text.as_str())
        && first["finish_reason"] == json!("Length")
        && first["usage"] == json!({"input_tokens":202,"output_tokens":32,"reused_input_tokens":0});
    save(
        &root,
        "QUALITY.json",
        &json!({"case1_retained_native_parity":parity,
        "quality_against_original17":null,"requires_matching_original_five":true,
        "changed_owner_policy":"incremental-capture-strata-adaptive-4-96-CPU-miss-event-shared192-gdn-journal-qk40960-qsa108544",
        "spill_floor_bytes":1073741824u64,"actual_cuda_driver_version":driver_version,
        "model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,"hardware":hardware,
        "allocated":allocated,"cleanup_complete":true,"same_request_case1":true,
        "cache_state":"no replayed helper; actual per-case before/after counters; same loaded owners but fresh target/draft each request",
        "GateC":false,"GateD":false,"performance_acceptance":false,"HTTP_endagent_speed_claim":false,"longcontext_170K":false}),
    );
    assert!(parity, "case1 differs from retained actual Native IDs/text/Length/Usage");
    eprintln!("PUBLIC five cases completed allocated=0 case1_native_parity=true paired_original_pending=true");
}
