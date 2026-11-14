//! The cleanup documents of the adaptive proof and the assertions made once every teardown attempt was done.
use super::{
    AdaptiveClosed, AssertUnwindSafe, Baseline, InheritedKarArchive, KAR_MTP_PROFILE, MODEL_DIGEST, ModelBinding, Path,
    Value, bank_copies_json, catch_unwind, fivecase_runtime, json, resume_unwind, save, token_ids,
};

/// The owner wall profile as the artifacts record it.
pub(super) struct OwnerWall {
    pub(super) valid: bool,
    pub(super) error: Value,
    pub(super) rows: Value,
}

pub(super) fn owner_wall(
    profile: Result<[crate::qwen_forward::owner_wall_profile::Sample; 6], &'static str>,
) -> OwnerWall {
    let rows = profile.as_ref().ok().map(|samples| {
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
    OwnerWall { valid: profile.is_ok(), error: json!(profile.as_ref().err()), rows: json!(rows) }
}

/// The device state after the Context was closed: (synchronized, allocated bytes, Context closed).
pub(super) type DeviceState = (bool, usize, bool);

/// Everything the teardown produced, kept for the cleanup documents and the final assertions.
pub(super) struct TornDown {
    pub(super) closed: AdaptiveClosed,
    pub(super) device: DeviceState,
    pub(super) bank_copies: Option<Value>,
    pub(super) wall: OwnerWall,
}

/// The resident bank report, then the binding goes, then the owner wall profile is drained.
pub(super) fn finish_teardown(
    binding: ModelBinding,
    inherited: InheritedKarArchive,
    closed: AdaptiveClosed,
    device: DeviceState,
) -> TornDown {
    let bank_copies = bank_copies_json(&binding);
    drop((binding, inherited));
    let wall = owner_wall(crate::qwen_forward::owner_wall_profile::drain());
    TornDown { closed, device, bank_copies, wall }
}

/// The cleanup documents, written after every teardown attempt.
struct CleanupArtifacts<'a> {
    root: &'a Path,
    hardware: &'a Value,
    candidate: &'a std::thread::Result<fivecase_runtime::FiveCaseReport>,
    torn: &'a TornDown,
}

/// Write the cleanup documents, catching a failure so a primary generation failure is reported first.
pub(super) fn save_cleanup(
    root: &Path,
    hardware: &Value,
    candidate: &std::thread::Result<fivecase_runtime::FiveCaseReport>,
    torn: &TornDown,
) -> std::thread::Result<()> {
    let artifacts = CleanupArtifacts { root, hardware, candidate, torn };
    catch_unwind(AssertUnwindSafe(|| artifacts.save()))
}

fn cache_before(candidate: &std::thread::Result<fivecase_runtime::FiveCaseReport>) -> Option<Value> {
    candidate.as_ref().ok().map(|report| report.json_after_teardown()["cases"][0]["cache_before"].clone())
}

fn cache_after(candidate: &std::thread::Result<fivecase_runtime::FiveCaseReport>) -> Option<Value> {
    candidate
        .as_ref()
        .ok()
        .map(|report| report.json_after_teardown()["cases"].as_array().unwrap().last().unwrap()["cache_after"].clone())
}

impl CleanupArtifacts<'_> {
    fn owner_wall_json(&self) -> Value {
        let (candidate, wall) = (self.candidate, &self.torn.wall);
        json!({"schema":1,"valid":wall.valid,
            "error":wall.error,"rows":wall.rows,
            "metadata":self.hardware,"owner_output_directory":self.root,
            "cache_before":cache_before(candidate),
            "cache_after":cache_after(candidate),
            "scope":"six fixed producer categories during actual owner generation; excludes loading, preload and \
                helper",
            "drained_after_all_attempted_teardown":true,
            "counts":"attempted mixed scalar/group/role/drain invocations, including errors; not products or tokens",
            "clock":"inclusive CPU owner wall with existing completion waits; not GPU service time",
            "nested_totals_not_additive":true,"complete_request_accounting":false,
            "overhead":"one Instant pair and bounded TLS accounting per armed invocation; diagnostic run has \
                instrumentation overhead",
            "additional_cuda_calls":0,"additional_tensor_reads":0,
            "performance_acceptance":false})
    }

    fn cleanup_json(&self) -> Value {
        let (closed, (synchronized, allocated, context_closed)) = (&self.torn.closed, self.torn.device);
        let (moe, dense) = (&closed.moe, &closed.dense);
        json!({"oracle_disabled":closed.disabled,"moe_closed":closed.moe_closed,"dense_closed":closed.dense_closed,
            "synchronized":synchronized,"allocated":allocated,"context_closed":context_closed,
            "generation_succeeded":self.candidate.is_ok(),
            "actual_strata_adaptive":moe.adaptive.0,"actual_shared_permanent":moe.shared.0,
            "actual_retained_scratch":dense.retained_scratch,
            "actual_routed_resident_queue_completions":moe.resident_queue.json,
            "actual_reused_output_completions":moe.output_reuse.json,
            "actual_ephemeral_gpu_completions":moe.ephemeral.json,
            "actual_queued_shared_tail_rows":moe.shared_tail.json,
            "actual_mtp_input_completions":moe.mtp_input.json,
            "actual_compact_head_completions":closed.compact_head.json,
            "actual_gr_batch_inject_completions":dense.gr_batch.json,
            "actual_router_scratch_rows":dense.router_rows,"actual_router_scratch_reuses":dense.router_reuses})
    }

    fn save(&self) {
        save(self.root, "OWNER-WALL.json", &self.owner_wall_json());
        if let Some(copies) = &self.torn.bank_copies {
            save(self.root, "BANK-COPIES.json", copies);
        }
        save(self.root, "CLEANUP.json", &self.cleanup_json());
    }
}

/// The primary generation failure first, then a failed cleanup document; otherwise the report.
pub(super) fn resume_failures<T>(primary: std::thread::Result<T>, secondary: std::thread::Result<()>) -> T {
    let value = match primary {
        Ok(value) => value,
        Err(primary) => resume_unwind(primary),
    };
    if let Err(secondary) = secondary {
        resume_unwind(secondary);
    }
    value
}

/// Every teardown step succeeded, nothing stays allocated and the witnesses are consistent.
fn assert_clean_and_witnessed(torn: &TornDown) {
    let (closed, wall) = (&torn.closed, &torn.wall);
    let (synchronized, allocated, context_closed) = torn.device;
    assert!(closed.disabled && closed.moe_closed && closed.dense_closed && synchronized);
    assert_eq!(allocated, 0);
    assert!(context_closed);
    assert!(wall.valid, "actual owner wall profile drain failed");
    assert!(closed.moe.adaptive.1, "actual adaptive slot/cadence/occurrence witness invalid");
    assert!(closed.moe.shared.1, "actual adaptive shared permanent role witness missing");
    // Quality assertions follow every attempted teardown and preserve a primary
    // generation panic/error. There is no Native call or historical timing ratio.
    assert!(closed.moe.resident_queue.positive, "actual completed resident queue+packet handoff did not execute");
    assert!(closed.moe.output_reuse.positive, "actual reused whole-output bank did not execute");
    assert!(closed.moe.ephemeral.positive, "actual ephemeral GPU triplet handoff did not execute");
    assert!(closed.dense.gr_batch.positive, "actual retained GR batch injection did not complete");
    assert!(closed.compact_head.positive, "actual compact full-vocabulary head did not complete");
    assert!(closed.moe.mtp_input.positive, "actual completed MTP input queue was not executed");
    assert!(closed.moe.shared_tail.positive, "actual queued target shared tail was not executed");
    assert!(closed.dense.router_reused, "actual router scratch was not reused");
    assert!(closed.dense.retained_scratch_valid, "actual retained scratch owner rows absent");
}

/// Whether the first case equals the retained Native IDs, text, finish reason and usage.
fn case1_native_parity(five_json: &Value, baseline: &Baseline) -> bool {
    let first = &five_json["cases"][0];
    assert_eq!(token_ids(&first["input_token_ids"]), baseline.input_ids);
    token_ids(&first["output_token_ids"]) == baseline.output_ids
        && first["text"].as_str() == Some(baseline.text.as_str())
        && first["finish_reason"] == json!("Length")
        && first["usage"] == json!({"input_tokens":202,"output_tokens":32,"reused_input_tokens":0})
}

fn quality_json(hardware: &Value, driver_version: &Value, allocated: usize, parity: bool) -> Value {
    json!({"case1_retained_native_parity":parity,
        "quality_against_original17":null,"requires_matching_original_five":true,
        "changed_owner_policy":"incremental-capture-strata-adaptive-4-96-CPU-miss-event-shared192-gdn-journal-\
            qk40960-qsa108544",
        "spill_floor_bytes":1073741824u64,"actual_cuda_driver_version":driver_version,
        "model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,"hardware":hardware,
        "allocated":allocated,"cleanup_complete":true,"same_request_case1":true,
        "cache_state":"no replayed helper; actual per-case before/after counters; same loaded owners but fresh \
            target/draft each request",
        "GateC":false,"GateD":false,"performance_acceptance":false,"HTTP_endagent_speed_claim":false,
        "longcontext_170K":false})
}

/// The final judgement once every teardown attempt was made: the documents, the assertions and the parity.
pub(super) fn judge(
    candidate: &fivecase_runtime::FiveCaseReport,
    torn: &TornDown,
    (root, hardware, baseline): (&Path, &Value, &Baseline),
    driver_version: &Value,
) {
    let five_json = candidate.json_after_teardown();
    save(root, "FIVE-CASE.json", &five_json);
    assert_clean_and_witnessed(torn);
    candidate.assert_after_teardown();
    let parity = case1_native_parity(&five_json, baseline);
    save(root, "QUALITY.json", &quality_json(hardware, driver_version, torn.device.1, parity));
    assert!(parity, "case1 differs from retained actual Native IDs/text/Length/Usage");
    eprintln!("PUBLIC five cases completed allocated=0 case1_native_parity=true paired_original_pending=true");
}
