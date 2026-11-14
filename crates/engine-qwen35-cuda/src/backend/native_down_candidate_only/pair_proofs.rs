//! The four PUBLIC candidate proofs: they differ in the caches they load, in what they generate and in what
//! they conclude; the owner, the teardown and the artifacts are shared (`native_down_pair_run.rs`).
use super::{
    Arm, BASELINE_SHA, Baseline, CAP, Check, DenseWeightCache, EvaluationExecution, Finish, FinishReason,
    KAR_MTP_PROFILE, MODEL_DIGEST, ModelBinding, MoeFacts, MoeWeightCache, Owner, Proof, QwenForward, QwenSession, Rc,
    RunCtx, Value, cache_json, candidate_windows, fivecase_runtime, json, merged, save, token_ids, with_counters,
};
use crate::qwen_forward::moe_expert::LoadedArms;
use crate::qwen_forward::moe_weight_cache::LearnedMainWitness;
use fivecase_runtime::FiveCaseReport;

const METADATA_CAP: usize = 16 * 1024 * 1024;
const CASE_STATE: &str = "no replayed helper; actual per-case before/after counters; \
    same loaded owners but fresh target/draft each request";
const DIRECT_STATE: &str = "fresh target+draft sessions after original-first changed direct Down layer0 helper; \
    helper-warmed kernel/module/L0 scratch/KAR row-source/MoE expert-cache; actual generation cache_before \
    measured after that helper; ranked prefix/preload separately reported, not cold hardware";
const DIRECT_PHASE: &str = "candidate-only-new-slowpaths-fixed-draft-selected-QSA-queued-target-shared-tail-\
    pinned-profile-spill-router-scratch";

fn pinned_facts(moe: &MoeWeightCache<'_>, preload_ns: u128) -> MoeFacts {
    let witness = moe.test_profile_witness();
    let json = witness.as_ref().ok().map(|w| {
        json!({
            "profile_sha256":"8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf",
            "complete_pinned_experts":w.prefix,"pinned_bytes":w.pinned_bytes,"spill_bytes":w.spill_bytes,
            "post_preload_source_read_bytes_including_shared":w.post_preload_read_bytes,
            "post_preload_upload_bytes_including_shared":w.post_preload_upload_bytes,
            "spill_reserve":w.spill_reserve,"largest_triplet":w.largest_triplet,
            "metadata_bytes":w.metadata_bytes,"main_slot_limit":w.main_slot_limit,
            "fixed_resident_upload_bytes_before_profile":w.fixed_resident_upload_bytes,
            "pinned_hits":w.pinned_hits,"spill_hits":w.spill_hits,
            "spill_misses":w.spill_misses,"preload_read_bytes":w.preload_read_bytes,
            "preload_upload_bytes":w.preload_upload_bytes,"preload_ns":preload_ns,
            "preload_in_generation_timing":false,"normal_defaults_changed":false
        })
    });
    let ok = witness.is_ok_and(|w| w.prefix > 0 && w.pinned_hits > 0 && w.metadata_bytes <= METADATA_CAP);
    MoeFacts { json, checks: vec![(ok, "actual bounded pinned profile owner/hit witness missing")] }
}
fn learned_json(w: &LearnedMainWitness, shared_valid: bool, preload_ns: u128) -> Value {
    json!({
        "policy":"learned-main-lru-shared192", "routed_matrices":w.routed_matrices,
        "routed_bytes":w.routed_bytes,"shared_matrices":w.shared_matrices,"shared_bytes":w.shared_bytes,
        "main_bytes":w.main_bytes,"main_slot_limit":w.main_slot_limit,"metadata_bytes":w.metadata_bytes,
        "historical_prefix":w.historical_prefix,"historical_routed_preload_bytes":w.historical_routed_preload_bytes,
        "age":w.age,"preload_ns":preload_ns,"normal_defaults_changed":false,
        "shared_witness_valid":shared_valid
    })
}
fn learned_facts(moe: &MoeWeightCache<'_>, binding: &ModelBinding, preload_ns: u128) -> MoeFacts {
    let witness = moe.learned_main_witness(binding);
    let shared = moe.shared_permanent_witness();
    let json = witness.as_ref().ok().map(|w| learned_json(w, shared.is_ok(), preload_ns));
    let ok =
        witness.is_ok_and(|w| w.routed_matrices > 0 && w.shared_matrices == 192 && w.metadata_bytes <= METADATA_CAP);
    let checks = vec![
        (ok, "actual learned main owner witness missing"),
        (shared.is_ok(), "actual shared owner role witness missing"),
    ];
    MoeFacts { json, checks }
}

/// The candidate-only proof: the changed direct Down packet proof, then one candidate arm
/// against the retained Native arm.
pub(super) struct DirectDown;
pub(super) struct Direct {
    arm: Arm,
    /// The teardown assertion of the loaded direct Down report.
    down: Option<Box<dyn FnOnce()>>,
}
fn direct_parity(arm: &Arm, baseline: &Baseline) -> bool {
    arm.measurement.output_token_ids == baseline.output_ids
        && arm.text == baseline.text
        && matches!(arm.reason, FinishReason::Length)
        && arm.usage.input_tokens == 202
        && arm.usage.output_tokens == 32
        && arm.usage.reused_input_tokens == 0
}
fn direct_head_json(f: &Finish<Direct>, parity: bool, ids_len: usize) -> Value {
    json!({"scope":"one fresh candidate owner generation compared with retained completed actual Native arm; \
        excludes historical paired timing","baseline_sha256":BASELINE_SHA,"model_digest":MODEL_DIGEST,
        "profile":KAR_MTP_PROFILE,"hardware":f.hardware,"actual_cuda_driver_version":f.driver_version,
        "context_tokens":262144,"framed_tokens":ids_len,"output_cap":CAP,"same_request_token_ids":true,
        "greedy_output_ids_text_finish_usage_equal":parity,"actual_pinned_profile":f.td.head.facts.json})
}
fn direct_tail_json(f: &Finish<Direct>, offered: usize, accepted: usize) -> Value {
    let m = &f.report.arm.measurement;
    json!({"actual_mtp_offered":offered,"actual_non_eos_drafts_accepted":accepted,"completed":m.completed,
        "terminal_published":m.terminal_published,"retained_prefix_tokens":m.retained_prefix_tokens,
        "cache_state":DIRECT_STATE,"historical_speed_ratio":null,"GateC":false,"GateD":false,
        "HTTP_endagent_speed_claim":false,"longcontext_170K":false,"allocated":f.td.allocated,
        "cleanup_complete":true})
}
impl Proof for DirectDown {
    type Report = Direct;
    fn dense<'c>(&self, binding: &ModelBinding, context: &'c leleka_cuda_driver::Context<'_>) -> DenseWeightCache<'c> {
        DenseWeightCache::new_qsa_selected_router_gr_batch(binding, context).unwrap()
    }
    fn moe<'c>(
        &self,
        binding: &ModelBinding,
        context: &'c leleka_cuda_driver::Context<'_>,
        profile: &[u8],
    ) -> MoeWeightCache<'c> {
        MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input(
            binding, context, profile,
        )
        .unwrap()
    }
    fn generate<'ctx>(&self, owner: &mut Owner<'ctx, '_>, run: &RunCtx<'_, 'ctx>) -> Direct {
        // Only the changed direct Down proof shares this model load.
        // The unchanged, previously qualified GDN helper is not repeated.
        let mut session = QwenSession::for_binding_on_shared_device(run.binding, Rc::clone(run.context));
        let arms = LoadedArms {
            binding: run.binding,
            context: run.context,
            session: &mut session,
            kar: &mut owner.kar,
            cache: &mut owner.moe,
            dense: &owner.dense,
        };
        let down = QwenForward::test_direct_down_on_loaded(arms)
            .expect("actual original-first direct Down packet proof failed");
        drop(session);
        let execution = EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr;
        let arm = owner.armed_inputs(run).arm(&run.case.req, &run.case.ids, execution, DIRECT_PHASE);
        Direct { arm, down: Some(Box::new(move || down.assert_after_teardown())) }
    }
    fn moe_facts(&self, moe: &MoeWeightCache<'_>, _binding: &ModelBinding, preload_ns: u128) -> MoeFacts {
        pinned_facts(moe, preload_ns)
    }
    fn cache_bounds(report: &Direct) -> (Value, Value) {
        (cache_json(report.arm.measurement.cache_before), cache_json(report.arm.measurement.cache_after))
    }
    fn record(&self, root: &std::path::Path, report: &Direct) -> Value {
        let json = report.arm.json("candidate-only", "integer-gu-native-down-retained-gr256-kv-only");
        save(root, "CANDIDATE.json", &json);
        json
    }
    fn after_teardown(&self, report: &mut Direct) {
        (report.down.take().expect("loaded direct Down report missing"))();
    }
    fn conclude(&self, f: Finish<Direct>) {
        let arm = &f.report.arm;
        let (offered, accepted) = candidate_windows(arm);
        let parity = direct_parity(arm, &f.baseline);
        let head = direct_head_json(&f, parity, f.case.ids.len());
        let quality = with_counters(merged(head, direct_tail_json(&f, offered, accepted)), &f.td);
        save(&f.root, "QUALITY.json", &quality);
        assert!(arm.measurement.completed && arm.measurement.terminal_published);
        assert_eq!(arm.measurement.retained_prefix_tokens, 0);
        assert!(offered > 0 && accepted > 0, "actual candidate must offer and accept MTP drafts");
        assert!(parity, "candidate differs from retained actual Native output/finish/Usage");
        eprintln!(
            "PUBLIC candidate-only framed={} output={} offered={offered} accepted={accepted} parity=true allocated=0 \
             historical_speed_ratio=null",
            f.case.ids.len(),
            arm.measurement.output_token_ids.len()
        );
    }
}

/// The constructor name is 118 characters: it only fits a line of the limit when it starts at column 0.
#[rustfmt::skip]
fn resident_moe<'c>(
    binding: &ModelBinding,
    context: &'c leleka_cuda_driver::Context<'_>,
    profile: &[u8],
) -> MoeWeightCache<'c> {
    MoeWeightCache::new_profile_shared_permanent_learned_main_lru(
        binding, context, profile,
    )
    .unwrap()
}

/// Which owner policy the five public requests run on.
#[derive(Clone, Copy)]
pub(super) enum Kind {
    OneLoadedOwner,
    RetainedQkQsa,
    ResidentOwners,
}
pub(super) struct FiveCase(pub(super) Kind);
impl FiveCase {
    /// The policy the owner reports; `None` is the default of `fivecase_runtime`.
    fn run_policy(&self) -> Option<&'static str> {
        match self.0 {
            Kind::OneLoadedOwner => None,
            Kind::RetainedQkQsa => Some("integer-gr256-streamed-spill-retained-qk40960-qsa108544"),
            Kind::ResidentOwners => {
                Some("integer-gr256-resident-owners-learned-main-shared192-gdn-journal-incremental-capture")
            }
        }
    }
    fn changed_owner_policy(&self) -> &'static str {
        match self.0 {
            Kind::OneLoadedOwner => "digest-capture-queued-input-compact-head-GR-batch-1GiB-reusable-spill-floor",
            Kind::RetainedQkQsa => {
                "digest-capture-queued-input-compact-head-GR-batch-1GiB-spill-retained-qk40960-qsa108544"
            }
            Kind::ResidentOwners => "incremental-capture-learned-main-shared192-gdn-journal-qk40960-qsa108544",
        }
    }
    fn quality_json(&self, f: &Finish<FiveCaseReport>, parity: bool) -> Value {
        json!({"case1_retained_native_parity":parity,
            "quality_against_original17":null,"requires_matching_original_five":true,
            "changed_owner_policy":self.changed_owner_policy(),
            "spill_floor_bytes":1073741824u64,"actual_cuda_driver_version":f.driver_version,
            "model_digest":MODEL_DIGEST,"profile":KAR_MTP_PROFILE,"hardware":f.hardware,
            "allocated":f.td.allocated,"cleanup_complete":true,"same_request_case1":true,
            "cache_state":CASE_STATE,
            "GateC":false,"GateD":false,"performance_acceptance":false,"HTTP_endagent_speed_claim":false,
            "longcontext_170K":false})
    }
}
fn case1_parity(first: &Value, baseline: &Baseline) -> bool {
    token_ids(&first["output_token_ids"]) == baseline.output_ids
        && first["text"].as_str() == Some(baseline.text.as_str())
        && first["finish_reason"] == json!("Length")
        && first["usage"] == json!({"input_tokens":202,"output_tokens":32,"reused_input_tokens":0})
}
impl Proof for FiveCase {
    type Report = FiveCaseReport;
    fn incremental_capture(&self) -> bool {
        matches!(self.0, Kind::ResidentOwners)
    }
    fn dense<'c>(&self, binding: &ModelBinding, context: &'c leleka_cuda_driver::Context<'_>) -> DenseWeightCache<'c> {
        match self.0 {
            Kind::OneLoadedOwner => DenseWeightCache::new_qsa_selected_router_gr_batch(binding, context),
            Kind::RetainedQkQsa => DenseWeightCache::new_qsa_selected_router_gr_batch_qk_attention(binding, context),
            Kind::ResidentOwners => {
                DenseWeightCache::new_qsa_selected_router_gr_batch_qk_attention_mtp_journal(binding, context)
            }
        }
        .unwrap()
    }
    fn moe<'c>(
        &self,
        binding: &ModelBinding,
        context: &'c leleka_cuda_driver::Context<'_>,
        profile: &[u8],
    ) -> MoeWeightCache<'c> {
        match self.0 {
            Kind::ResidentOwners => resident_moe(binding, context, profile),
            _ => MoeWeightCache::new_native_integer_iq3_mmq_retained_mtp_kv_shared_tail_profile_mtp_input_spill_floor(
                binding, context, profile,
            )
            .unwrap(),
        }
    }
    fn generate<'ctx>(&self, owner: &mut Owner<'ctx, '_>, run: &RunCtx<'_, 'ctx>) -> FiveCaseReport {
        // Already qualified DirectDown/components are not replayed. Every case
        // gets a fresh target/draft; one genuine weight/cache owner load is shared.
        let mut inputs = owner.armed_inputs(run);
        let (manifest, manifest_sha) = inputs.prepare_five_public_frames();
        match self.run_policy() {
            None => inputs.arm_five_public_cases(&manifest, &manifest_sha),
            Some(policy) => fivecase_runtime::run_on_loaded_with_policy(&mut inputs, &manifest, &manifest_sha, policy),
        }
    }
    fn moe_facts(&self, moe: &MoeWeightCache<'_>, binding: &ModelBinding, preload_ns: u128) -> MoeFacts {
        match self.0 {
            Kind::ResidentOwners => learned_facts(moe, binding, preload_ns),
            _ => pinned_facts(moe, preload_ns),
        }
    }
    fn dense_check(&self, dense: &DenseWeightCache<'_>) -> Option<Check> {
        let scratch = matches!(self.0, Kind::RetainedQkQsa).then(|| dense.test_retained_scratch_witness());
        scratch.map(|witness| {
            (
                witness.is_ok_and(|(bytes, rows)| bytes == 149504 && rows > 1),
                "actual retained scratch owner rows absent",
            )
        })
    }
    fn cache_bounds(report: &FiveCaseReport) -> (Value, Value) {
        let json = report.json_after_teardown();
        let last = json["cases"].as_array().unwrap().last().unwrap();
        (json["cases"][0]["cache_before"].clone(), last["cache_after"].clone())
    }
    fn record(&self, root: &std::path::Path, report: &FiveCaseReport) -> Value {
        let json = report.json_after_teardown();
        save(root, "FIVE-CASE.json", &json);
        json
    }
    fn conclude(&self, f: Finish<FiveCaseReport>) {
        f.report.assert_after_teardown();
        let first = &f.recorded["cases"][0];
        assert_eq!(token_ids(&first["input_token_ids"]), f.baseline.input_ids);
        let parity = case1_parity(first, &f.baseline);
        save(&f.root, "QUALITY.json", &self.quality_json(&f, parity));
        assert!(parity, "case1 differs from retained actual Native IDs/text/Length/Usage");
        eprintln!("PUBLIC five cases completed allocated=0 case1_native_parity=true paired_original_pending=true");
    }
}
