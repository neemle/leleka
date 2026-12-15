//! Backend-level tests of the Native path: the queued-owner identity digest, explicit KAR selection and context
//! admission, request caps and sampling plans, incremental UTF-8 publication, cancel with a full control queue,
//! control-token encoding, and a request arriving during the deferred tail.

use super::platform_activity;
use super::{
    Active, ActiveGuard, Arc, AtomicBool, Backend, BackendError, Command, DeferredTail, Digest, ErrorCode,
    EvaluationExecution, FRAME_LIMIT, GenerationRequest, InferenceMode, KAR_LOAD_REPLY_TIMEOUT, KAR_PROFILE,
    LOAD_CONFIG_VERSION, LoadedModel, MODE_DIGEST, MODEL_DIGEST, ModelDescriptor, Mutex, OPTIMIZED_EXECUTION,
    OUTPUT_LIMIT, Ordering, PROMPT_LIMIT, Proxy, QUEUE, QUEUED_OWNERS_EXECUTION, RANKED_EXPERT_PROFILE_SHA,
    REPLY_TIMEOUT, RecentIds, RuntimeConfig, SHARD0, Sha256, Shared, SyncSender, Tokenizer, Utf8Pending,
    kar_expert_mode_digest, kar_mode_digest, load_reply_timeout, mpsc, optimized_execution_digest,
    pinned_model_descriptor, prepare_prompt, queued_owners_execution_digest, request_sampler, validate_handle,
    validate_kar_selection, validate_load, validate_request,
};
mod host_activity;
#[cfg(feature = "preview-path")]
use super::{Dimension, InputConstants, Position, native_position};
#[test]
fn queued_owner_identity_is_distinct_and_binds_profile_and_actual_bound_mode() {
    let old_fields = [
        "leleka-optimized-execution-v2",
        "bounded-resident-raw-expert-source-52gib-headroom8gib-v1",
        "complete-routed-gpu-finite-guard-v1",
        "sanitized-bound-mode",
        OPTIMIZED_EXECUTION,
        "ranked-pinned-prefix-bounded-spill-v1",
        RANKED_EXPERT_PROFILE_SHA,
    ];
    let mut oracle = Sha256::new();
    for field in old_fields {
        oracle.update(field.as_bytes());
        oracle.update(b"\n");
    }
    let mut expected_old = String::from("sha256:");
    for byte in oracle.finalize() {
        use std::fmt::Write;
        let _ = write!(expected_old, "{byte:02x}");
    }
    let original = optimized_execution_digest("sanitized-bound-mode", Some(RANKED_EXPERT_PROFILE_SHA));
    assert_eq!(original, expected_old);
    let queued = queued_owners_execution_digest("sanitized-bound-mode", RANKED_EXPERT_PROFILE_SHA);
    assert_ne!(queued, original);
    assert_ne!(queued, optimized_execution_digest("sanitized-bound-mode", None));
    assert_ne!(queued, queued_owners_execution_digest("different-bound-mode", RANKED_EXPERT_PROFILE_SHA));
    assert_ne!(queued, queued_owners_execution_digest("sanitized-bound-mode", "different-profile"));
    assert_ne!(QUEUED_OWNERS_EXECUTION, OPTIMIZED_EXECUTION);
}

fn active(id: &str, cancel: &Arc<AtomicBool>) -> Active {
    Active { id: id.into(), cancel: Arc::clone(cancel), _awake: platform_activity().hold() }
}
fn native_config() -> RuntimeConfig {
    RuntimeConfig {
        load_config_version: LOAD_CONFIG_VERSION,
        inference_mode: InferenceMode::Native,
        gpu_memory_limit_bytes: None,
        allow_experimental: false,
    }
}
fn request() -> GenerationRequest {
    GenerationRequest {
        request_id: "synthetic-1".into(),
        prompt: "x".into(),
        max_output_tokens: 1,
        temperature_milli: 0,
        sampling: Default::default(),
    }
}
fn loaded_model(handle: &str, descriptor: ModelDescriptor, mode: InferenceMode, digest: String) -> LoadedModel {
    LoadedModel {
        handle: handle.into(),
        descriptor,
        load_config_version: LOAD_CONFIG_VERSION,
        effective_mode: mode,
        mode_identity_digest: digest,
    }
}
#[test]
fn explicit_kar_selection_requires_source_and_binds_actual_digests() {
    let model = pinned_model_descriptor();
    let mut requested = native_config();
    // Availability/permission alone never selects KAR.
    requested.allow_experimental = true;
    assert!(validate_load(&model, &requested).is_ok());
    assert!(validate_kar_selection(&requested, false).is_ok());
    requested.inference_mode = InferenceMode::ExperimentalKarPle { profile_id: KAR_PROFILE.into() };
    assert!(validate_load(&model, &requested).is_ok());
    assert_eq!(validate_kar_selection(&requested, false).unwrap_err().code, ErrorCode::UnsupportedModel);
    assert!(validate_kar_selection(&requested, true).is_ok());
    requested.allow_experimental = false;
    assert!(validate_load(&model, &requested).is_err());
    requested.allow_experimental = true;
    requested.inference_mode = InferenceMode::ExperimentalKarPle { profile_id: "wrong".into() };
    assert!(validate_load(&model, &requested).is_err());
    let digest = kar_mode_digest(&[1; 32], &[2; 32]);
    assert_ne!(digest, MODE_DIGEST);
    assert_ne!(digest, kar_mode_digest(&[2; 32], &[1; 32]));
    assert_ne!(digest, kar_mode_digest(&[1; 32], &[3; 32]));
    let kar_mode = InferenceMode::ExperimentalKarPle { profile_id: KAR_PROFILE.into() };
    let mut loaded = loaded_model("synthetic-kar", model, kar_mode, digest);
    assert!(validate_handle(&loaded, None).is_ok());
    loaded.mode_identity_digest = "sha256:bad".into();
    assert!(validate_handle(&loaded, None).is_err());
}

#[test]
#[cfg(feature = "preview-path")]
fn configured_context_admission_preserves_verified_position_identity() {
    let constants = InputConstants::test_fixture();
    let model_bound = Dimension::new(u64::from(constants.serving_context_cells())).unwrap();
    let configured_bound = Dimension::new(128).unwrap();
    for value in [0, 127] {
        let position = native_position(&constants, 128, value).unwrap();
        assert_eq!(position, Position::new(value as u64, model_bound).unwrap());
        assert_ne!(position, Position::new(value as u64, configured_bound).unwrap());
    }
    assert_eq!(native_position(&constants, 128, 128).unwrap_err().code, ErrorCode::ResourceExhausted);
    assert!(native_position(&constants, 0, 0).is_err());
    assert!(native_position(&constants, constants.serving_context_cells() + 1, 0).is_err());
}

#[test]
fn fixed_identity_and_native_refusal_precede_artifact_access() {
    let model = pinned_model_descriptor();
    assert_eq!(model.artifact_digest, MODEL_DIGEST);
    assert!(validate_load(&model, &native_config()).is_ok());
    let mut config = native_config();
    config.allow_experimental = true;
    assert!(validate_load(&model, &config).is_ok());
    config.inference_mode = InferenceMode::ExperimentalKarPle { profile_id: "synthetic".into() };
    assert_eq!(validate_load(&model, &config).unwrap_err().code, ErrorCode::UnsupportedModel);
    let mut loaded = loaded_model("synthetic-handle", model.clone(), InferenceMode::Native, MODE_DIGEST.into());
    assert!(validate_handle(&loaded, None).is_ok());
    // A KAR-expert Native Load publishes the source-bound digest, never the
    // plain Native one; each owner accepts only its own.
    let kar_native = kar_expert_mode_digest(MODE_DIGEST, &[7; 32]);
    assert_ne!(kar_native, MODE_DIGEST);
    assert!(validate_handle(&loaded, Some(&kar_native)).is_err());
    loaded.mode_identity_digest = kar_native.clone();
    assert!(validate_handle(&loaded, Some(&kar_native)).is_ok());
    assert!(validate_handle(&loaded, None).is_err());
    assert!(validate_handle(&loaded, Some(&kar_expert_mode_digest(MODE_DIGEST, &[8; 32]))).is_err());
    loaded.mode_identity_digest = MODE_DIGEST.into();
    // The cold KAR archive hash needs the long budget even in Native mode.
    assert_eq!(load_reply_timeout(&InferenceMode::Native, false), REPLY_TIMEOUT);
    assert_eq!(load_reply_timeout(&InferenceMode::Native, true), KAR_LOAD_REPLY_TIMEOUT);
    loaded.handle = "x".repeat(129);
    assert!(validate_handle(&loaded, None).is_err());
    let mut wrong = model;
    wrong.artifact_digest = SHARD0.into();
    assert!(validate_load(&wrong, &native_config()).is_err());
}
#[test]
fn request_caps_are_checked_before_acceptance() {
    let mut r = request();
    assert!(validate_request(&r).is_ok());
    r.max_output_tokens = OUTPUT_LIMIT + 1;
    assert!(validate_request(&r).is_err());
    r.max_output_tokens = 1;
    r.temperature_milli = 2001;
    assert!(validate_request(&r).is_err());
    r.temperature_milli = 700;
    assert!(validate_request(&r).is_ok());
    r.temperature_milli = 0;
    r.prompt = "x".repeat(PROMPT_LIMIT + 1);
    assert!(validate_request(&r).is_err());
}
#[test]
fn sampling_requests_are_planned_instead_of_refused() {
    let mut r = request();
    // plain greedy: no sampler, the ordinary compact path
    assert!(matches!(request_sampler(&r, 5), Ok(None)));
    // temperature: a sampler with the request's seed or the supplied entropy
    r.temperature_milli = 700;
    r.sampling.top_p_micro = Some(950_000);
    r.sampling.top_k = Some(40);
    let p = request_sampler(&r, 5).unwrap().expect("sampler");
    assert!(!p.greedy && p.seed == 5 && p.top_k == 40 && p.counter == 0);
    r.sampling.seed = Some(77);
    assert_eq!(request_sampler(&r, 5).unwrap().unwrap().seed, 77);
    // greedy plus a penalty still needs the penalised argmax
    r.temperature_milli = 0;
    r.sampling = Default::default();
    r.sampling.presence_penalty_micro = Some(500_000);
    let p = request_sampler(&r, 5).unwrap().expect("penalised greedy");
    assert!(p.greedy && p.penalty_last_n == 64);
    // out-of-contract fields are refused before acceptance
    for bad in [
        |r: &mut GenerationRequest| r.sampling.top_p_micro = Some(1_000_001),
        |r: &mut GenerationRequest| r.sampling.repetition_penalty_micro = Some(0),
        |r: &mut GenerationRequest| r.sampling.min_p_micro = Some(2_000_000),
        |r: &mut GenerationRequest| r.sampling.frequency_penalty_micro = Some(3_000_000),
    ] {
        let mut r = request();
        bad(&mut r);
        assert!(validate_request(&r).is_err());
    }
}
#[test]
fn utf8_split_tokens_publish_only_complete_prefix() {
    let mut pending = Utf8Pending::default();
    assert_eq!(pending.push(&[b'a', 0xf0]).unwrap(), Some("a".into()));
    assert!(pending.finish().is_err());
    assert_eq!(pending.push(&[0x9f, 0x98]).unwrap(), None);
    assert_eq!(pending.push(&[0x80]).unwrap(), Some("😀".into()));
    assert!(pending.finish().is_ok());
    assert!(pending.push(&[0xff]).is_err());
}
#[test]
fn utf8_length_replaces_incomplete_unicode_suffix_once() {
    for suffix in [&[0xe2][..], &[0xf0, 0x9f, 0x98][..]] {
        let mut pending = Utf8Pending::default();
        let mut deltas = vec![pending.push(b"a").unwrap().unwrap()];
        assert_eq!(pending.push(suffix).unwrap(), None);
        assert!(
            pending
                .finish_length(|text| {
                    deltas.push(text);
                    Ok(())
                })
                .is_ok()
        );
        let mut original = b"a".to_vec();
        original.extend_from_slice(suffix);
        assert_eq!(deltas.concat(), String::from_utf8_lossy(&original));
        assert!(pending.finish().is_ok());
        assert!(pending.finish_length(|_| panic!("completed suffix emitted twice")).is_ok());
    }
}
#[test]
fn utf8_length_preserves_completed_split_unicode() {
    let mut pending = Utf8Pending::default();
    let first = pending.push(&[b'a', 0xf0]).unwrap().unwrap();
    assert_eq!(pending.push(&[0x9f, 0x98]).unwrap(), None);
    let last = pending.push(&[0x80]).unwrap().unwrap();
    assert!(pending.finish_length(|_| panic!("complete Unicode emitted a replacement")).is_ok());
    assert_eq!(first + &last, "a😀");
    assert!(pending.finish().is_ok());
}
#[test]
fn utf8_stop_keeps_incomplete_unicode_refusal() {
    for suffix in [&[0xe2][..], &[0xf0, 0x9f, 0x98][..]] {
        let mut pending = Utf8Pending::default();
        assert_eq!(pending.push(suffix).unwrap(), None);
        assert!(pending.finish().is_err());
        assert_eq!(pending.0, suffix);
    }
}
#[test]
fn utf8_interior_invalid_remains_refused_at_push() {
    let mut pending = Utf8Pending::default();
    assert!(pending.push(&[b'a', 0xff, b'b']).is_err());
    assert!(pending.finish_length(|_| panic!("invalid interior bytes emitted a replacement")).is_err());
}
#[test]
fn utf8_frame_bound_refuses_before_growth() {
    let mut pending = Utf8Pending::default();
    assert!(pending.push(&vec![b'x'; FRAME_LIMIT + 1]).is_err());
    assert!(pending.0.is_empty());
}
fn native_proxy(tx: SyncSender<Command>, shared: Arc<Shared>) -> Proxy {
    Proxy {
        tx,
        shared,
        memory: leleka_memory::MemoryServices::new(),
        seen: RecentIds::default(),
        kar_configured: false,
        mtp_configured: false,
        kar_experts_configured: false,
        kar_expert_native_digest: None,
        execution: EvaluationExecution::Native,
        optimized_execution: false,
        queued_owners: false,
        streamed_spill: false,
        retained_scratch: false,
        resident_owners: false,
        adaptive_slots: false,
        original_serve: false,
    }
}
#[test]
fn cancel_is_independent_of_full_control_queue() {
    let (tx, _rx) = mpsc::sync_channel(1);
    let cancel = Arc::new(AtomicBool::new(false));
    let shared = Arc::new(Shared {
        ready: AtomicBool::new(true),
        shutdown: AtomicBool::new(false),
        active: Mutex::new(Some(active("synthetic-1", &cancel))),
        activity: platform_activity(),
    });
    let mut proxy = native_proxy(tx, shared);
    let (reply, _) = mpsc::sync_channel(1);
    proxy.send(Command::Load(pinned_model_descriptor(), native_config(), reply)).unwrap();
    proxy.cancel("synthetic-1").unwrap();
    assert!(cancel.load(Ordering::Acquire));
    assert!(proxy.cancel("unknown").is_err());
    assert!(proxy.idle().is_err());
}
#[test]
fn prompt_context_admission_is_before_forward() {
    let tokenizer = Tokenizer::from_vocabulary("gpt2", "qwen35", vec!["x".into()], vec![], None).unwrap();
    assert_eq!(prepare_prompt(&tokenizer, &request(), 2).unwrap(), vec![0]);
    assert!(prepare_prompt(&tokenizer, &request(), 1).is_err());
    let mut r = request();
    r.prompt.clear();
    assert!(prepare_prompt(&tokenizer, &r, 2).is_err());
}
#[test]
fn marked_control_token_text_is_encoded_as_text_and_the_templates_own_literals_stay_special() {
    let (alphabet, _) = leleka_tokenizer::byte_alphabet();
    let mut tokens: Vec<String> = alphabet.iter().map(char::to_string).collect();
    tokens.push("<think>".into());
    tokens.push("</think>".into());
    let mut types = vec![1u32; 256];
    types.extend([4, 4]);
    let tokenizer = Tokenizer::from_vocabulary("gpt2", "qwen35", tokens, vec![], Some(types)).unwrap();
    let mut r = request();
    r.max_output_tokens = 1;
    // The template's own `<think>` and a quoted `</think>` in the message.
    r.prompt = format!("<think>\n{}", tokenizer.marks().mark("a</think>"));
    let ids = prepare_prompt(&tokenizer, &r, 100).unwrap();
    assert_eq!(ids.iter().filter(|&&id| id == 256).count(), 1);
    assert_eq!(ids.iter().filter(|&&id| id == 257).count(), 0);
    assert_eq!(tokenizer.decode(&ids).unwrap(), "<think>\na</think>");
    // A prompt without marks is encoded as before.
    r.prompt = "<think>\na</think>".into();
    assert_eq!(prepare_prompt(&tokenizer, &r, 100).unwrap(), tokenizer.encode(&r.prompt, true).unwrap());
}

/// Without the `preview-path` feature the choice of the preview path (`preview`, or the fallback of `auto`) is a
/// refusal that names the feature, not a different engine.
#[cfg(not(feature = "preview-path"))]
#[test]
fn preview_and_the_auto_fallback_are_refused_without_the_preview_path_feature() {
    let config = NativeBackendConfig {
        shard0: "absent-shard0.gguf".into(),
        shard1: "absent-shard1.gguf".into(),
        gpu_device_ordinal: 0,
        gpu_budget_bytes: 0,
        context_tokens: 0,
        kar_ple_source: None,
        kar_ple_inherited: None,
        mtp_source: None,
        kar_expert_source: None,
        experimental: Default::default(),
        verification: Default::default(),
    };
    // No KAR/MTP source: `auto` cannot start the Original path and would have fallen back to the preview path.
    for mode in [OriginalServeMode::Preview, OriginalServeMode::Auto] {
        let Err(error) = original_serve_choice(mode, &config) else {
            panic!("{mode:?} must be refused without the preview path");
        };
        assert_eq!(error.code, ErrorCode::UnsupportedModel);
        assert!(error.message.contains("preview-path"), "{}", error.message);
    }
}

/// A deferred tail that plays the next client: while the owner is still busy with it, the proxy admits a request
/// and puts its command in the control queue.
struct ClientDuringTail<'a> {
    proxy: &'a Proxy,
    admitted: Option<Result<(), BackendError>>,
    queued: Option<Result<(), BackendError>>,
}
impl DeferredTail for ClientDuringTail<'_> {
    fn run_deferred_tail(&mut self) {
        self.admitted = Some(self.proxy.idle());
        let (reply, _) = mpsc::sync_channel(1);
        self.queued = Some(self.proxy.send(Command::Reconfigure("{}".into(), reply)));
    }
}
#[test]
fn a_request_arriving_during_the_deferred_tail_is_admitted_and_queued_not_refused() {
    let (tx, rx) = mpsc::sync_channel(QUEUE);
    let cancel = Arc::new(AtomicBool::new(false));
    let shared = Arc::new(Shared {
        ready: AtomicBool::new(true),
        shutdown: AtomicBool::new(false),
        active: Mutex::new(Some(active("finished", &cancel))),
        activity: platform_activity(),
    });
    let proxy = native_proxy(tx, Arc::clone(&shared));
    // while the request runs, the next one is refused
    assert!(proxy.idle().is_err());
    let mut tail = ClientDuringTail { proxy: &proxy, admitted: None, queued: None };
    ActiveGuard(&shared).release_then(&mut tail);
    assert!(tail.admitted.expect("the tail ran").is_ok(), "the busy mark is gone before the tail starts");
    assert!(tail.queued.expect("the tail ran").is_ok());
    // the owner reads its queue after the tail: the command is there, in order
    assert!(matches!(rx.try_recv(), Ok(Command::Reconfigure(..))));
    assert!(shared.active.lock().unwrap().is_none());
}
