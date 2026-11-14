//! Candidate-only PUBLIC quality proof against one retained actual Native arm.
//! Historical wall time is never used as an A/B measurement.
use super::{
    Arc, AtomicBool, AtomicU64, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    CacheCounts, Clock, ContractError, DeferredTail, DenseWeightCache, Digest, Dimension, Driver, Duration, ErrorCode,
    EvaluationExecution, EvaluationMeasurement, EvaluationObserver, ExperimentalConfig, ExpertSource, FRAME_LIMIT,
    FinishReason, Generation, GenerationEvent, GenerationFailure, GenerationRequest, GenerationSink, GenerationStream,
    GenerationTerminal, InferenceMode, InheritedKarArchive, InputBindingError, InputConstants, Instant,
    KAR_MTP_PROFILE, KarArchiveRef, KarExpertLevels, KarExpertSource, KarExpertSourceConfig, KarPleCache,
    LOAD_CONFIG_VERSION, LoadedModel, MODEL_DIGEST, MeasurementFailure, ModelBinding, ModelDescriptor, MoeWeightCache,
    MtpContinuation, MtpDecoder, MtpWindowError, MtpWindowSpec, Mutex, Ordering, OriginalServeChoice,
    OriginalServeMode, OriginalServeOptions, OutputStage, PathBuf, Position, PrefixCacheOptions, PrefixTail, QUEUE,
    Qwen4ExpArtifact, Qwen35Cuda, Qwen35CudaStart, QwenForward, QwenSession, Rc, Receiver, RecentIds,
    ResidentConversations, ResidentPolicy, RuntimeConfig, SHARD0, SHARD1, Sha256, Shared, SupportedModelTuple,
    SyncSender, SystemClock, TargetStepProduct, TokenId, Tokenizer, Usage, VerifiedGgufFile, WindowWitness,
    combined_changed_boundary_proof, emit_terminal, error, generate, generate_mtp_resume, load, measurement, owner,
    prepare_prompt, request, session, spawn, thread,
};
use serde_json::{Value, json};
use std::{
    env,
    fs::OpenOptions,
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
};
// EXACT existing daemon pure renderer, Effort::None. No hand-built ChatML.
use leleka_gateway_text::prompt as public_renderer;
// Files, request framing and counters shared with the one-load pair (native_down_public_pair.rs).
#[path = "native_down_pair_io.rs"]
mod pair_io;
use pair_io::*;
// The retained completed Native arm and the checks of the MTP window witnesses.
mod pair_checks;
use pair_checks::*;
// One actual owner generation on a fresh target/draft state.
mod pair_arm;
use pair_arm::*;
// The one loaded owner, its ordered teardown and the run of a proof on it.
mod pair_owner;
use pair_owner::*;
mod pair_run;
use pair_run::*;
mod pair_proofs;
use pair_proofs::*;
#[test]
fn cap_final_zero_draft_anchor_is_only_last_verified_prefix_before_final_public_token() {
    fn window(steps: usize, ids: [u32; 4], count: usize) -> WindowWitness {
        WindowWitness {
            draft_steps: steps,
            verified_ids: ids,
            verified_count: count,
            authoritative_eos: false,
            accepted_non_eos_drafts: count - 1,
        }
    }
    let prefix = window(2, [10, 11, 12, 999], 3);
    let last = window(0, [13, 998, 997, 996], 1);
    let outputs = [10, 11, 12, 13, 14];
    assert_eq!(checked_candidate_window_prefix(&[prefix.clone(), last.clone()], &outputs), (2, 2));
    let original = window(3, [10, 11, 12, 13], 4);
    assert_eq!(checked_candidate_window_prefix(&[original], &outputs), (3, 3));
    for bad in [
        vec![last.clone(), prefix.clone()],
        vec![prefix.clone(), last.clone(), last.clone()],
        vec![prefix.clone(), window(0, [13, 14, 0, 0], 2)],
        vec![prefix.clone(), window(0, [999, 0, 0, 0], 1)],
    ] {
        assert!(catch_unwind(AssertUnwindSafe(|| checked_candidate_window_prefix(&bad, &outputs))).is_err());
    }
    assert!(
        catch_unwind(AssertUnwindSafe(|| checked_candidate_window_prefix(&[prefix, last], &outputs[..4]))).is_err()
    );
}

#[test]
#[ignore = "ROOT candidate-only changed owner proof; retained Native is not replayed"]
fn pinned_new_slowpaths_match_completed_public_output() {
    run(&DirectDown);
}

#[test]
#[ignore = "ROOT five public requests on one admitted owner; paired Original required"]
fn pinned_five_public_cases_one_loaded_owner() {
    run(&FiveCase(Kind::OneLoadedOwner));
}

#[test]
#[ignore = "ROOT five public requests on one admitted owner; paired Original required"]
fn pinned_five_public_cases_retained_qk_qsa_owner() {
    run(&FiveCase(Kind::RetainedQkQsa));
}

#[test]
#[ignore = "ROOT five public requests on one admitted owner; paired Original required"]
fn pinned_five_public_cases_resident_owners() {
    run(&FiveCase(Kind::ResidentOwners));
}

// Private framing only; Root owns the unchanged five-case consumer/caller.
mod fivecase_frames;
impl Inputs<'_, '_, '_> {
    fn prepare_five_public_frames(&self) -> (PathBuf, String) {
        fivecase_frames::prepare(self)
    }
}

// Private loaded-owner helper; Root supplies sealed genuine tokenizer frames.
mod fivecase_runtime;
impl Inputs<'_, '_, '_> {
    fn arm_five_public_cases(
        &mut self,
        manifest: &std::path::Path,
        manifest_sha256: &str,
    ) -> fivecase_runtime::FiveCaseReport {
        fivecase_runtime::run_on_loaded(self, manifest, manifest_sha256)
    }
}

mod adaptive_slots;
