//! Private sole new changed-path model gate; actual source identity/load preserved.
use super::{
    Arc, AtomicBool, AtomicU64, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    CacheCounts, Clock, ContractError, DeferredTail, Digest, Driver, Duration, ErrorCode, EvaluationExecution,
    EvaluationMeasurement, EvaluationObserver, ExperimentalConfig, ExpertSource, FinishReason, GenerationEvent,
    GenerationRequest, GenerationSink, GenerationStream, GenerationTerminal, InferenceMode, InheritedKarArchive,
    InputBindingError, KarArchiveRef, KarExpertLevels, KarExpertSource, KarExpertSourceConfig, LOAD_CONFIG_VERSION,
    LoadedModel, MeasurementFailure, ModelBinding, ModelDescriptor, Mutex, Ordering, OriginalServeChoice,
    OriginalServeMode, OriginalServeOptions, PathBuf, PrefixCacheOptions, PrefixTail, Qwen4ExpArtifact, Qwen35Cuda,
    Qwen35CudaStart, Rc, Receiver, RecentIds, RuntimeConfig, SHARD0, SHARD1, Sha256, SupportedModelTuple, SyncSender,
    SystemClock, Tokenizer, Usage, VerifiedGgufFile, WindowWitness, close_context, load, thread,
};
#[cfg(feature = "preview-path")]
use super::{
    DenseWeightCache, Dimension, InputConstants, Instant, KarPleCache, MoeWeightCache, MtpDecoder, MtpWindowError,
    MtpWindowSpec, OutputStage, Position, QwenForward, QwenSession, ResidentConversations, ResidentPolicy,
    TargetStepProduct, TokenId,
};
use crate::qwen_forward::loaded_target_owners::LoadedTargetOwners as LoadedTarget;
use std::env;
pub(super) mod rig;
use rig::{DEVICE_BUDGET, Owners, bind_pinned, require_opt_in, unwrap_phase};

fn required_path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).expect("missing operator-owned MMQ proof path")
}

/// The native-certified activation policy of the resident MMQ proofs.
fn native_resident_mmq<'ctx>(
    binding: &ModelBinding,
    context: &'ctx leleka_cuda_driver::Context<'ctx>,
) -> crate::qwen_forward::contract::Result<MoeWeightCache<'ctx>> {
    let execution = EvaluationExecution::ExperimentalNativeResidentMmq;
    match execution {
        EvaluationExecution::ExperimentalNativeResidentMmq => MoeWeightCache::new_native_mmq(binding, context),
        _ => panic!("native-certified activation policy required"),
    }
}
const NATIVE_MOE_REFUSAL: &str = "actual native-certified MoE/MTP device cache unavailable";

// New root-only phase: fresh real target owner; no repeated capture/prefix phases.
#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn pinned_single_load_layer0_and_window_boundaries() {
    require_opt_in("LELEKA_STRA169_RUN_COMBINED_BOUNDARIES");
    let (binding, inherited) = bind_pinned(required_path);
    let driver = Driver::load().expect("prefix CUDA driver load failed");
    let device = driver.device(0).expect("prefix CUDA device0 unavailable");
    let context = Rc::new(device.create_context(DEVICE_BUDGET).expect("bounded prefix Context unavailable"));
    let mut owners = Owners::load(&binding, context.as_ref(), (native_resident_mmq, NATIVE_MOE_REFUSAL));
    // Both helpers use genuine fresh target owners on the one admitted binding/context/cache: no second load.
    let layer0 = owners.run(&binding, &context, |binding, session, output, kar, moe, dense| {
        QwenForward::test_layer0_pair_on_loaded(LoadedTarget { binding, session, output, kar, moe, dense })
    });
    let window = matches!(&layer0, Ok(Ok(_))).then(|| {
        owners.run(&binding, &context, |binding, session, output, kar, moe, dense| {
            QwenForward::test_window_boundaries_on_loaded(LoadedTarget { binding, session, output, kar, moe, dense })
        })
    });
    let mut teardown = owners.close(true);
    teardown.close_context(context);
    drop((binding, inherited));
    // Preserve the phase failure after every teardown attempt; a later cleanup must not obscure its cause.
    let report = unwrap_phase(layer0, "same-source layer0 diagnostic refused");
    let window = unwrap_phase(window.expect("window proof was not admitted"), "changed window proof refused");
    teardown.assert_clean();
    report
        .write_after_cleanup(&required_path("LELEKA_STRA169_LAYER0_DIR"))
        .expect("exclusive bounded layer0 diagnostic write failed");
    window.assert_success_and_print();
    print_layer0_diagnostic_complete();
}

/// The closing line of the combined proof: what the layer0 diagnostic did and did not claim.
fn print_layer0_diagnostic_complete() {
    eprintln!(
        "layer0 diagnostic COMPLETE native-first same-four-rows actual-origins checked packed_down shared_scaled \
         final_products raw_words=256080 allocated_bytes=0 unpublished=true mtp=false head=false quality_pass=false \
         speed_claim=false"
    );
}
