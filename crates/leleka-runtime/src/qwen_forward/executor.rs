//! Ordered Qwen composition. Until the downstream stage owners replace their
//! fail-closed shells, the first unsupported stage aborts and the transaction
//! is dropped without publishing session state.
#![allow(dead_code)]

use super::{
    contract::{Dimension, Error, LayerId, Position, Result, Stage, TokenId},
    gdn::GdnStage,
    gr::{GrRead, GrStage, InjectedResidual},
    input::InputStage,
    kar_ple_cache::KarPleCache,
    moe_expert::MoeExpertStage,
    moe_route::MoeRouteStage,
    output::OutputStage,
    qsa_attention::QsaAttentionStage,
    qsa_index::QsaIndexStage,
    session::{QwenSession, QwenStepTxn, TargetStepOrigin},
};
use crate::model_binding::qwen4exp_input::{BindingIdentity, BoundLayerKind, ModelBinding};

type StepCoreResult = (Option<TokenId>, Option<Box<[f32]>>);

#[path = "executor_prefill_chunk.rs"]
mod prefill_chunk;
#[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
#[path="executor_original_prompt.rs"]
pub(in crate::qwen_forward) mod original_prompt;

/// MTP input from one fully committed target step. No public constructor.
pub(crate) struct TargetStepProduct {
    binding: BindingIdentity,
    token: TokenId,
    position: Position,
    predicted: TokenId,
    streams: Box<[f32]>,
    origin: TargetStepOrigin,
}

/// Completed known-next prefill residual. It contains no predicted token and
/// cannot be used for public generation or a speculative window.
pub(crate) struct PrefillStepProduct {
    binding: BindingIdentity,
    token: TokenId,
    position: Position,
    streams: Box<[f32]>,
    origin: TargetStepOrigin,
}

/// This single ignored test compares cached forward to legacy replay across
/// actual reset of the same session, not two fresh requests.
/// All helpers disappear from serving builds. No tensor words enter logs or
/// assertion formatting; only equality and bounded counts are reported.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod reset_replay_sdet {
    use super::*;
    use crate::qwen_forward::session::ResetReplaySnapshot;
    use leleka_cuda_driver::Driver;
    use leleka_model_format::{gguf::VerifiedGgufFile, qwen4exp::Qwen4ExpArtifact};
    use std::{env, path::PathBuf, rc::Rc};

    const TOKENS: [u64; 4] = [0, 1, 0, 1];
    const VOCABULARY: usize = 248_320;
    const DEVICE_BUDGET: usize = 28 * 1024 * 1024 * 1024;
    const HOST_RETENTION_LIMIT: usize = 1024 * 1024 * 1024;
    // One complete pinned state at position <=4, all logits and conservative
    // metadata. Six copies charge four baseline prefixes, live prior and one
    // pending/replayed state, even when immutable pages are physically shared.
    const PREFIX_BOUND: usize = 36 * (786_432 + 30_720) * 4
        + 9 * 10_240 * 4
        + 12 * (2 * 2048 * 2 + (128 + 384 + 128) * 4)
        + VOCABULARY * 4
        + 65_536;

    struct CapturedStep {
        state: ResetReplaySnapshot,
        logits: Box<[u32]>,
        greedy: u32,
    }

    fn capture_committed(
        binding: &ModelBinding,
        session: &QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        greedy: TokenId,
        index: usize,
    ) -> CapturedStep {
        // Called only after the selected complete forward returned commit success.
        let logits = output
            .test_reset_replay_take_logits()
            .expect("committed logit observation missing");
        assert_eq!(
            logits.len(),
            VOCABULARY,
            "full vocabulary observation required"
        );
        assert!(
            greedy.get() < VOCABULARY as u32,
            "greedy outside vocabulary"
        );
        let state = session
            .test_reset_replay_snapshot(binding)
            .expect("committed numeric state snapshot refused");
        let predecessors = if index == 0 {
            [-1, TOKENS[0] as i32]
        } else {
            [TOKENS[index - 1] as i32, TOKENS[index] as i32]
        };
        assert!(
            state.has_prefix((index + 1) as u64, predecessors),
            "committed prefix metadata differs"
        );
        let retained = state
            .retained_bytes()
            .and_then(|n| n.checked_add(logits.len().checked_mul(4)?))
            .expect("retained prefix byte extent overflow");
        assert!(
            retained <= PREFIX_BOUND,
            "retained prefix exceeds predeclared bound"
        );
        CapturedStep {
            state,
            logits,
            greedy: greedy.get(),
        }
    }

    /// Narrow test entry can borrow an already verified/loaded operator owner.
    /// It never opens model paths, swaps providers or reloads weights/cache.
    pub(in crate::qwen_forward) fn check_on_loaded(
        binding: &ModelBinding,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        cache: &mut KarPleCache<'_>,
        moe_cache: &mut MoeWeightCache<'_>,
        dense_cache: &DenseWeightCache<'_>,
    ) {
        let charged = PREFIX_BOUND
            .checked_mul(6)
            .expect("reset/replay retention extent overflow");
        assert!(
            charged <= HOST_RETENTION_LIMIT,
            "reset/replay host budget refused"
        );
        assert!(
            binding.kar_ple_binding().is_some(),
            "explicit pinned KAR required"
        );
        let layer_bound = validate_layer_plan(binding).expect("verified topology refused");
        assert_eq!(layer_bound.get(), 48, "pinned complete topology required");
        let mut gdn_count = 0;
        let mut qsa_count = 0;
        for descriptor in binding.ordered_layers() {
            match descriptor.kind() {
                BoundLayerKind::Gdn => gdn_count += 1,
                BoundLayerKind::Qsa => qsa_count += 1,
            }
            eprintln!(
                "reset-replay disposition layer={} kind={:?}",
                descriptor.index(),
                descriptor.kind()
            );
        }
        assert_eq!((gdn_count, qsa_count), (36, 12));
        // The verified closed artifact/binder fixes the main vocabulary; PLE
        // hash-table vocabularies are separate and must not be used here.
        let vocabulary =
            Dimension::new(u64::from(crate::model_binding::qwen4exp_input::VOCABULARY))
                .expect("verified vocabulary refused");
        assert_eq!(vocabulary.get(), VOCABULARY as u32);
        let context_length = Dimension::new(u64::from(binding.input_constants().context_length()))
            .expect("verified context refused");
        let fresh = session
            .test_reset_replay_snapshot(binding)
            .expect("fresh session snapshot refused");
        assert!(
            fresh.has_prefix(0, [-1, -1]),
            "already-used session refused"
        );
        let mut baseline = Vec::new();
        baseline
            .try_reserve_exact(TOKENS.len())
            .expect("baseline retention allocation failed");
        output
            .test_reset_replay_record(true)
            .expect("logit observer refused");
        for (index, token) in TOKENS.into_iter().enumerate() {
            let greedy = QwenForward::step_cached(
                binding,
                TokenId::new(token, vocabulary).expect("fixed token refused"),
                Position::new(index as u64, context_length).expect("fixed position refused"),
                session,
                output,
                Some(&mut *cache),
                moe_cache,
                dense_cache,
            )
            .expect("cached baseline full forward refused");
            baseline.push(capture_committed(binding, session, output, greedy, index));
        }
        let moe_before_replay = moe_cache.counters();
        let dense_before_replay = dense_cache.counters();
        assert!(
            moe_before_replay.misses > 0 && moe_before_replay.upload_bytes > 0,
            "cached baseline did not populate selected expert weights"
        );
        assert!(
            dense_before_replay.matrices > 0 && dense_before_replay.hits > 0,
            "cached baseline did not use resident dense weights"
        );

        QwenForward::reset(session).expect("actual owner reset failed");
        let reset = session
            .test_reset_replay_snapshot(binding)
            .expect("reset state snapshot refused");
        assert!(
            fresh.numeric_eq(&reset),
            "reset did not clear complete committed state"
        );
        for (index, (token, expected)) in TOKENS.into_iter().zip(&baseline).enumerate() {
            let greedy = QwenForward::step_with_kar_ple_output(
                binding,
                TokenId::new(token, vocabulary).expect("fixed replay token refused"),
                Position::new(index as u64, context_length).expect("fixed replay position refused"),
                session,
                output,
                cache,
            )
            .expect("legacy uncached full forward refused");
            let actual = capture_committed(binding, session, output, greedy, index);
            assert!(
                actual.greedy == expected.greedy,
                "replay greedy mismatch at step {index}"
            );
            assert!(
                actual.logits.as_ref() == expected.logits.as_ref(),
                "full logit word mismatch at step {index}"
            );
            assert!(
                actual.state.numeric_eq(&expected.state),
                "complete committed numeric state mismatch at step {index}"
            );
            eprintln!("cache-reset-replay exact comparison passed at step={index}");
        }
        // The legacy pass must not borrow the immutable dense/MoE caches.
        // KAR remains selected and retained for both paths; its LRU contents
        // are deliberately outside recurrent-state equality.
        let moe_after_replay = moe_cache.counters();
        let dense_after_replay = dense_cache.counters();
        assert!(
            moe_before_replay.hits == moe_after_replay.hits
                && moe_before_replay.misses == moe_after_replay.misses
                && moe_before_replay.read_bytes == moe_after_replay.read_bytes
                && moe_before_replay.upload_bytes == moe_after_replay.upload_bytes
                && moe_before_replay.eviction_bytes == moe_after_replay.eviction_bytes,
            "legacy replay unexpectedly used the MoE weight cache"
        );
        assert!(
            dense_before_replay.hits == dense_after_replay.hits
                && dense_before_replay.matrices == dense_after_replay.matrices
                && dense_before_replay.read_bytes == dense_after_replay.read_bytes
                && dense_before_replay.upload_bytes == dense_after_replay.upload_bytes,
            "legacy replay unexpectedly used the dense weight cache"
        );
        output
            .test_reset_replay_record(false)
            .expect("logit observer did not drain");
        eprintln!(
            "cache-reset-replay numerical PASS cached=4 legacy=4 resets=1 logits_per_step=248320 gdn=36 qsa=12 host_retention_bound={charged} moe_hits={} moe_misses={} read_bytes={} upload_bytes={} eviction_bytes={} dense_hits={} dense_matrices={} dense_read_bytes={} dense_upload_bytes={}",
            moe_before_replay.hits,
            moe_before_replay.misses,
            moe_before_replay.read_bytes,
            moe_before_replay.upload_bytes,
            moe_before_replay.eviction_bytes,
            dense_before_replay.hits,
            dense_before_replay.matrices,
            dense_before_replay.read_bytes,
            dense_before_replay.upload_bytes,
        );
    }

    #[test]
    #[ignore = "one explicitly scheduled pinned KAR model load and NVIDIA GPU; no live-load duplication"]
    fn pinned_kar_cached_vs_legacy_same_session_reset_replays_all_logits_and_numeric_state() {
        let path = |name| {
            env::var_os(name)
                .map(PathBuf::from)
                .expect("missing pinned reset/replay test path")
        };
        let shard0 = VerifiedGgufFile::open(
            &path("LELEKA_STRA169_IQ3S_SHARD0"),
            "sha256:4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3",
        )
        .expect("pinned reset/replay shard0 verification failed");
        let shard1 = VerifiedGgufFile::open(
            &path("LELEKA_STRA169_IQ3S_SHARD1"),
            "sha256:316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113",
        )
        .expect("pinned reset/replay shard1 verification failed");
        let artifact = Qwen4ExpArtifact::bind(shard0, shard1)
            .expect("pinned reset/replay artifact binding failed");
        let binding = ModelBinding::from_artifact_with_pinned_kar_ple(
            artifact,
            &path("LELEKA_STRA169_KAR_ARCHIVE"),
            &path("LELEKA_STRA169_KAR_STAGING"),
        )
        .expect("pinned reset/replay KAR binding failed");
        let driver = Driver::load().expect("reset/replay CUDA driver load failed");
        let device = driver
            .device(0)
            .expect("reset/replay device selection failed");
        let context = Rc::new(
            device
                .create_context(DEVICE_BUDGET)
                .expect("reset/replay Context refused"),
        );
        let output =
            OutputStage::load(&binding, context.as_ref()).expect("resident head load failed");
        let mut cache = KarPleCache::new(
            context.as_ref(),
            binding
                .kar_ple_binding()
                .expect("pinned KAR provider missing"),
        )
        .expect("resident KAR cache load failed");
        let mut moe_cache = MoeWeightCache::new(&binding, context.as_ref())
            .expect("actor-owned MoE weight cache load failed");
        let dense_cache = DenseWeightCache::new(&binding, context.as_ref())
            .expect("actor-owned dense weight cache load failed");
        let mut session = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
        check_on_loaded(
            &binding,
            &mut session,
            &output,
            &mut cache,
            &mut moe_cache,
            &dense_cache,
        );
        drop(session);
        // Attempt both explicit cache closes before checking either result.
        let moe_closed = moe_cache.close();
        let dense_closed = dense_cache.close();
        drop(cache);
        drop(output);
        let synchronized = context.synchronize();
        let allocated = context.allocated_bytes();
        let closed = Rc::try_unwrap(context)
            .unwrap_or_else(|_| panic!("reset/replay Context still borrowed"))
            .close();
        assert!(moe_closed.is_ok(), "MoE cache teardown failed");
        assert!(dense_closed.is_ok(), "dense cache teardown failed");
        assert!(
            synchronized.is_ok(),
            "reset/replay final synchronization failed"
        );
        assert_eq!(allocated, 0, "owned device buffers retained after teardown");
        assert!(closed.is_ok(), "reset/replay Context teardown failed");
        eprintln!("cache-reset-replay teardown PASS allocated_bytes=0");
    }
}

/// Fixed operator labels only; diagnostics never contain request/model data.
#[derive(Debug)]
enum ForwardPhase {
    Input,
    ReadAttention,
    Ple,
    Gdn,
    QsaIndex,
    QsaAttention,
    GrAttentionInject,
    GrFfn,
    MoeRoute,
    MoeExpert,
    GrFfnInject,
    Output,
}

use super::{dense_weight_cache::DenseWeightCache, moe_weight_cache::MoeWeightCache};
pub(crate) struct QwenForward;

#[cfg(test)]
mod tests;

mod impl_prefillstepproduct;
#[allow(unused_imports)]
use impl_prefillstepproduct::diagnose;
mod impl_qwenforward;
mod read_layer_attention_fn;
#[allow(unused_imports)]
use read_layer_attention_fn::read_layer_attention;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
use read_layer_attention_fn::prepare_layer_attention_micro;
#[allow(unused_imports)]
use read_layer_attention_fn::validate_layer_plan;
#[allow(unused_imports)]
use read_layer_attention_fn::validate_descriptors;
