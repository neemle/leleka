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
impl PrefillStepProduct {
    pub(super) fn mtp_source<'a>(
        &'a self,
        binding: &ModelBinding,
        session: &QwenSession<'_>,
    ) -> Result<(TokenId, Position, &'a [f32], TargetStepOrigin)> {
        self.origin.validate(session)?;
        if !self.binding.matches(&binding.identity())
            || self.streams.len() != 10240
            || self.streams.iter().any(|value| !value.is_finite())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok((
            self.token,
            self.position,
            &self.streams,
            self.origin.clone(),
        ))
    }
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
impl TargetStepProduct {
    /// Observation only: validates the actual current committed product first.
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn test_prefix_residual(
        &self,
        binding: &ModelBinding,
        session: &QwenSession<'_>,
    ) -> Result<Box<[u32]>> {
        let (_, _, values, _) = self.mtp_source(binding, session)?;
        Ok(values.iter().map(|value| value.to_bits()).collect())
    }

    pub(super) fn mtp_source<'a>(
        &'a self,
        binding: &ModelBinding,
        session: &QwenSession<'_>,
    ) -> Result<(TokenId, Position, &'a [f32], TargetStepOrigin)> {
        self.origin.validate(session)?;
        if !self.binding.matches(&binding.identity())
            || self.streams.len() != 10240
            || self.streams.iter().any(|v| !v.is_finite())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok((
            self.token,
            self.position,
            &self.streams,
            self.origin.clone(),
        ))
    }

    pub(crate) fn predicted(&self, session: &QwenSession<'_>) -> Result<TokenId> {
        self.origin.validate(session)?;
        Ok(self.predicted)
    }
    pub(super) fn position(&self, session: &QwenSession<'_>) -> Result<Position> {
        self.origin.validate(session)?;
        Ok(self.position)
    }
    pub(super) fn streams(
        &self,
        binding: &ModelBinding,
        token: TokenId,
        position: Position,
        session: &QwenSession<'_>,
    ) -> Result<&[f32]> {
        self.origin.validate(session)?;
        if !self.binding.matches(&binding.identity())
            || self.token != token
            || self.position != position
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(&self.streams)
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

/// Stderr failures cannot replace the original stage error or alter rollback.
fn diagnose<T>(phase: ForwardPhase, layer: u32, pos: Position, result: Result<T>) -> Result<T> {
    result.inspect_err(|error| {
        use std::io::Write;
        let _ = writeln!(
            std::io::stderr().lock(),
            "leleka-native phase={phase:?} layer={layer} position={} error={error:?}",
            pos.get(),
        );
    })
}

use super::{dense_weight_cache::DenseWeightCache, moe_weight_cache::MoeWeightCache};
pub(crate) struct QwenForward;

impl QwenForward {
    pub(crate) fn step(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
    ) -> Result<TokenId> {
        Self::step_inner(binding, token, pos, session, None, None)
    }

    /// Complete-forward entry retains the loaded output head across tokens.
    /// Unsupported stages abort the same transaction without state publication.
    pub(crate) fn step_with_output(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
    ) -> Result<TokenId> {
        Self::step_inner(binding, token, pos, session, Some(output), None)
    }

    /// Explicit loaded KAR provider. Cache lifetime is borrowed from the
    /// caller's stable owner-thread Context; it is never self-referential.
    pub(crate) fn step_with_kar_ple_output(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        cache: &mut KarPleCache<'_>,
    ) -> Result<TokenId> {
        Self::step_inner(binding, token, pos, session, Some(output), Some(cache))
    }

    fn step_inner(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: Option<&OutputStage<'_, '_>>,
        kar_cache: Option<&mut KarPleCache<'_>>,
    ) -> Result<TokenId> {
        Self::step_core(
            binding, token, pos, session, output, kar_cache, None, None, false, false,
        )
        .and_then(|(predicted, _)| predicted.ok_or(Error::IdentityMismatch))
    }

    /// Retain the pre-output four-stream residual only for explicit MTP use.
    /// Native/KAR callers above keep their original allocation and math path.
    pub(crate) fn step_for_mtp(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
    ) -> Result<TargetStepProduct> {
        Self::step_for_mtp_cached(binding, token, pos, session, output, kar_cache, None, None)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_cached(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'_>,
        dense_cache: &DenseWeightCache<'_>,
    ) -> Result<TokenId> {
        Self::step_core(
            binding,
            token,
            pos,
            session,
            Some(output),
            kar_cache,
            Some(moe_cache),
            Some(dense_cache),
            false,
            false,
        )
        .and_then(|(token, _)| token.ok_or(Error::IdentityMismatch))
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_for_mtp_cached(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: Option<&mut MoeWeightCache<'_>>,
        dense_cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<TargetStepProduct> {
        let (predicted, streams) = Self::step_core(
            binding,
            token,
            pos,
            session,
            Some(output),
            kar_cache,
            moe_cache,
            dense_cache,
            true,
            false,
        )?;
        Ok(TargetStepProduct {
            binding: binding.identity(),
            token,
            position: pos,
            predicted: predicted.ok_or(Error::IdentityMismatch)?,
            streams: streams.ok_or(Error::IdentityMismatch)?,
            origin: session.target_origin()?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_for_mtp_cached(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'_>,
        dense_cache: &DenseWeightCache<'_>,
    ) -> Result<PrefillStepProduct> {
        let (predicted, streams) = Self::step_core(
            binding,
            token,
            pos,
            session,
            Some(output),
            kar_cache,
            Some(moe_cache),
            Some(dense_cache),
            true,
            true,
        )?;
        if predicted.is_some() {
            return Err(Error::IdentityMismatch);
        }
        Ok(PrefillStepProduct {
            binding: binding.identity(),
            token,
            position: pos,
            streams: streams.ok_or(Error::IdentityMismatch)?,
            origin: session.target_origin()?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn step_core(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: Option<&OutputStage<'_, '_>>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        mut moe_cache: Option<&mut MoeWeightCache<'_>>,
        dense_cache: Option<&DenseWeightCache<'_>>,
        capture_mtp: bool,
        prefill_only: bool,
    ) -> Result<StepCoreResult> {
        let mut streams = None;
        let predicted = session.transact_completion(token, pos, &binding.identity(), |txn| {
            // Validate the complete producer-bound descriptor sequence before
            // touching any model rows or invoking a stage.
            let layer_bound = validate_layer_plan(binding)?;
            if let Some(cache) = dense_cache {
                cache.validate(binding)?;
            }
            if let Some(cache) = moe_cache.as_deref_mut() {
                let context = txn.cuda_context()?;
                if dense_cache
                    .map(|dense| dense.gdn_four_borrow(binding, context))
                    .transpose()?
                    .unwrap_or(false)
                {
                    cache.reserve_mmq_transient(binding, context, super::gdn::FOUR_BORROW_BYTES)?;
                } else {
                    cache.prepare_step(binding, txn.cuda_context()?)?;
                }
            }

            // A forward without its output head can never publish, so refuse
            // before reading any row or running any layer. Everything above
            // keeps its precedence; nothing has been staged yet.
            let output = output.ok_or(Error::Unsupported(Stage::Output))?;

            let input = diagnose(
                ForwardPhase::Input,
                0,
                pos,
                match (binding.kar_ple_binding(), kar_cache) {
                    (None, None) => InputStage::consume(binding, token, pos, txn),
                    (Some(_), Some(cache)) => {
                        InputStage::consume_kar(binding, cache, token, pos, txn)
                    }
                    // Never interpret a missing or wrong loaded provider as a
                    // request to switch modes or fall back to the native rows.
                    _ => Err(Error::IdentityMismatch),
                },
            )?;

            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            if super::oracle_capture::enabled() {
                super::oracle_capture::stage_f32(-1, "input_residual", input.streams().values())?;
                super::oracle_capture::stage_f32(
                    -1,
                    "embedding",
                    input
                        .streams()
                        .values()
                        .get(..2560)
                        .ok_or(Error::InvalidDimension)?,
                )?;
            }
            txn.stage_input(input)?;

            let mut previous = None;
            for descriptor in binding.ordered_layers() {
                #[cfg(test)]
                eprintln!("integration: starting layer {}", descriptor.index());
                let layer = LayerId::new(u64::from(descriptor.index()), layer_bound)?;
                #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                if super::oracle_capture::enabled() {
                    super::oracle_capture::begin(pos.get(), layer.get() as i32)?;
                }

                let mut residual = diagnose(
                    ForwardPhase::ReadAttention,
                    layer.get(),
                    pos,
                    read_layer_attention(binding, layer, previous.as_ref(), txn, dense_cache),
                )?;

                #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                if super::oracle_capture::enabled() {
                    super::oracle_capture::stage_current(
                        "gr_attention_mixed",
                        residual.ready().mixed(),
                    )?;
                    super::oracle_capture::stage_current(
                        "gr_attention_inject",
                        residual.ready().oracle_inject(),
                    )?;
                }
                let injected_result = (|| {
                    let injected = match descriptor.kind() {
                        BoundLayerKind::Gdn => {
                            let prior = txn.gdn_prior(layer)?;
                            let mut attention = diagnose(
                                ForwardPhase::Gdn,
                                layer.get(),
                                pos,
                                GdnStage::step(
                                    binding,
                                    layer,
                                    residual.ready(),
                                    &prior,
                                    txn,
                                    dense_cache,
                                ),
                            )?;
                            attention.validate_origin(&binding.identity())?;
                            attention.identity().validate(token, pos, layer)?;
                            let pending = attention.take_pending()?;
                            txn.stage_gdn(&prior, pending)?;

                            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                            if super::oracle_capture::enabled() {
                                super::oracle_capture::stage_current(
                                    "attention_output",
                                    attention.output(),
                                )?;
                            }
                            diagnose(
                                ForwardPhase::GrAttentionInject,
                                layer.get(),
                                pos,
                                GrStage::inject(
                                    binding,
                                    &mut residual,
                                    attention.output(),
                                    attention.identity(),
                                    txn,
                                ),
                            )?
                        }
                        BoundLayerKind::Qsa => {
                            let attention = {
                                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                                let native = dense_cache
                                    .filter(|cache| cache.has_native_qsa())
                                    .map(|cache| {
                                        diagnose(
                                            ForwardPhase::QsaAttention,
                                            layer.get(),
                                            pos,
                                            QsaAttentionStage::decode_native(
                                                binding,
                                                layer,
                                                residual.ready(),
                                                txn,
                                                cache,
                                            ),
                                        )
                                    })
                                    .transpose()?;
                                #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
                                let native = None;
                                if let Some(completed) = native {
                                    completed
                                } else {
                                    let prior = txn.qsa_prior(layer)?;
                                    let mut prepared = diagnose(
                                        ForwardPhase::QsaIndex,
                                        layer.get(),
                                        pos,
                                        QsaIndexStage::prepare(
                                            binding,
                                            layer,
                                            residual.ready(),
                                            pos,
                                            &prior,
                                            txn,
                                            dense_cache,
                                        ),
                                    )?;
                                    prepared.validate_origin(&binding.identity(), layer)?;
                                    prepared.identity().validate(token, pos, layer)?;
                                    let pending = prepared.take_pending()?;
                                    txn.stage_qsa(&prior, pending)?;
                                    let attention = diagnose(
                                        ForwardPhase::QsaAttention,
                                        layer.get(),
                                        pos,
                                        QsaAttentionStage::decode_with_scratch(
                                            binding,
                                            layer,
                                            prepared,
                                            txn,
                                            dense_cache,
                                            dense_cache.and_then(
                                                DenseWeightCache::qsa_attention_workspace,
                                            ),
                                        ),
                                    )?;
                                    attention
                                }
                            };
                            attention.validate_origin(&binding.identity(), layer)?;
                            attention.identity().validate(token, pos, layer)?;

                            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                            if super::oracle_capture::enabled() {
                                super::oracle_capture::stage_current(
                                    "attention_output",
                                    attention.output(),
                                )?;
                            }
                            diagnose(
                                ForwardPhase::GrAttentionInject,
                                layer.get(),
                                pos,
                                GrStage::inject(
                                    binding,
                                    &mut residual,
                                    attention.output(),
                                    attention.identity(),
                                    txn,
                                ),
                            )?
                        }
                    };
                    Ok(injected)
                })();
                let injected = residual.finish(injected_result)?;
                #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                if super::oracle_capture::enabled() {
                    super::oracle_capture::stage_current(
                        "residual_after_attention",
                        injected.streams(),
                    )?;
                }

                let mut ffn = diagnose(
                    ForwardPhase::GrFfn,
                    layer.get(),
                    pos,
                    GrStage::read_ffn(binding, layer, &injected, txn, dense_cache),
                )?;

                #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                if super::oracle_capture::enabled() {
                    super::oracle_capture::stage_current("gr_ffn_mixed", ffn.ready().mixed())?;
                    super::oracle_capture::stage_current(
                        "gr_ffn_inject",
                        ffn.ready().oracle_inject(),
                    )?;
                }
                let completed_result = (|| {
                    let route = diagnose(
                        ForwardPhase::MoeRoute,
                        layer.get(),
                        pos,
                        MoeRouteStage::route_from_ffn(
                            binding,
                            layer,
                            ffn.ready(),
                            txn,
                            dense_cache,
                        ),
                    )?;

                    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                    if super::oracle_capture::enabled() {
                        let ids =
                            std::array::from_fn::<_, 10, _>(|i| route.experts()[i].get() as i32);
                        let weights = std::array::from_fn::<_, 10, _>(|i| route.weights()[i].get());
                        super::oracle_capture::stage_i32(layer.get() as i32, "router_ids", &ids)?;
                        super::oracle_capture::stage_current("router_weights", &weights)?;
                    }
                    let experts = diagnose(
                        ForwardPhase::MoeExpert,
                        layer.get(),
                        pos,
                        MoeExpertStage::execute(
                            binding,
                            layer,
                            route,
                            ffn.ready(),
                            txn,
                            moe_cache.as_deref_mut(),
                        ),
                    )?;
                    experts.validate_origin(&binding.identity())?;
                    experts.identity().validate(token, pos, layer)?;

                    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                    if super::oracle_capture::enabled() {
                        super::oracle_capture::stage_current("combined_output", experts.output())?;
                    }
                    let completed = diagnose(
                        ForwardPhase::GrFfnInject,
                        layer.get(),
                        pos,
                        GrStage::inject(
                            binding,
                            &mut ffn,
                            experts.output(),
                            experts.identity(),
                            txn,
                        ),
                    )?;
                    Ok(completed)
                })();
                let completed = ffn.finish(completed_result)?;

                #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                if super::oracle_capture::enabled() {
                    super::oracle_capture::stage_current(
                        "residual_after_moe",
                        completed.streams(),
                    )?;
                }
                txn.mark_layer_complete(&completed)?;
                previous = Some(completed);
            }
            let final_residual = previous.as_ref().ok_or(Error::InvalidDimension)?;
            let predicted = if prefill_only {
                txn.finish_prefill(final_residual)?;
                None
            } else {
                let logits = diagnose(
                    ForwardPhase::Output,
                    binding.layer_count().saturating_sub(1),
                    pos,
                    output.logits_cached(binding, final_residual, txn, dense_cache),
                )?;
                #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                output.test_reset_replay_capture(&logits)?;
                Some(txn.finish_forward(logits)?)
            };
            if capture_mtp {
                let mut owned = Vec::new();
                owned
                    .try_reserve_exact(10240)
                    .map_err(|_| Error::InputAllocation)?;
                owned.extend_from_slice(final_residual.streams());
                streams = Some(owned.into_boxed_slice());
            }
            Ok(predicted)
        })?;
        // A failed commit never exposes the local candidate to a draft caller.
        Ok((predicted, streams))
    }

    pub(crate) fn reset(session: &mut QwenSession<'_>) -> Result<()> {
        session.reset()
    }
}

/// The layer-one path consumes and stages the real PLE producer before GR.
/// This helper is also the entry for later layers when their FFN provider is
/// connected; it cannot manufacture a missing preceding residual.
fn read_layer_attention<'cache, 'ctx>(
    binding: &ModelBinding,
    layer: LayerId,
    previous: Option<&InjectedResidual>,
    txn: &mut QwenStepTxn,
    cache: Option<&'cache DenseWeightCache<'ctx>>,
) -> Result<GrRead<'cache, 'ctx>> {
    match layer.get() {
        0 => {
            if previous.is_some() {
                return Err(Error::IdentityMismatch);
            }
            GrStage::apply(binding, layer, txn, cache)
        }
        1 => {
            let previous = previous.ok_or(Error::IdentityMismatch)?;
            let prior = txn.ple_prior()?;
            let mut ple = diagnose(
                ForwardPhase::Ple,
                layer.get(),
                txn.position(),
                InputStage::apply_ple_cached(binding, previous, &prior, txn, cache),
            )?;
            ple.validate_origin(&binding.identity())?;
            ple.identity()
                .validate(txn.token(), txn.position(), layer)?;

            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            if super::oracle_capture::enabled() {
                super::oracle_capture::stage_f32(1, "ple_residual", ple.streams())?;
            }
            let pending = ple.take_pending()?;
            txn.stage_ple(&prior, pending)?;
            GrStage::read_attention_after_ple(binding, layer, &ple, txn, cache)
        }
        _ => GrStage::read_attention(
            binding,
            layer,
            previous.ok_or(Error::IdentityMismatch)?,
            txn,
            cache,
        ),
    }
}

/// Mint the actual row input without performing a scalar GR read. The real
/// layer-one PLE history still advances in chronological transaction order;
/// the caller completes GR only after collecting the genuine micro-window.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn prepare_layer_attention_micro(
    binding: &ModelBinding,
    layer: LayerId,
    previous: Option<&InjectedResidual>,
    txn: &mut QwenStepTxn,
    cache: &DenseWeightCache<'_>,
    ple_micro: Option<&mut super::input::PleMicroBatchReady<'_>>,
) -> Result<super::gr::GrMicroInput> {
    match layer.get() {
        0 => {
            if previous.is_some() {
                return Err(Error::IdentityMismatch);
            }
            GrStage::prepare_micro_initial(binding, layer, txn)
        }
        1 => {
            let previous = previous.ok_or(Error::IdentityMismatch)?;
            let prior = txn.ple_prior()?;
            let mut ple = diagnose(
                ForwardPhase::Ple,
                layer.get(),
                txn.position(),
                match ple_micro {
                    Some(batch) => batch.take_ready(binding, previous, &prior, txn),
                    None => {
                        InputStage::apply_ple_cached(binding, previous, &prior, txn, Some(cache))
                    }
                },
            )?;
            ple.validate_origin(&binding.identity())?;
            ple.identity()
                .validate(txn.token(), txn.position(), layer)?;
            let pending = ple.take_pending()?;
            txn.stage_ple(&prior, pending)?;
            GrStage::prepare_micro_after_ple(binding, layer, &ple, txn)
        }
        _ => GrStage::prepare_micro_after_ffn(
            binding,
            layer,
            previous.ok_or(Error::IdentityMismatch)?,
            txn,
        ),
    }
}

fn validate_layer_plan(binding: &ModelBinding) -> Result<Dimension> {
    validate_descriptors(
        binding.layer_count(),
        binding
            .ordered_layers()
            .iter()
            .map(|layer| (layer.index(), layer.kind())),
    )
}

fn validate_descriptors(
    count: u32,
    descriptors: impl ExactSizeIterator<Item = (u32, BoundLayerKind)>,
) -> Result<Dimension> {
    let bound = Dimension::new(u64::from(count))?;
    let expected_len = usize::try_from(count).map_err(|_| Error::Overflow)?;
    if descriptors.len() != expected_len {
        return Err(Error::InvalidDimension);
    }
    for (index, (layer_index, kind)) in descriptors.enumerate() {
        let expected = u32::try_from(index).map_err(|_| Error::Overflow)?;
        if layer_index != expected {
            return Err(Error::InvalidLayer);
        }
        let _checked = LayerId::new(u64::from(layer_index), bound)?;
        match kind {
            BoundLayerKind::Gdn | BoundLayerKind::Qsa => {}
        }
    }
    Ok(bound)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_validation_requires_the_exact_contiguous_closed_sequence() {
        assert_eq!(
            validate_descriptors(
                3,
                [
                    (0, BoundLayerKind::Gdn),
                    (1, BoundLayerKind::Qsa),
                    (2, BoundLayerKind::Gdn),
                ]
                .into_iter(),
            ),
            Ok(Dimension::new(3).unwrap())
        );
        assert_eq!(
            validate_descriptors(
                2,
                [(0, BoundLayerKind::Gdn), (0, BoundLayerKind::Qsa)].into_iter(),
            ),
            Err(Error::InvalidLayer)
        );
        assert_eq!(
            validate_descriptors(
                2,
                [(0, BoundLayerKind::Gdn), (2, BoundLayerKind::Qsa)].into_iter(),
            ),
            Err(Error::InvalidLayer)
        );
        assert_eq!(
            validate_descriptors(
                1,
                [(0, BoundLayerKind::Qsa), (1, BoundLayerKind::Gdn)].into_iter()
            ),
            Err(Error::InvalidDimension)
        );
        assert_eq!(
            validate_descriptors(0, std::iter::empty()),
            Err(Error::InvalidDimension)
        );
    }

    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    #[test]
    #[ignore = "requires the two exact pinned IQ3_S GGUF shards and an available NVIDIA GPU"]
    fn pinned_artifact_refuses_missing_output_before_layers_without_state_commit() {
        use crate::model_binding::qwen4exp_input::ModelBinding;
        use leleka_cuda_driver::Driver;
        use leleka_model_format::{gguf::VerifiedGgufFile, qwen4exp::Qwen4ExpArtifact};
        use std::{env, path::PathBuf, rc::Rc};

        const SHARD0_SHA256: &str =
            "sha256:4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3";
        const SHARD1_SHA256: &str =
            "sha256:316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113";

        // Paths are supplied only by the operator for this ignored test; the
        // artifact identities remain fixed in source and cannot be overridden.
        let shard0_path = env::var_os("LELEKA_STRA169_IQ3S_SHARD0")
            .map(PathBuf::from)
            .unwrap_or_else(|| panic!("missing pinned shard 0 test path"));
        let shard1_path = env::var_os("LELEKA_STRA169_IQ3S_SHARD1")
            .map(PathBuf::from)
            .unwrap_or_else(|| panic!("missing pinned shard 1 test path"));

        let shard0 = VerifiedGgufFile::open(&shard0_path, SHARD0_SHA256)
            .unwrap_or_else(|_| panic!("pinned shard 0 verification failed"));
        let shard1 = VerifiedGgufFile::open(&shard1_path, SHARD1_SHA256)
            .unwrap_or_else(|_| panic!("pinned shard 1 verification failed"));
        let artifact = Qwen4ExpArtifact::bind(shard0, shard1)
            .unwrap_or_else(|error| panic!("pinned Qwen artifact binding failed: {error}"));
        let binding = ModelBinding::from_artifact(artifact)
            .unwrap_or_else(|_| panic!("pinned runtime binding failed"));

        let driver = Driver::load().unwrap_or_else(|_| panic!("CUDA driver load failed"));
        let device = driver
            .device(0)
            .unwrap_or_else(|_| panic!("CUDA device selection failed"));
        let context = device
            .create_context(64 * 1024 * 1024)
            .unwrap_or_else(|_| panic!("CUDA context creation failed"));
        let context = Rc::new(context);
        let mut session = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));

        let token = TokenId::new(0, Dimension::new(248_320).unwrap()).unwrap();
        let position = Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap();
        let identity = binding.identity();
        assert_eq!(
            QwenForward::step(&binding, token, position, &mut session),
            Err(Error::Unsupported(Stage::Output))
        );

        // Verify rollback in a no-GPU transaction at the same position. The
        // deliberate error keeps this inspection transaction unpublished.
        let state_probe = session.transact(token, position, &identity, |txn| {
            assert_eq!(txn.input_predecessors()?, [-1, -1]);
            let layers = Dimension::new(u64::from(binding.layer_count()))?;
            for descriptor in binding.ordered_layers() {
                let layer = LayerId::new(u64::from(descriptor.index()), layers)?;
                match descriptor.kind() {
                    BoundLayerKind::Gdn => assert_eq!(txn.gdn_prior(layer)?.next_position(), 0),
                    BoundLayerKind::Qsa => assert_eq!(txn.qsa_prior(layer)?.next_position(), 0),
                }
            }
            assert_eq!(txn.ple_prior()?.next_position(), 0);
            Err(Error::NonFinite)
        });
        assert_eq!(state_probe, Err(Error::NonFinite));
    }

    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    #[test]
    #[ignore = "requires exact pinned shards, qualified QSA assets and an available NVIDIA GPU"]
    fn pinned_artifact_two_tokens_finish_all_layers_and_commit_state() {
        use crate::model_binding::qwen4exp_input::ModelBinding;
        use leleka_cuda_driver::Driver;
        use leleka_model_format::{gguf::VerifiedGgufFile, qwen4exp::Qwen4ExpArtifact};
        use std::{env, path::PathBuf, rc::Rc};

        let path = |name| {
            env::var_os(name)
                .map(PathBuf::from)
                .expect("missing pinned test path")
        };
        // Neither the supplied path nor the test can override the model identity.
        let shard0 = VerifiedGgufFile::open(
            &path("LELEKA_STRA169_IQ3S_SHARD0"),
            "sha256:4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3",
        )
        .expect("pinned shard 0 verification failed");
        let shard1 = VerifiedGgufFile::open(
            &path("LELEKA_STRA169_IQ3S_SHARD1"),
            "sha256:316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113",
        )
        .expect("pinned shard 1 verification failed");
        let artifact = Qwen4ExpArtifact::bind(shard0, shard1)
            .unwrap_or_else(|error| panic!("pinned artifact binding failed: {error}"));
        let binding = ModelBinding::from_artifact(artifact).expect("runtime binding failed");
        eprintln!("integration: exact artifact and all role descriptors bound");

        let driver = Driver::load().expect("CUDA driver load failed");
        let device = driver.device(0).expect("CUDA device selection failed");
        let context = Rc::new(
            device
                .create_context(1024 * 1024 * 1024)
                .expect("CUDA context creation failed"),
        );
        let output =
            OutputStage::load(&binding, context.as_ref()).expect("output head load failed");
        let mut session = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
        let vocabulary = Dimension::new(248_320).unwrap();
        let context_length = crate::qwen_forward::contract::position_dimension();

        // Synthetic public token IDs, never a captured user request. A finite
        // bounded result proves composition only, not independent model parity.
        for (position, id) in [0, 1].into_iter().enumerate() {
            let token = TokenId::new(id, vocabulary).unwrap();
            let position = Position::new(position as u64, context_length).unwrap();
            let greedy =
                QwenForward::step_with_output(&binding, token, position, &mut session, &output)
                    .unwrap_or_else(|error| {
                        panic!("full forward at {} failed: {error:?}", position.get())
                    });
            assert!(greedy.get() < 248_320);
            eprintln!(
                "integration: 48 layers and finite head completed at {}, greedy={}",
                position.get(),
                greedy.get()
            );
        }
        let identity = binding.identity();
        let inspected = session.transact(
            TokenId::new(1, vocabulary).unwrap(),
            Position::new(2, context_length).unwrap(),
            &identity,
            |txn| {
                assert_eq!(txn.input_predecessors()?, [0, 1]);
                assert_eq!(txn.ple_prior()?.next_position(), 2);
                let layers = Dimension::new(u64::from(binding.layer_count()))?;
                for descriptor in binding.ordered_layers() {
                    let layer = LayerId::new(u64::from(descriptor.index()), layers)?;
                    match descriptor.kind() {
                        BoundLayerKind::Gdn => assert_eq!(txn.gdn_prior(layer)?.next_position(), 2),
                        BoundLayerKind::Qsa => assert_eq!(txn.qsa_prior(layer)?.next_position(), 2),
                    }
                }
                Err(Error::NonFinite) // Never publish the inspection transaction.
            },
        );
        assert_eq!(inspected, Err(Error::NonFinite));
    }
}
