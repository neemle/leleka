//! GPU test: cached forward and legacy replay agree numerically across an actual reset of the same session (not two
//! fresh requests), with the cache counters unchanged and only equality and bounded counts reported, never tensor
//! words.

use super::{
    BoundLayerKind, DenseWeightCache, Dimension, KarPleCache, ModelBinding, MoeWeightCache, OutputStage, Position,
    QwenForward, QwenSession, Result, StepCaches, StepRequest, TokenId, validate_layer_plan,
};
use crate::qwen_forward::loaded_target_owners::LoadedTargetOwners;
use crate::qwen_forward::{
    dense_weight_cache::DenseCacheCounters, moe_weight_cache::WeightCacheCounters, session::ResetReplaySnapshot,
};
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
    let logits = output.test_reset_replay_take_logits().expect("committed logit observation missing");
    assert_eq!(logits.len(), VOCABULARY, "full vocabulary observation required");
    assert!(greedy.get() < VOCABULARY as u32, "greedy outside vocabulary");
    let state = session.test_reset_replay_snapshot(binding).expect("committed numeric state snapshot refused");
    let predecessors =
        if index == 0 { [-1, TOKENS[0] as i32] } else { [TOKENS[index - 1] as i32, TOKENS[index] as i32] };
    assert!(state.has_prefix((index + 1) as u64, predecessors), "committed prefix metadata differs");
    let retained = state
        .retained_bytes()
        .and_then(|n| n.checked_add(logits.len().checked_mul(4)?))
        .expect("retained prefix byte extent overflow");
    assert!(retained <= PREFIX_BOUND, "retained prefix exceeds predeclared bound");
    CapturedStep { state, logits, greedy: greedy.get() }
}

/// The fixed token and position bounds of the verified pinned model.
#[derive(Clone, Copy)]
struct Fixed {
    vocabulary: Dimension,
    context_length: Dimension,
}

/// Host budget, KAR selection and the pinned topology; returns the charged retention bound.
fn assert_topology(binding: &ModelBinding) -> usize {
    let charged = PREFIX_BOUND.checked_mul(6).expect("reset/replay retention extent overflow");
    assert!(charged <= HOST_RETENTION_LIMIT, "reset/replay host budget refused");
    assert!(binding.kar_ple_binding().is_some(), "explicit pinned KAR required");
    let layer_bound = validate_layer_plan(binding).expect("verified topology refused");
    assert_eq!(layer_bound.get(), 48, "pinned complete topology required");
    let mut gdn_count = 0;
    let mut qsa_count = 0;
    for descriptor in binding.ordered_layers() {
        match descriptor.kind() {
            BoundLayerKind::Gdn => gdn_count += 1,
            BoundLayerKind::Qsa => qsa_count += 1,
        }
        eprintln!("reset-replay disposition layer={} kind={:?}", descriptor.index(), descriptor.kind());
    }
    assert_eq!((gdn_count, qsa_count), (36, 12));
    charged
}

fn fixed_dimensions(binding: &ModelBinding) -> Fixed {
    // The verified closed artifact/binder fixes the main vocabulary; PLE
    // hash-table vocabularies are separate and must not be used here.
    let vocabulary = Dimension::new(u64::from(crate::model_binding::weight_binding::VOCABULARY))
        .expect("verified vocabulary refused");
    assert_eq!(vocabulary.get(), VOCABULARY as u32);
    let context_length =
        Dimension::new(u64::from(binding.input_constants().serving_context_cells())).expect("verified context refused");
    Fixed { vocabulary, context_length }
}

/// The model, output stage and fixed bounds one reset/replay run drives.
struct Run<'a, 'o, 's> {
    binding: &'a ModelBinding,
    output: &'a OutputStage<'o, 's>,
    fixed: Fixed,
}

impl Run<'_, '_, '_> {
    /// The cached forward over `TOKENS`, capturing every committed step.
    fn cached_baseline(
        &self,
        session: &mut QwenSession<'_>,
        cache: &mut KarPleCache<'_>,
        moe_cache: &mut MoeWeightCache<'_>,
        dense_cache: &DenseWeightCache<'_>,
    ) -> Vec<CapturedStep> {
        let mut baseline = Vec::new();
        baseline.try_reserve_exact(TOKENS.len()).expect("baseline retention allocation failed");
        self.output.test_reset_replay_record(true).expect("logit observer refused");
        for (index, token) in TOKENS.into_iter().enumerate() {
            let request = StepRequest {
                binding: self.binding,
                token: TokenId::new(token, self.fixed.vocabulary).expect("fixed token refused"),
                position: Position::new(index as u64, self.fixed.context_length).expect("fixed position refused"),
            };
            let caches = StepCaches { kar: Some(&mut *cache), moe: Some(&mut *moe_cache), dense: Some(dense_cache) };
            let greedy = QwenForward::step_cached(request, session, self.output, caches)
                .expect("cached baseline full forward refused");
            baseline.push(capture_committed(self.binding, session, self.output, greedy, index));
        }
        baseline
    }

    fn replay_step(
        &self,
        index: usize,
        session: &mut QwenSession<'_>,
        cache: &mut KarPleCache<'_>,
        expected: &CapturedStep,
    ) {
        let request = StepRequest {
            binding: self.binding,
            token: TokenId::new(TOKENS[index], self.fixed.vocabulary).expect("fixed replay token refused"),
            position: Position::new(index as u64, self.fixed.context_length).expect("fixed replay position refused"),
        };
        let greedy = QwenForward::step_with_kar_ple_output(request, session, self.output, cache)
            .expect("legacy uncached full forward refused");
        let actual = capture_committed(self.binding, session, self.output, greedy, index);
        assert!(actual.greedy == expected.greedy, "replay greedy mismatch at step {index}");
        assert!(actual.logits.as_ref() == expected.logits.as_ref(), "full logit word mismatch at step {index}");
        assert!(actual.state.numeric_eq(&expected.state), "complete committed numeric state mismatch at step {index}");
        eprintln!("cache-reset-replay exact comparison passed at step={index}");
    }

    /// The legacy uncached forward over the same tokens, compared with the baseline.
    fn legacy_replay(&self, session: &mut QwenSession<'_>, cache: &mut KarPleCache<'_>, baseline: &[CapturedStep]) {
        for (index, expected) in baseline.iter().enumerate() {
            self.replay_step(index, session, cache, expected);
        }
    }
}

fn assert_baseline_populated(moe: &WeightCacheCounters, dense: &DenseCacheCounters) {
    assert!(moe.misses > 0 && moe.upload_bytes > 0, "cached baseline did not populate selected expert weights");
    assert!(dense.matrices > 0 && dense.hits > 0, "cached baseline did not use resident dense weights");
}

fn assert_moe_unchanged(before: &WeightCacheCounters, after: &WeightCacheCounters) {
    assert!(
        before.hits == after.hits
            && before.misses == after.misses
            && before.read_bytes == after.read_bytes
            && before.upload_bytes == after.upload_bytes
            && before.eviction_bytes == after.eviction_bytes,
        "legacy replay unexpectedly used the MoE weight cache"
    );
}

fn assert_dense_unchanged(before: &DenseCacheCounters, after: &DenseCacheCounters) {
    assert!(
        before.hits == after.hits
            && before.matrices == after.matrices
            && before.read_bytes == after.read_bytes
            && before.upload_bytes == after.upload_bytes,
        "legacy replay unexpectedly used the dense weight cache"
    );
}

fn report_numerical_pass(charged: usize, moe: &WeightCacheCounters, dense: &DenseCacheCounters) {
    eprintln!(
        "cache-reset-replay numerical PASS cached=4 legacy=4 resets=1 logits_per_step=248320 gdn=36 qsa=12 \
         host_retention_bound={charged} moe_hits={} moe_misses={} read_bytes={} upload_bytes={} \
         eviction_bytes={} dense_hits={} dense_matrices={} dense_read_bytes={} dense_upload_bytes={}",
        moe.hits,
        moe.misses,
        moe.read_bytes,
        moe.upload_bytes,
        moe.eviction_bytes,
        dense.hits,
        dense.matrices,
        dense.read_bytes,
        dense.upload_bytes,
    );
}

/// Narrow test entry can borrow an already verified/loaded operator owner.
/// It never opens model paths, swaps providers or reloads weights/cache.
pub(in crate::qwen_forward) fn check_on_loaded(owners: LoadedTargetOwners<'_, '_, '_, '_, '_, '_>) {
    let LoadedTargetOwners { binding, session, output, kar: cache, moe: moe_cache, dense: dense_cache } = owners;
    let charged = assert_topology(binding);
    let run = Run { binding, output, fixed: fixed_dimensions(binding) };
    let fresh = session.test_reset_replay_snapshot(binding).expect("fresh session snapshot refused");
    assert!(fresh.has_prefix(0, [-1, -1]), "already-used session refused");
    let baseline = run.cached_baseline(session, cache, moe_cache, dense_cache);
    let moe_before_replay = moe_cache.counters();
    let dense_before_replay = dense_cache.counters();
    assert_baseline_populated(&moe_before_replay, &dense_before_replay);

    QwenForward::reset(session).expect("actual owner reset failed");
    let reset = session.test_reset_replay_snapshot(binding).expect("reset state snapshot refused");
    assert!(fresh.numeric_eq(&reset), "reset did not clear complete committed state");
    run.legacy_replay(session, cache, &baseline);
    // The legacy pass must not borrow the immutable dense/MoE caches.
    // KAR remains selected and retained for both paths; its LRU contents
    // are deliberately outside recurrent-state equality.
    assert_moe_unchanged(&moe_before_replay, &moe_cache.counters());
    assert_dense_unchanged(&dense_before_replay, &dense_cache.counters());
    output.test_reset_replay_record(false).expect("logit observer did not drain");
    report_numerical_pass(charged, &moe_before_replay, &dense_before_replay);
}

/// Outcome of the explicit teardown of the owners the pinned run created.
struct Teardown {
    moe_closed: bool,
    dense_closed: bool,
    synchronized: bool,
    allocated: usize,
    closed: bool,
}

/// Both explicit cache closes are attempted before either result is checked; the KAR cache and the head drop after.
fn close_owners(
    moe_cache: MoeWeightCache<'_>,
    dense_cache: DenseWeightCache<'_>,
    cache: KarPleCache<'_>,
    output: OutputStage<'_, '_>,
) -> (Result<()>, Result<()>) {
    let moe_closed = moe_cache.close();
    let dense_closed = dense_cache.close();
    drop(cache);
    drop(output);
    (moe_closed, dense_closed)
}

fn close_context(moe_closed: bool, dense_closed: bool, context: Rc<leleka_cuda_driver::Context<'_>>) -> Teardown {
    let synchronized = context.synchronize();
    let allocated = context.allocated_bytes();
    let closed = Rc::try_unwrap(context).unwrap_or_else(|_| panic!("reset/replay Context still borrowed")).close();
    Teardown { moe_closed, dense_closed, synchronized: synchronized.is_ok(), allocated, closed: closed.is_ok() }
}

fn assert_teardown_clean(teardown: &Teardown) {
    assert!(teardown.moe_closed, "MoE cache teardown failed");
    assert!(teardown.dense_closed, "dense cache teardown failed");
    assert!(teardown.synchronized, "reset/replay final synchronization failed");
    assert_eq!(teardown.allocated, 0, "owned device buffers retained after teardown");
    assert!(teardown.closed, "reset/replay Context teardown failed");
    eprintln!("cache-reset-replay teardown PASS allocated_bytes=0");
}

fn pinned_model_binding() -> ModelBinding {
    let path = |name| env::var_os(name).map(PathBuf::from).expect("missing pinned reset/replay test path");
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
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned reset/replay artifact binding failed");
    ModelBinding::from_artifact_with_pinned_kar_ple(
        artifact,
        (&path("LELEKA_STRA169_KAR_ARCHIVE"), &path("LELEKA_STRA169_KAR_STAGING")),
        &leleka_model_format::verify_stamp::VerifyPolicy::default(),
    )
    .expect("pinned reset/replay KAR binding failed")
}

#[test]
#[ignore = "one explicitly scheduled pinned KAR model load and NVIDIA GPU; no live-load duplication"]
fn pinned_kar_cached_vs_legacy_same_session_reset_replays_all_logits_and_numeric_state() {
    let binding = pinned_model_binding();
    let driver = Driver::load().expect("reset/replay CUDA driver load failed");
    let device = driver.device(0).expect("reset/replay device selection failed");
    let context = Rc::new(device.create_context(DEVICE_BUDGET).expect("reset/replay Context refused"));
    let output = OutputStage::load(&binding, context.as_ref()).expect("resident head load failed");
    let mut cache = KarPleCache::new(context.as_ref(), binding.kar_ple_binding().expect("pinned KAR provider missing"))
        .expect("resident KAR cache load failed");
    let mut moe_cache =
        MoeWeightCache::new(&binding, context.as_ref()).expect("actor-owned MoE weight cache load failed");
    let dense_cache =
        DenseWeightCache::new(&binding, context.as_ref()).expect("actor-owned dense weight cache load failed");
    let mut session = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
    check_on_loaded(LoadedTargetOwners {
        binding: &binding,
        session: &mut session,
        output: &output,
        kar: &mut cache,
        moe: &mut moe_cache,
        dense: &dense_cache,
    });
    drop(session);
    let (moe_closed, dense_closed) = close_owners(moe_cache, dense_cache, cache, output);
    assert_teardown_clean(&close_context(moe_closed.is_ok(), dense_closed.is_ok(), context));
}
