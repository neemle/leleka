//! ONE authentic changed MTP boundary. Root schedules this ignored entry only.
//! Full heads/state stay private; output contains counts and predicates only.
use super::*;
use crate::model_binding::qwen4exp_kar_ple::InheritedKarArchive;
use crate::qwen_forward::contract::Stage;
use crate::qwen_forward::session::ResetReplaySnapshot;
use leleka_cuda_driver::Driver;
use leleka_model_format::{gguf::VerifiedGgufFile, qwen4exp::Qwen4ExpArtifact};
use std::{
    cell::RefCell,
    env,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    path::PathBuf,
    rc::Rc,
};

const VOCAB: usize = 248320;
const TRANSACTION_CAP: usize = 512 * 1024 * 1024;
const SNAPSHOT_CAP: usize = 2 * 1024 * 1024 * 1024;
// Conservatively charge complete payloads even when immutable Rc pages share.
const ROW_CAP: usize = 36 * (786432 + 30720) * 4
    + 9 * 10240 * 4
    + 12 * (8 * 2048 * 2 + (128 + 384 + 128) * 4)
    + VOCAB * 4
    + 10240 * 4
    + 65536;
const SHARD0: &str = "sha256:4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3";
const SHARD1: &str = "sha256:316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113";

struct RowObservation {
    token: TokenId,
    position: Position,
    head: Option<TokenId>,
    logits: Box<[u32]>,
    residual: Box<[u32]>,
    state: Option<ResetReplaySnapshot>,
}
struct Collector {
    rows: Vec<RowObservation>,
    count: usize,
}
thread_local! { static COLLECTOR: RefCell<Option<Collector>> = const { RefCell::new(None) }; }
struct Collection;
impl Collection {
    fn begin(count: usize) -> Result<Self> {
        if !(1..=3).contains(&count) {
            return Err(Error::InvalidDimension);
        }
        COLLECTOR.with(|slot| {
            let mut slot = slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
            if slot.is_some() {
                return Err(Error::IdentityMismatch);
            }
            let mut rows = Vec::new();
            rows.try_reserve_exact(count)
                .map_err(|_| Error::InputAllocation)?;
            *slot = Some(Collector { rows, count });
            Ok(Self)
        })
    }
    fn finish(self) -> Result<Vec<RowObservation>> {
        COLLECTOR.with(|slot| {
            let collected = slot
                .try_borrow_mut()
                .map_err(|_| Error::IdentityMismatch)?
                .take()
                .ok_or(Error::IdentityMismatch)?;
            if collected.rows.len() != collected.count
                || collected
                    .rows
                    .iter()
                    .any(|r| r.head.is_none() || r.state.is_none() || r.residual.len() != 10240)
            {
                return Err(Error::IdentityMismatch);
            }
            Ok(collected.rows)
        })
    }
}
impl Drop for Collection {
    fn drop(&mut self) {
        COLLECTOR.with(|s| {
            s.borrow_mut().take();
        });
    }
}

// Actual caller boundary only: inert unless the ONE fixture arms it.
thread_local! {
    static POSTCOMMIT_CANCEL: RefCell<Option<Rc<std::cell::Cell<bool>>>> = const { RefCell::new(None) };
}
struct PostcommitCancellation(Rc<std::cell::Cell<bool>>);
impl PostcommitCancellation {
    fn arm() -> Result<Self> {
        POSTCOMMIT_CANCEL.with(|slot| {
            let mut slot = slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
            if slot.is_some() {
                return Err(Error::IdentityMismatch);
            }
            let latch = Rc::new(std::cell::Cell::new(false));
            *slot = Some(Rc::clone(&latch));
            Ok(Self(latch))
        })
    }
    fn cancelled(&self) -> bool {
        self.0.get()
    }
}
impl Drop for PostcommitCancellation {
    fn drop(&mut self) {
        POSTCOMMIT_CANCEL.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}
pub(in crate::qwen_forward) fn after_joint_publish() {
    POSTCOMMIT_CANCEL.with(|slot| {
        if let Some(latch) = slot.borrow().as_ref() {
            latch.set(true);
        }
    });
}

pub(in crate::qwen_forward) fn collecting() -> bool {
    COLLECTOR.with(|slot| slot.borrow().is_some())
}

pub(in crate::qwen_forward) fn collect_head(
    token: TokenId,
    position: Position,
    words: impl Iterator<Item = u32>,
) -> Result<()> {
    COLLECTOR.with(|slot| {
        let mut slot = slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        let Some(c) = slot.as_mut() else {
            return Ok(());
        };
        if c.rows.len() >= c.count {
            return Err(Error::IdentityMismatch);
        }
        let mut logits = Vec::new();
        logits
            .try_reserve_exact(VOCAB)
            .map_err(|_| Error::InputAllocation)?;
        for word in words {
            if logits.len() == VOCAB || !f32::from_bits(word).is_finite() {
                return Err(Error::NonFinite);
            }
            logits.push(word);
        }
        if logits.len() != VOCAB {
            return Err(Error::InvalidDimension);
        }
        c.rows.push(RowObservation {
            token,
            position,
            head: None,
            logits: logits.into_boxed_slice(),
            residual: Box::new([]),
            state: None,
        });
        Ok(())
    })
}
pub(in crate::qwen_forward) fn collect_row(
    token: TokenId,
    position: Position,
    head: TokenId,
    residual: &[f32],
    state: ResetReplaySnapshot,
) -> Result<()> {
    COLLECTOR.with(|slot| {
        let mut slot = slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        let Some(c) = slot.as_mut() else {
            return Ok(());
        };
        let row = c.rows.last_mut().ok_or(Error::IdentityMismatch)?;
        if row.token != token
            || row.position != position
            || row.state.is_some()
            || residual.len() != 10240
            || residual.iter().any(|v| !v.is_finite())
            || state.retained_bytes().ok_or(Error::InputAllocation)? > ROW_CAP
        {
            return Err(Error::IdentityMismatch);
        }
        let mut bits = Vec::new();
        bits.try_reserve_exact(10240)
            .map_err(|_| Error::InputAllocation)?;
        bits.extend(residual.iter().map(|v| v.to_bits()));
        row.head = Some(head);
        row.residual = bits.into_boxed_slice();
        row.state = Some(state);
        Ok(())
    })
}

struct Expected {
    token: TokenId,
    head: TokenId,
    logits: Box<[u32]>,
    residual: Box<[u32]>,
    state: ResetReplaySnapshot,
}
fn observe(
    binding: &ModelBinding,
    session: &QwenSession<'_>,
    output: &OutputStage<'_, '_>,
    source: &TargetStepProduct,
) -> Expected {
    let (token, position, streams, _) = source
        .mtp_source(binding, session)
        .expect("actual scalar source refused");
    let state = session
        .test_reset_replay_snapshot(binding)
        .expect("actual complete scalar state refused");
    let logits = output
        .test_reset_replay_take_logits()
        .expect("full scalar head absent");
    assert_eq!(logits.len(), VOCAB);
    assert!(logits.iter().all(|v| f32::from_bits(*v).is_finite()));
    assert_eq!(streams.len(), 10240);
    assert!(state.retained_bytes().unwrap() + logits.len() * 4 + streams.len() * 4 <= ROW_CAP);
    if position.get() == 0 {
        assert!(state.has_prefix(1, [-1, token.get() as i32]));
    }
    Expected {
        token,
        head: source.predicted(session).unwrap(),
        logits,
        residual: streams.iter().map(|v| v.to_bits()).collect(),
        state,
    }
}
fn row_matches(actual: &RowObservation, expected: &Expected) -> bool {
    actual.token == expected.token
        && actual.head == Some(expected.head)
        && actual.logits == expected.logits
        && actual.residual == expected.residual
        && actual
            .state
            .as_ref()
            .is_some_and(|s| s.numeric_eq(&expected.state))
}
fn different_token(excluded: &[TokenId]) -> TokenId {
    (0..4)
        .map(|n| TokenId::new(n, Dimension::new(VOCAB as u64).unwrap()).unwrap())
        .find(|t| !excluded.contains(t))
        .expect("closed nonEOS mismatch unavailable")
}
fn path(name: &str) -> PathBuf {
    env::var_os(name)
        .map(PathBuf::from)
        .expect("missing Root-owned fixture path")
}

#[derive(Default)]
struct Report {
    predicates: Vec<bool>,
    words: usize,
    guards: usize,
}
impl Report {
    fn check(&mut self, ok: bool) {
        self.predicates.push(ok);
    }
}

#[allow(clippy::too_many_arguments)]
fn check_loaded<'ctx>(
    binding: &ModelBinding,
    context: &'ctx Rc<leleka_cuda_driver::Context<'ctx>>,
    output: &OutputStage<'_, '_>,
    kar: &mut KarPleCache<'_>,
    cache_slot: &mut Option<MoeWeightCache<'ctx>>,
    dense: &DenseWeightCache<'_>,
) -> Report {
    // Ten complete snapshots + transaction peak and draft copies stay below
    // this explicit host cap; production transaction remains exactly512MiB.
    assert!(ROW_CAP.checked_mul(10).unwrap() + TRANSACTION_CAP + 4 * 1024 * 1024 <= SNAPSHOT_CAP);
    assert_eq!(binding.layer_count(), 48);
    let disposition = binding
        .ordered_layers()
        .iter()
        .fold((0, 0), |(g, q), d| match d.kind() {
            crate::model_binding::qwen4exp_input::BoundLayerKind::Gdn => (g + 1, q),
            crate::model_binding::qwen4exp_input::BoundLayerKind::Qsa => (g, q + 1),
        });
    assert_eq!(disposition, (36, 12));
    let bounds = crate::qwen_forward::contract::position_dimension();
    let vocab = Dimension::new(VOCAB as u64).unwrap();
    let zero = TokenId::new(0, vocab).unwrap();
    let mut target = QwenSession::for_binding_on_shared_device(binding, Rc::clone(context));
    let fresh = target.test_reset_replay_snapshot(binding).unwrap();
    let mut report = Report::default();
    report.predicates.try_reserve_exact(40).unwrap();
    output.test_reset_replay_record(true).unwrap();
    let native = cache_slot.as_mut().unwrap();
    let source = QwenForward::step_for_mtp_cached(
        binding,
        zero,
        Position::new(0, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *native),
        Some(dense),
    )
    .expect("scalar seed refused");
    let seed_expected = observe(binding, &target, output, &source);
    let seed = source.predicted(&target).unwrap();
    let mut draft = MtpDecoder::new(binding).unwrap();
    draft
        .warm_retained(binding, &mut target, &source, seed, native)
        .expect("actual seed draft warm refused");
    let row0 = QwenForward::step_for_mtp_cached(
        binding,
        seed,
        Position::new(1, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *native),
        Some(dense),
    )
    .expect("scalar row0 refused");
    let expected0 = observe(binding, &target, output, &row0);
    let next = row0.predicted(&target).unwrap();
    draft
        .warm_retained(binding, &mut target, &row0, next, native)
        .expect("actual row0 draft warm refused");
    let row1 = QwenForward::step_for_mtp_cached(
        binding,
        next,
        Position::new(2, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *native),
        Some(dense),
    )
    .expect("scalar row1 refused");
    let expected1 = observe(binding, &target, output, &row1);
    let expected_draft = draft.test_chunk_snapshot();
    let true_next = row1.predicted(&target).unwrap();
    let wrong = different_token(&[seed, next, true_next]);
    let prior = target.checkpoint().unwrap();
    draft
        .warm_retained(binding, &mut target, &row1, true_next, native)
        .expect("continuation draft warm refused");
    let continued = QwenForward::step_for_mtp_cached(
        binding,
        true_next,
        Position::new(3, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *native),
        Some(dense),
    )
    .expect("scalar continuation refused");
    let expected_continued = observe(binding, &target, output, &continued);
    let continued_draft = draft.test_chunk_snapshot();
    target.restore_checkpoint(&prior).unwrap();
    let tail = QwenForward::step_for_mtp_cached(
        binding,
        wrong,
        Position::new(3, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *native),
        Some(dense),
    )
    .expect("scalar rejected-tail reference refused");
    let expected_tail = observe(binding, &target, output, &tail);
    drop(tail);
    drop(continued);
    drop(row1);
    drop(row0);
    drop(source);
    drop(prior);
    drop(draft);
    output.test_reset_replay_record(false).unwrap();
    let old = cache_slot.take().unwrap();
    report.check(old.close().is_ok());
    *cache_slot = Some(
        MoeWeightCache::new_native_integer_iq3_mmq(binding, context.as_ref())
            .expect("explicit candidate cache refused"),
    );
    let candidate = cache_slot.as_mut().unwrap();
    QwenForward::reset(&mut target).unwrap();
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&fresh),
    );
    output.test_reset_replay_record(true).unwrap();
    let source = QwenForward::step_for_mtp_cached(
        binding,
        zero,
        Position::new(0, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *candidate),
        Some(dense),
    )
    .expect("candidate seed refused");
    let seed_actual = observe(binding, &target, output, &source);
    report.check(
        seed_actual.logits == seed_expected.logits
            && seed_actual.residual == seed_expected.residual
            && seed_actual.state.numeric_eq(&seed_expected.state),
    );
    report.words += VOCAB + 10240;
    drop(seed_actual);
    drop(seed_expected);
    output.test_reset_replay_record(false).unwrap();
    let mut decoder = MtpDecoder::new(binding).unwrap();
    decoder
        .warm_retained(binding, &mut target, &source, seed, candidate)
        .unwrap();
    let target_before = target.test_reset_replay_snapshot(binding).unwrap();
    let draft_before = decoder.test_chunk_snapshot();
    let target_prior = target.checkpoint().unwrap();
    let draft_prior = decoder.draft.checkpoint().unwrap();
    // Refuse T4 and actual authoritative EOS before producer mutation.
    let too_many = QwenForward::prepare_mtp_target_window(
        binding,
        &source,
        &[seed, next, wrong, zero],
        None,
        &mut target,
        output,
        Some(&mut *kar),
        candidate,
        dense,
        TRANSACTION_CAP,
        || false,
    );
    report.check(matches!(too_many, Err(Error::InputAllocation)));
    drop(too_many);
    report.guards += 1;
    let at_eos = QwenForward::prepare_mtp_target_window(
        binding,
        &source,
        &[seed],
        Some(seed),
        &mut target,
        output,
        Some(&mut *kar),
        candidate,
        dense,
        TRANSACTION_CAP,
        || false,
    );
    report.check(matches!(at_eos, Err(Error::IdentityMismatch)));
    drop(at_eos);
    report.guards += 1;
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&target_before)
            && decoder.test_chunk_eq(&draft_before),
    );
    // ONE actual completed T3 transaction. Cancellation is at the private
    // draft stage boundary after one real causal warm, before joint publish.
    let collection = Collection::begin(3).unwrap();
    let pending = QwenForward::prepare_mtp_target_window(
        binding,
        &source,
        &[seed, next, wrong],
        None,
        &mut target,
        output,
        Some(&mut *kar),
        candidate,
        dense,
        TRANSACTION_CAP,
        || false,
    )
    .expect("real T3 target refused");
    report.check(pending.accepted_rows() == 2);
    let rows = collection.finish().unwrap();
    report.check(row_matches(&rows[0], &expected0));
    report.check(row_matches(&rows[1], &expected1));
    report.check(row_matches(&rows[2], &expected_tail));
    report.words += 3 * (VOCAB + 10240);
    drop(rows);
    drop(expected_tail);
    let mut phase_calls = 0;
    let cancelled = pending.publish_joint(binding, &mut decoder.draft, candidate, || {
        phase_calls += 1;
        phase_calls == 3
    });
    report.check(matches!(cancelled, Err(Error::Unsupported(Stage::Executor))) && phase_calls == 3);
    report.guards += 1;
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&target_before)
            && decoder.test_chunk_eq(&draft_before),
    );
    report.check(target.restore_checkpoint(&target_prior).is_ok());
    report.check(decoder.draft.restore(&draft_prior).is_ok());
    drop(target_prior);
    drop(draft_prior);
    // The old product was invalidated by real rollback. Reset and recompute
    // the seed; never relabel that product as a fresh origin.
    drop(source);
    QwenForward::reset(&mut target).unwrap();
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&fresh),
    );
    let source = QwenForward::step_for_mtp_cached(
        binding,
        zero,
        Position::new(0, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *candidate),
        Some(dense),
    )
    .expect("recovery seed refused");
    let mut decoder = MtpDecoder::new(binding).unwrap();
    let automatic_draft_before = decoder.test_chunk_snapshot();
    let event = PostcommitCancellation::arm().unwrap();
    let collection = Collection::begin(1).unwrap();
    // Existing caller publishes a real prefix, then its existing cancellation
    // check fires from this exact event. No guessed global callback ordinal.
    let cancelled = decoder.window(
        binding,
        source,
        &mut target,
        output,
        Some(&mut *kar),
        candidate,
        dense,
        MtpWindowSpec::new(4, 1, None).unwrap(),
        || event.cancelled(),
    );
    report.check(event.cancelled() && matches!(cancelled, Err(MtpWindowError::Cancelled)));
    drop(cancelled);
    let actual = collection.finish().unwrap();
    report.check(row_matches(&actual[0], &expected0));
    report.words += VOCAB + 10240;
    report.guards += 1;
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&target_before)
            && decoder.test_chunk_eq(&automatic_draft_before),
    );
    drop(actual);
    drop(event);
    drop(automatic_draft_before);
    drop(decoder);
    // Automatic full restore invalidates the consumed source. Recover via
    // genuine reset/forward, never a clone/remint of that stale capability.
    QwenForward::reset(&mut target).unwrap();
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&fresh),
    );
    let source = QwenForward::step_for_mtp_cached(
        binding,
        zero,
        Position::new(0, bounds).unwrap(),
        &mut target,
        output,
        Some(&mut *kar),
        Some(&mut *candidate),
        Some(dense),
    )
    .expect("automatic caller cancellation recovery refused");
    let mut decoder = MtpDecoder::new(binding).unwrap();
    decoder
        .warm_retained(binding, &mut target, &source, seed, candidate)
        .unwrap();
    let pending = QwenForward::prepare_mtp_target_window(
        binding,
        &source,
        &[seed, next, wrong],
        Some(wrong),
        &mut target,
        output,
        Some(&mut *kar),
        candidate,
        dense,
        TRANSACTION_CAP,
        || false,
    )
    .expect("SomeEOS accepted prefix refused");
    report.check(pending.accepted_rows() == 2);
    let latest = pending
        .publish_joint(binding, &mut decoder.draft, candidate, || false)
        .expect("real jointprefix refused");
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&expected1.state),
    );
    report.check(decoder.test_chunk_eq(&expected_draft));
    let (_, _, streams, _) = latest.mtp_source(binding, &target).unwrap();
    report.check(
        latest.predicted(&target).unwrap() == expected1.head
            && streams
                .iter()
                .map(|v| v.to_bits())
                .eq(expected1.residual.iter().copied()),
    );
    drop(expected0);
    drop(expected1);
    drop(target_before);
    drop(draft_before);
    // Actual wired caller: remaining=1 must not consume more than one true
    // target token; this also exercises speculative rewind + head-free catchup.
    let collection = Collection::begin(1).unwrap();
    let window = decoder
        .window(
            binding,
            latest,
            &mut target,
            output,
            Some(&mut *kar),
            candidate,
            dense,
            MtpWindowSpec::new(4, 1, None).unwrap(),
            || false,
        )
        .expect("actual max1 decoder caller refused");
    let observed = collection.finish().unwrap();
    report.check(row_matches(&observed[0], &expected_continued));
    let (tokens, latest, stopped) = window.into_parts();
    report.check(tokens == vec![true_next] && !stopped);
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&expected_continued.state),
    );
    report.check(decoder.test_chunk_eq(&continued_draft));
    report.words += VOCAB + 10240;
    drop(observed);
    drop(expected_continued);
    // Zero remaining and authoritative EOS require no advance, draft work or
    // publication. They return the same genuine committed source.
    let before = target.test_reset_replay_snapshot(binding).unwrap();
    let draft_before = decoder.test_chunk_snapshot();
    let window = decoder
        .window(
            binding,
            latest,
            &mut target,
            output,
            Some(&mut *kar),
            candidate,
            dense,
            MtpWindowSpec::new(4, 0, None).unwrap(),
            || false,
        )
        .unwrap();
    report.check(window.tokens().is_empty() && window.draft_steps() == 0);
    let (_, latest, stopped) = window.into_parts();
    report.check(!stopped);
    report.guards += 1;
    let eos = latest.predicted(&target).unwrap();
    let window = decoder
        .window(
            binding,
            latest,
            &mut target,
            output,
            Some(&mut *kar),
            candidate,
            dense,
            MtpWindowSpec::new(4, 4, Some(eos)).unwrap(),
            || false,
        )
        .unwrap();
    report.check(window.tokens().is_empty() && window.draft_steps() == 0);
    let (_, latest, stopped) = window.into_parts();
    report.check(stopped);
    report.guards += 1;
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&before)
            && decoder.test_chunk_eq(&draft_before),
    );
    drop(latest);
    drop(decoder);
    drop(before);
    drop(draft_before);
    QwenForward::reset(&mut target).unwrap();
    report.check(
        target
            .test_reset_replay_snapshot(binding)
            .unwrap()
            .numeric_eq(&fresh),
    );
    report
}

#[test]
#[ignore = "Root-only exact pinned binding/one load/changed GPU boundary; no live overlap"]
fn authentic_scalar_first_mtp_batch_prefix_rejection_cancel_and_cleanup() {
    assert!(env::var("LELEKA_STRA169_RUN_MTP_BATCH_NUMERIC").is_ok_and(|v| v == "yes"));
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
        .expect("sealed FD missing")
        .parse()
        .unwrap();
    assert!((3..=1048576).contains(&fd));
    let shard0 = VerifiedGgufFile::open(&path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0).unwrap();
    let shard1 = VerifiedGgufFile::open(&path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1).unwrap();
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).unwrap();
    let inherited = InheritedKarArchive::open(fd, path("LELEKA_STRA169_KAR_PROVENANCE")).unwrap();
    let binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &path("LELEKA_STRA169_MTP_PACK"),
        &path("LELEKA_STRA169_MTP_STAGING"),
    )
    .unwrap();
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = Rc::new(device.create_context(28 * 1024 * 1024 * 1024).unwrap());
    let output = OutputStage::load(&binding, context.as_ref()).unwrap();
    let mut kar = KarPleCache::new(context.as_ref(), binding.kar_ple_binding().unwrap()).unwrap();
    let mut cache = Some(MoeWeightCache::new(&binding, context.as_ref()).unwrap());
    let dense = DenseWeightCache::new(&binding, context.as_ref()).unwrap();
    let numerical = catch_unwind(AssertUnwindSafe(|| {
        check_loaded(&binding, &context, &output, &mut kar, &mut cache, &dense)
    }));
    COLLECTOR.with(|s| {
        s.borrow_mut().take();
    });
    POSTCOMMIT_CANCEL.with(|s| {
        s.borrow_mut().take();
    });
    let drained = output.test_reset_replay_take_logits();
    drop(drained);
    let disabled = output.test_reset_replay_record(false);
    let cache_closed = cache.take().map(MoeWeightCache::close);
    drop(cache);
    let dense_closed = dense.close();
    drop(kar);
    drop(output);
    let sync = context.synchronize();
    let allocated = context.allocated_bytes();
    let closed = Rc::try_unwrap(context).ok().map(|c| c.close());
    drop(binding);
    drop(inherited);
    let report = match numerical {
        Ok(r) => r,
        Err(primary) => resume_unwind(primary),
    };
    assert!(disabled.is_ok() && matches!(cache_closed, Some(Ok(()))) && dense_closed.is_ok());
    assert!(sync.is_ok() && allocated == 0 && matches!(closed, Some(Ok(()))));
    eprintln!(
        "MTP_BATCH_OBSERVATION compared_head_residual_words={} predicates={} guards={} allocated_bytes=0 context_closed=true speed_claim=false",
        report.words,
        report.predicates.len(),
        report.guards
    );
    assert!(
        report.predicates.iter().all(|p| *p),
        "authentic changed MTP numerical/transaction predicate failed"
    );
    eprintln!(
        "MTP_BATCH_COMPLETE exact=true allocated_bytes=0 context_closed=true speed_claim=false"
    );
}
