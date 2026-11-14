//! ONE binding-loaded layer0 transport proof; no synthetic ModelBinding,
//! fabricated session advancement or all48/full-model qualification.
use super::{
    Context, DenseWeightCache, Dimension, Error, FOUR_BORROW_BYTES, GdnPrior, GdnStage, HISTORY_ELEMENTS, LayerId,
    ModelBinding, QwenStepTxn, ResidualReady, Result, STATE_ELEMENTS, Stage, VALUES, validate_values,
};
use crate::qwen_forward::gdn::GdnLayerInput;
use crate::qwen_forward::{
    contract::{Position, TokenId},
    executor::QwenForward,
    gr::GrStage,
    input::InputStage,
    kar_ple_cache::KarPleCache,
    moe_weight_cache::MoeWeightCache,
    session::chunk::{ChunkAttentionRow, QwenChunkTxn},
    session::{QwenSession, ResetReplaySnapshot},
};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

thread_local! {
    static OLD_REFERENCE: Cell<bool> = const { Cell::new(false) };
    static READOUTS: RefCell<Option<Vec<Box<[f32]>>>> = const { RefCell::new(None) };
}
pub(super) fn policy(actual: bool) -> Result<bool> {
    // Test reference changes only this admitted experimental path; a missing
    // genuine opt-in cannot be repaired by an observer flag.
    if OLD_REFERENCE.get() && !actual {
        return Err(Error::IdentityMismatch);
    }
    Ok(actual && !OLD_REFERENCE.get())
}
pub(super) fn observe_readout(values: &[f32]) -> Result<()> {
    READOUTS.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(rows) = slot.as_mut() else {
            return Ok(());
        };
        if rows.len() >= 3 {
            return Err(Error::InvalidDimension);
        }
        validate_values(values, VALUES)?;
        let mut copy = Vec::new();
        copy.try_reserve_exact(VALUES).map_err(|_| Error::InputAllocation)?;
        copy.extend_from_slice(values);
        rows.push(copy.into_boxed_slice());
        Ok(())
    })
}
struct Observation;
impl Observation {
    fn begin(old: bool) -> Result<Self> {
        let mut rows = Vec::new();
        rows.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
        READOUTS.with(|slot| -> Result<()> {
            if slot.borrow().is_some() {
                return Err(Error::IdentityMismatch);
            }
            *slot.borrow_mut() = Some(rows);
            Ok(())
        })?;
        OLD_REFERENCE.set(old);
        Ok(Self)
    }
    fn take(&self) -> Result<Vec<Box<[f32]>>> {
        READOUTS.with(|slot| slot.borrow_mut().take().ok_or(Error::IdentityMismatch))
    }
}
impl Drop for Observation {
    fn drop(&mut self) {
        OLD_REFERENCE.set(false);
        READOUTS.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}
struct Row {
    state: GdnPrior,
    output: Box<[f32]>,
}
struct Arm {
    rows: Vec<Row>,
    readouts: Vec<Box<[f32]>>,
    foreign_refused: bool,
}
pub(crate) struct FourBorrowReport {
    differences: usize,
    exact_words: usize,
    foreign_refused: bool,
    cancelled: bool,
    original_unchanged: bool,
    allocated_unchanged: bool,
    reset_recovered: bool,
}
impl FourBorrowReport {
    /// Root calls only after all bound caches/session/Context have closed.
    pub(crate) fn assert_after_teardown(self) {
        assert_eq!(self.differences, 0);
        assert_eq!(self.exact_words, 2 * 3 * (STATE_ELEMENTS + HISTORY_ELEMENTS + VALUES + 2560));
        assert!(
            self.foreign_refused
                && self.cancelled
                && self.original_unchanged
                && self.allocated_unchanged
                && self.reset_recovered
        );
        eprintln!(
            "GDN four-borrow PASS rows=3 layer=0 exact_words={} original_first=true \
             full_state_history_readout_output=true foreign_prior_refused=true actual_callback_cancel=true \
             reset_recovered=true target_unpublished=true full_model=false speed_claim=false",
            self.exact_words
        );
    }
}
fn same(a: &[f32], b: &[f32]) -> Result<usize> {
    if a.len() != b.len() {
        return Err(Error::InvalidDimension);
    }
    validate_values(a, a.len())?;
    validate_values(b, b.len())?;
    Ok(a.iter().zip(b).filter(|(a, b)| a.to_bits() != b.to_bits()).count())
}
fn compare(a: &Arm, b: &Arm) -> Result<(usize, usize)> {
    if a.rows.len() != 3 || b.rows.len() != 3 || a.readouts.len() != 3 || b.readouts.len() != 3 {
        return Err(Error::IdentityMismatch);
    }
    let mut differences = 0;
    let mut words = 0;
    for index in 0..3 {
        for (left, right) in [
            (a.rows[index].state.values(), b.rows[index].state.values()),
            (a.rows[index].state.history(), b.rows[index].state.history()),
            (a.rows[index].output.as_ref(), b.rows[index].output.as_ref()),
            (a.readouts[index].as_ref(), b.readouts[index].as_ref()),
        ] {
            differences += same(left, right)?;
            words += left.len();
        }
    }
    Ok((differences, words))
}
// The loaded caches and the session every arm of the proof runs against.
pub(crate) struct Harness<'a, 'ctx, 'k> {
    pub(crate) binding: &'a ModelBinding,
    pub(crate) context: &'a Rc<Context<'ctx>>,
    pub(crate) session: &'a mut QwenSession<'ctx>,
    pub(crate) kar: &'a mut KarPleCache<'k>,
    pub(crate) moe: &'a mut MoeWeightCache<'ctx>,
    pub(crate) dense: &'a DenseWeightCache<'ctx>,
}

fn arm(
    h: &mut Harness<'_, '_, '_>,
    (old, cancel_at_one): (bool, bool),
    mut cancelled: impl FnMut() -> bool,
) -> Result<Arm> {
    let observation = Observation::begin(old)?;
    let layer = LayerId::new(0, Dimension::new(48)?)?;
    let ids = admit_arm(h.binding, h.context, h.moe, h.dense)?;
    let (_foreign, foreign_prior) = foreign_prior(h.binding, h.context, layer, ids[0])?;
    let mut chunk = QwenChunkTxn::begin(h.session, h.binding, &ids, None, 512 * 1024 * 1024)?;
    let reads = chunk_reads(&mut chunk, h.binding, h.kar, (layer, h.dense))?;
    let cancel = (cancel_at_one, &mut cancelled);
    let (rows, foreign_refused) = gdn_rows(&mut chunk, &reads, (h.binding, layer, h.dense), &foreign_prior, cancel)?;
    let readouts = observation.take()?;
    // No FFN/head/all48 barrier: genuine completed GDN candidates stay private.
    drop(chunk);
    Ok(Arm { rows, readouts, foreign_refused })
}

// The three input rows are consumed from the KAR cache, then their attention columns are read.
fn chunk_reads(
    chunk: &mut QwenChunkTxn<'_, '_>,
    binding: &ModelBinding,
    kar: &mut KarPleCache<'_>,
    (layer, dense): (LayerId, &DenseWeightCache<'_>),
) -> Result<Vec<ChunkAttentionRow>> {
    for index in 0..3 {
        let (token, position) = chunk.row_ids(index)?;
        chunk.input(index, |txn| InputStage::consume_kar(binding, kar, token, position, txn))?;
    }
    attention_reads(chunk, binding, layer, dense)
}

// The four-borrow opt-in must be admitted and its transient charged before the three token ids are minted.
fn admit_arm<'ctx>(
    binding: &ModelBinding,
    context: &Rc<Context<'ctx>>,
    moe: &mut MoeWeightCache<'ctx>,
    dense: &DenseWeightCache<'ctx>,
) -> Result<[TokenId; 3]> {
    if !dense.gdn_four_borrow(binding, context)? {
        return Err(Error::IdentityMismatch);
    }
    moe.reserve_mmq_transient(binding, context, FOUR_BORROW_BYTES)?;
    let vocab = Dimension::new(248320)?;
    Ok([TokenId::new(0, vocab)?, TokenId::new(1, vocab)?, TokenId::new(0, vocab)?])
}

// A genuine foreign owner's prior, obtained without committing any session row; the foreign session must outlive it.
fn foreign_prior<'ctx>(
    binding: &ModelBinding,
    context: &Rc<Context<'ctx>>,
    layer: LayerId,
    id: TokenId,
) -> Result<(QwenSession<'ctx>, GdnPrior)> {
    let mut foreign = QwenSession::for_binding_on_shared_device(binding, Rc::clone(context));
    let mut foreign_prior = None;
    let refused = foreign.transact_completion(
        id,
        Position::new(0, crate::qwen_forward::contract::position_dimension())?,
        &binding.identity(),
        |txn| {
            foreign_prior = Some(txn.gdn_prior(layer)?);
            // Obtain a genuine foreign owner without committing any session row.
            Err(Error::IdentityMismatch)
        },
    );
    if !matches!(refused, Err(Error::IdentityMismatch)) {
        return Err(Error::IdentityMismatch);
    }
    let foreign_prior = foreign_prior.ok_or(Error::IdentityMismatch)?;
    Ok((foreign, foreign_prior))
}

fn attention_reads(
    chunk: &mut QwenChunkTxn<'_, '_>,
    binding: &ModelBinding,
    layer: LayerId,
    dense: &DenseWeightCache<'_>,
) -> Result<Vec<ChunkAttentionRow>> {
    let mut reads = Vec::new();
    reads.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
    for index in 0..3 {
        reads.push(chunk.read_attention_column(index, layer, |txn| {
            let read = GrStage::apply(binding, layer, txn, Some(dense))?;
            GrStage::detach_attention(binding, read, txn)
        })?);
    }
    Ok(reads)
}

// The three GDN rows; the actual caller callback, after a genuine completed row0, owns cancellation. No numeric
// count is used as an origin certificate.
fn gdn_rows(
    chunk: &mut QwenChunkTxn<'_, '_>,
    reads: &[ChunkAttentionRow],
    (binding, layer, dense): (&ModelBinding, LayerId, &DenseWeightCache<'_>),
    foreign_prior: &GdnPrior,
    (cancel_at_one, cancelled): (bool, &mut impl FnMut() -> bool),
) -> Result<(Vec<Row>, bool)> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
    let mut foreign_refused = false;
    for (index, read) in reads.iter().enumerate() {
        if cancel_at_one && index == 1 && cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let (row, _unpublished_proof) = chunk.prepare_attention_layer_batch(index, layer, read, |txn, residual| {
            let ctx = (binding, layer, dense);
            gdn_row(ctx, (index, foreign_prior, &mut foreign_refused), residual.ready(), txn)
        })?;
        rows.push(row);
    }
    Ok((rows, foreign_refused))
}

// One GDN row from the actual producer; row 0 first proves a foreign owner's prior is refused.
fn gdn_row(
    (binding, layer, dense): (&ModelBinding, LayerId, &DenseWeightCache<'_>),
    (index, foreign_prior, foreign_refused): (usize, &GdnPrior, &mut bool),
    ready: &ResidualReady,
    txn: &mut QwenStepTxn<'_, '_>,
) -> Result<Row> {
    let prior = txn.gdn_prior(layer)?;
    if index == 0 {
        *foreign_refused = matches!(
            GdnStage::step(GdnLayerInput { binding, layer, input: ready }, foreign_prior, txn, Some(dense)),
            Err(Error::IdentityMismatch)
        );
        if !*foreign_refused {
            return Err(Error::IdentityMismatch);
        }
    }
    let mut actual = GdnStage::step(GdnLayerInput { binding, layer, input: ready }, &prior, txn, Some(dense))?;
    actual.validate_origin(&binding.identity())?;
    let pending = actual.take_pending()?;
    let state = pending.mirror_next(&prior)?.clone();
    let mut output = Vec::new();
    output.try_reserve_exact(2560).map_err(|_| Error::InputAllocation)?;
    output.extend_from_slice(actual.output());
    txn.stage_gdn(&prior, pending)?;
    Ok(Row { state, output: output.into_boxed_slice() })
}
impl QwenForward {
    /// Callable after ONE genuine binding admission/eager cache load. It does
    /// not rehash/load the archive or construct a source witness.
    pub(crate) fn test_gdn_four_borrow_on_loaded(mut h: Harness<'_, '_, '_>) -> Result<FourBorrowReport> {
        let (initial, allocated) = loaded_baseline(h.binding, h.context, &mut *h.session, &mut *h.moe, h.dense)?;
        let pair = reference_pair(&mut h, &initial)?;
        let (cancelled, cancelled_unchanged) = cancelled_arm(&mut h, &initial)?;
        let (reset_recovered, compared, recovery_foreign_refused) =
            recover_after_reset(&mut h, (&initial, &pair.reference))?;
        Ok(FourBorrowReport {
            differences: pair.differences + compared.0,
            exact_words: pair.words + compared.1,
            foreign_refused: pair.foreign_refused(recovery_foreign_refused),
            cancelled,
            original_unchanged: pair.unchanged && cancelled_unchanged,
            allocated_unchanged: allocated == h.context.allocated_bytes(),
            reset_recovered,
        })
    }
}

// The original-kernel reference and the four-owner candidate, compared word for word.
struct Pair {
    reference: Arm,
    candidate: Arm,
    differences: usize,
    words: usize,
    unchanged: bool,
}

impl Pair {
    fn foreign_refused(&self, recovery: bool) -> bool {
        self.reference.foreign_refused && self.candidate.foreign_refused && recovery
    }
}

// Original five uploaded operands first, all three rows, independent genuine priors and original kernels, before
// new four-owner dispatch; the session snapshot must be unchanged after both arms.
fn reference_pair(h: &mut Harness<'_, '_, '_>, initial: &ResetReplaySnapshot) -> Result<Pair> {
    let reference = arm(h, (true, false), || false)?;
    let candidate = arm(h, (false, false), || false)?;
    let (differences, words) = compare(&reference, &candidate)?;
    let unchanged = initial.numeric_eq(&h.session.test_reset_replay_snapshot(h.binding)?);
    Ok(Pair { reference, candidate, differences, words, unchanged })
}

// The initial snapshot (no prefix) and the allocation after any genuine cache eviction for the four-borrow transient.
fn loaded_baseline<'ctx>(
    binding: &ModelBinding,
    context: &Rc<Context<'ctx>>,
    session: &mut QwenSession<'ctx>,
    moe: &mut MoeWeightCache<'ctx>,
    dense: &DenseWeightCache<'ctx>,
) -> Result<(ResetReplaySnapshot, usize)> {
    dense.retained_context(binding, context)?;
    let initial = session.test_reset_replay_snapshot(binding)?;
    if !initial.has_prefix(0, [-1, -1]) {
        return Err(Error::IdentityMismatch);
    }
    // Any genuine cache eviction is completed before the baseline charge.
    moe.reserve_mmq_transient(binding, context, FOUR_BORROW_BYTES)?;
    Ok((initial, context.allocated_bytes()))
}

// A reset restores the initial snapshot, and a fresh arm reproduces the reference; returns whether the reset
// recovered, the (differences, words) of the comparison and whether the recovery arm refused the foreign prior.
fn recover_after_reset(
    h: &mut Harness<'_, '_, '_>,
    (initial, reference): (&ResetReplaySnapshot, &Arm),
) -> Result<(bool, (usize, usize), bool)> {
    h.session.reset()?;
    let reset_recovered = initial.numeric_eq(&h.session.test_reset_replay_snapshot(h.binding)?);
    let recovery = arm(h, (false, false), || false)?;
    let compared = compare(reference, &recovery)?;
    Ok((reset_recovered, compared, recovery.foreign_refused))
}

// The caller callback cancels at row one: the arm is refused as an executor cancellation after the callback ran.
// Returns whether it was, and whether the session snapshot is unchanged afterwards.
fn cancelled_arm(h: &mut Harness<'_, '_, '_>, initial: &ResetReplaySnapshot) -> Result<(bool, bool)> {
    let callback_seen = Cell::new(false);
    let cancelled = matches!(
        arm(h, (false, true), || {
            callback_seen.set(true);
            true
        }),
        Err(Error::Unsupported(Stage::Executor))
    ) && callback_seen.get();
    let unchanged = initial.numeric_eq(&h.session.test_reset_replay_snapshot(h.binding)?);
    Ok((cancelled, unchanged))
}
