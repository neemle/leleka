//! The real owners behind `NativeServePort`: the serving host of the Original verified-window decode.
//!
//! One `OriginalServeHost` lives for one decode phase (one request). It borrows the target session, the
//! MTP draft session, the prompt executor (which owns the MTP actor), the penalty-history stage, the PLE
//! operator source and the routed-expert pool, and it implements every callback the serve port demands:
//!
//! * `validate_current` / `checkpoint_target` / `restore_target` over the committed-lineage ledger;
//! * `run_window`: window PLE rows, the literal penalty-history tail plus request sampling, and the
//!   expert pool callback around `Verifier::run`;
//! * `publish_committed`: after the commit event, the twelve resident QSA witnesses are read from the
//!   verifier's own journal and the accepted rows are published to the session (position, predecessors,
//!   witnesses; the recurrent GDN/PLE state follows at `settle_state`);
//! * `draft_committed`: the literal `MtpDrafter::draft_from_verifier` over the published branch;
//! * `stage_draft_history` / `restore_draft` / `drain_draft` over the MTP actor and the draft session.
//!
//! Nothing here computes a model number or certifies one: it moves the owners' own receipts between each
//! other in the order generate.cpp does, and refuses every receipt that does not match the session.
use super::{
    contract::{Error, Result, Stage},
    dense_weight_cache::DenseWeightCache,
    executor::original_prompt::OriginalPromptExecutor,
    gdn::GdnPrior,
    input::{InputStage, PlePrior},
    kar_ple_cache::KarPleCache,
    original_mtp_verified_adapter::{OriginalCommittedMtpReceipt, OriginalLaunchedMtpDraft},
    original_serve_engine::DraftCompletion,
    original_serve_ledger::{LedgerCheckpoint, ServeLedger},
    original_serve_native::NativeServeHost,
    original_serve_pool::OriginalServePool,
    original_serve_profile as profile,
    original_serve_verifier::{driver_error, read_ple_history, ServeFailure},
    output_native::OriginalNativePenaltyHistory,
    session::{
        original_prompt::draft::{OriginalDraftCheckpoint, OriginalDraftSession},
        QwenSession, TargetStepOrigin,
    },
};
use crate::model_binding::qwen4exp_input::{BoundLayerKind, ModelBinding};
use leleka_cuda_driver::{
    Context, DeviceBuffer, NativeHeadSelection, OriginalGpuEvent, OriginalNativeHeadGraphResources, OriginalMtpFullPolicy,
    OriginalVerifier, OriginalVerifyGraphResources, OriginalVerifyQsaJournal, OriginalVerifyWindow,
    OriginalVerifyWindowResult, SamplerParams, SamplerPath,
};
use std::rc::Rc;

/// What the request asked of the sampler: the CPU-reference parameters mapped field for field, the kernel
/// path chosen once from the environment.
#[derive(Clone, Copy, Debug)]
pub(in crate::qwen_forward) struct RequestSampling {
    pub(in crate::qwen_forward) params: SamplerParams,
    pub(in crate::qwen_forward) path: SamplerPath,
}
impl RequestSampling {
    pub(in crate::qwen_forward) fn new(params: SamplerParams, path: SamplerPath) -> Result<Self> {
        params.validate().map_err(|e| driver_error(&e))?;
        Ok(Self { params, path })
    }
    /// `req_sampling`: the head samples only when the request is stochastic or penalized; a greedy request
    /// without history takes the plain argmax even if the flag is set, so setting it is always safe.
    pub(in crate::qwen_forward) fn enabled(&self) -> bool {
        !self.params.greedy || self.params.penalty_last_n > 0
    }
}

/// The ending state of a host: what the stack needs to decide whether the physical owners need a repair
/// and whether the session can serve another request without a reset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::qwen_forward) struct HostOutcome {
    /// The ledger saw an inconsistency (a failed publication, an unrecoverable restore).
    pub(in crate::qwen_forward) failed: bool,
    /// A window ran whose physical effects were never published: the QSA owners need their rollback.
    pub(in crate::qwen_forward) dirty: bool,
    /// The session's recurrent GDN/PLE priors lag its position (see `settle_state`).
    pub(in crate::qwen_forward) state_lag: bool,
    pub(in crate::qwen_forward) position: u64,
}

pub(in crate::qwen_forward) struct OriginalServeHost<'a, 'ctx> {
    binding: &'a ModelBinding,
    dense: &'a DenseWeightCache<'ctx>,
    context: &'ctx Context<'ctx>,
    session: &'a mut QwenSession<'ctx>,
    draft: &'a mut OriginalDraftSession<'ctx>,
    executor: &'a mut OriginalPromptExecutor<'ctx>,
    kar: Option<&'a mut KarPleCache<'ctx>>,
    history: &'a mut OriginalNativePenaltyHistory<'ctx>,
    pool: &'a mut dyn OriginalServePool<'ctx>,
    /// A second reference to the verifier's QSA journal, only to read the committed mapped prefixes.
    qsa: Rc<OriginalVerifyQsaJournal<'a, 'ctx>>,
    /// Model layer index of journal layer `i`.
    slots: [usize; 12],
    ple_history: &'a DeviceBuffer<'ctx>,
    policy: &'a OriginalMtpFullPolicy,
    sampling: RequestSampling,
    ledger: ServeLedger,
    /// The session origin the last window started from (the draft receipt names it).
    window_origin: Option<TargetStepOrigin>,
    /// A draft launched behind the enqueued commit, completed after the publication (`launch_draft`).
    launched: Option<OriginalLaunchedMtpDraft>,
    /// The round whose adaptive swaps are still to be planned and queued (`LELEKA_SERVE_ADAPT_DEFER=on`, default off): the host does that
    /// work while the GPU runs the draft instead of before the commit and the draft are enqueued.
    deferred_adaptation: Option<u64>,
}

/// Everything a host borrows, in one place so the stack can build it in one expression.
pub(in crate::qwen_forward) struct HostOwners<'a, 'ctx> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) dense: &'a DenseWeightCache<'ctx>,
    pub(in crate::qwen_forward) context: &'ctx Context<'ctx>,
    pub(in crate::qwen_forward) session: &'a mut QwenSession<'ctx>,
    pub(in crate::qwen_forward) draft: &'a mut OriginalDraftSession<'ctx>,
    pub(in crate::qwen_forward) executor: &'a mut OriginalPromptExecutor<'ctx>,
    pub(in crate::qwen_forward) kar: Option<&'a mut KarPleCache<'ctx>>,
    pub(in crate::qwen_forward) history: &'a mut OriginalNativePenaltyHistory<'ctx>,
    pub(in crate::qwen_forward) pool: &'a mut dyn OriginalServePool<'ctx>,
    pub(in crate::qwen_forward) qsa: Rc<OriginalVerifyQsaJournal<'a, 'ctx>>,
    pub(in crate::qwen_forward) slots: [usize; 12],
    pub(in crate::qwen_forward) ple_history: &'a DeviceBuffer<'ctx>,
    pub(in crate::qwen_forward) policy: &'a OriginalMtpFullPolicy,
}

/// `LELEKA_SERVE_PUBLISH=serial`: the per-layer checkpoint publication (A/B control of the batched one).
fn serial_publish() -> bool {
    static SERIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SERIAL.get_or_init(|| std::env::var("LELEKA_SERVE_PUBLISH").is_ok_and(|v| v == "serial"))
}

fn operator_line(what: &str, failure: &ServeFailure) {
    use std::io::Write;
    // Fixed driver strings and error classes only; never request data.
    let _ = writeln!(std::io::stderr().lock(), "leleka-serve {what}: {}", failure.describe());
}

impl<'a, 'ctx> OriginalServeHost<'a, 'ctx> {
    /// `committed` is the token sequence the session holds (the prompt without its last token); `limit` is
    /// the last position a state may end at. The session must stand exactly there, in step.
    pub(in crate::qwen_forward) fn new(
        owners: HostOwners<'a, 'ctx>,
        committed: Vec<i32>,
        limit: u64,
        sampling: RequestSampling,
    ) -> Result<Self> {
        let HostOwners { binding, dense, context, session, draft, executor, kar, history, pool, qsa, slots, ple_history, policy } =
            owners;
        let position = session.target_origin()?.next_position();
        if session.original_state_lag().is_some()
            || committed.len() as u64 != position
            || !std::ptr::eq(context, session.mtp_context()?)
            || binding.kar_ple_binding().is_some() != kar.is_some()
        {
            return Err(Error::IdentityMismatch);
        }
        let ledger = ServeLedger::new(committed, limit)?;
        Ok(Self {
            binding,
            dense,
            context,
            session,
            draft,
            executor,
            kar,
            history,
            pool,
            qsa,
            slots,
            ple_history,
            policy,
            sampling,
            ledger,
            window_origin: None,
            launched: None,
            deferred_adaptation: None,
        })
    }

    fn position(&self) -> Result<u64> {
        Ok(self.session.target_origin()?.next_position())
    }

    /// The session's recurrent GDN and PLE priors, brought to its position from the verifier's canonical
    /// image (one device-to-host transfer per request). Not needed for a request that is followed by a
    /// reset; required before the session is checkpointed or reused as a resume source.
    pub(in crate::qwen_forward) fn settle_state<R>(&mut self, verifier: &mut OriginalVerifier<'ctx, R>) -> Result<()>
    where
        R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>,
    {
        let Some(from) = self.session.original_state_lag() else { return Ok(()) };
        let position = self.position()?;
        let rows = usize::try_from(position.checked_sub(from).ok_or(Error::InvalidPosition)?).map_err(|_| Error::Overflow)?;
        let base = self.session.original_verified_base()?;
        let mut gdn: [Option<GdnPrior>; 48] = std::array::from_fn(|_| None);
        let mut ordinal = 0usize;
        for layer in self.binding.ordered_layers() {
            if layer.kind() != BoundLayerKind::Gdn {
                continue;
            }
            let slot = layer.index() as usize;
            let prior = base.gdn[slot].as_ref().ok_or(Error::IdentityMismatch)?;
            let (values, history) = verifier
                .with_committed_gdn(ordinal, |values, history| {
                    let mut v = Vec::new();
                    v.try_reserve_exact(values.len()).map_err(|_| leleka_cuda_driver::Error::HostAllocation)?;
                    v.extend_from_slice(values);
                    let mut h = Vec::new();
                    h.try_reserve_exact(history.len()).map_err(|_| leleka_cuda_driver::Error::HostAllocation)?;
                    h.extend_from_slice(history);
                    Ok((v.into_boxed_slice(), h.into_boxed_slice()))
                })
                .map_err(|e| driver_error(&e))?;
            gdn[slot] = Some(GdnPrior::from_original_verified(prior, rows, values, history)?);
            ordinal += 1;
        }
        if ordinal != 36 {
            return Err(Error::IdentityMismatch);
        }
        let ple = match base.ple.as_ref() {
            Some(prior) => Some(PlePrior::from_original_verified(prior, rows, read_ple_history(self.ple_history)?)?),
            None => None,
        };
        self.session.publish_original_resident_state(gdn, ple)
    }

    /// The tokens the session holds (the prompt without its last token, then every committed window input):
    /// generate.cpp's `consumed`, what a continuing request must start with.
    pub(in crate::qwen_forward) fn committed(&self) -> &[i32] {
        self.ledger.committed()
    }

    /// Whether the MTP draft ring stands at the session's position, so the next request could continue from
    /// the session as is. False after a request that stopped on EOS/length: generate.cpp skips the draft of
    /// the last window, so the ring never received that window's cells.
    pub(in crate::qwen_forward) fn draft_in_step(&self) -> bool {
        !self.ledger.is_failed() && !self.ledger.is_dirty() && self.draft.in_step(self.binding, self.session)
    }

    /// The end of the decode phase: nothing is borrowed from the owners any more except through the
    /// returned outcome. The caller drops the host (releasing its journal reference) before it closes the
    /// verifier and takes the QSA owners back.
    pub(in crate::qwen_forward) fn finish(self) -> HostOutcome {
        let position = self.session.target_origin().map(|o| o.next_position()).unwrap_or(0);
        HostOutcome {
            failed: self.ledger.is_failed(),
            dirty: self.ledger.is_dirty(),
            state_lag: self.session.original_state_lag().is_some(),
            position,
        }
    }
}

/// `LELEKA_SERVE_ADAPT_DEFER=on`: plan and queue the adaptive swaps after the draft is launched instead of before the commit. OFF by default: measured on the
/// 5090 (seed off, frozen 245k session, turns 1-4, per round) it moved 0.09 ms of host work out of the commit path but the swap copies then start later and the
/// next round's `apply_pending` waits 0.10 ms longer (0.17 -> 0.26 ms), a net loss of about 0.09 ms (docs/experiments/decode-tail-5090.md).
fn adapt_defer() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LELEKA_SERVE_ADAPT_DEFER").is_ok_and(|v| v == "on" || v == "1"))
}

impl<'a, 'ctx> OriginalServeHost<'a, 'ctx> {
    /// The MTP actor drafts as many chain steps as it is configured for (`set_max_drafts`); an adaptive round's plan is
    /// applied here (the engine has already bounded it by the request's cap). Equal values cost one comparison.
    fn apply_draft_cap(&mut self, max_drafts: usize) -> Result<()> {
        let want = i32::try_from(max_drafts).map_err(|_| Error::Overflow)?;
        let actor = self.executor.mtp_actor(self.binding)?;
        if actor.settings().max_drafts() != want {
            actor.set_max_drafts(want);
        }
        Ok(())
    }
}

impl<'a, 'ctx> NativeServeHost<'ctx> for OriginalServeHost<'a, 'ctx> {
    type TargetCheckpoint = LedgerCheckpoint;
    type DraftCheckpoint = OriginalDraftCheckpoint;
    type Adaptive = ();
    type Seed = ();

    fn validate_current(&self, consumed: &[i32], input: i32, position: i64) -> Result<()> {
        self.ledger.validate_current(consumed, input, position, self.position()?)
    }
    fn checkpoint_target(&self) -> Result<LedgerCheckpoint> {
        self.ledger.checkpoint(self.position()?)
    }
    fn checkpoint_draft(&self) -> Result<OriginalDraftCheckpoint> {
        self.draft.checkpoint(self.binding, self.session)
    }
    fn restore_target(&mut self, checkpoint: &LedgerCheckpoint) -> Result<()> {
        // An unpublished window never touched the session; its physical effects are rolled back when the
        // phase ends. A commit that was enqueued cannot be undone and poisons the ledger.
        self.window_origin = None;
        let position = self.position()?;
        self.ledger.restore(checkpoint, position)
    }
    fn restore_draft(&mut self, checkpoint: &OriginalDraftCheckpoint) -> Result<()> {
        self.draft.restore_current(self.binding, self.dense, self.session, checkpoint)
    }
    fn apply_pending(&mut self) -> Result<()> {
        // generate.cpp `apply_pending(false)`: completed adaptive swaps become resident (no work for the
        // all-CPU tier).
        self.pool.apply_pending()
    }

    fn run_window<R>(
        &mut self,
        verifier: &mut OriginalVerifier<'ctx, R>,
        position: i64,
        inputs: &[i32],
        consumed: &[i32],
    ) -> Result<OriginalVerifyWindowResult>
    where
        R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>,
    {
        let window_clock = super::original_serve_pool::window_trace::now();
        let _ = super::original_serve_pool::window_trace::take();
        let session_position = self.position()?;
        self.ledger.begin_window(position, inputs, consumed, session_position)?;
        let first = usize::try_from(position).map_err(|_| Error::InvalidPosition)?;
        let origin = self.session.target_origin()?;
        let ple_span = profile::span("window.ple");
        let ple = if self.session.original_ple_required() {
            let predecessors = self.session.original_predecessors()?;
            Some(InputStage::original_window_ple(self.binding, self.kar.as_deref_mut(), self.context, predecessors, inputs)?)
        } else {
            None
        };
        let ple_ms = window_clock.map(|c| c.elapsed().as_secs_f64() * 1e3);
        let mut verifier_ms = 0.0f64;
        drop(ple_span);
        let mut history_span = profile::span("window.history");
        let (params, path, enabled) = (self.sampling.params, self.sampling.path, self.sampling.enabled());
        let mut pool_error: Option<Error> = None;
        let mut driver_failure: Option<ServeFailure> = None;
        let Self { binding, session, history, pool, ledger, .. } = &mut *self;
        let committed = ledger.committed();
        let result = history.with_sampling(
            binding,
            &**session,
            &origin,
            consumed,
            inputs,
            params,
            path,
            enabled,
            || if committed == consumed { Ok(()) } else { Err(Error::IdentityMismatch) },
            |sampling| {
                history_span.stop();
                let _p = profile::span("window.verifier");
                let verifier_clock = super::original_serve_pool::window_trace::now();
                let ran = verifier
                    .run(inputs, first, ple.as_deref(), sampling, |rows, sink, copy| {
                        let group_clock = super::original_serve_pool::window_trace::now();
                        let ran = pool.run_group(rows, sink, copy).map_err(|error| {
                            pool_error = Some(error);
                            leleka_cuda_driver::Error::InvalidDriverValue("Original serve expert pool refused a layer group")
                        });
                        if let Some(c) = group_clock {
                            super::original_serve_pool::window_trace::add(super::original_serve_pool::window_trace::POOL, c.elapsed().as_secs_f64() * 1e3);
                        }
                        ran
                    });
                if let Some(c) = verifier_clock {
                    verifier_ms = c.elapsed().as_secs_f64() * 1e3;
                }
                ran
                    .map_err(|error| {
                        let failure = ServeFailure::from(error);
                        let class = failure.error;
                        driver_failure = Some(failure);
                        class
                    })
            },
        );
        if let (Some(c), Some(ple_ms)) = (window_clock, ple_ms) {
            let total = c.elapsed().as_secs_f64() * 1e3;
            let sums = super::original_serve_pool::window_trace::take();
            let parts: Vec<String> = super::original_serve_pool::window_trace::NAMES
                .iter()
                .zip(sums)
                .map(|(name, v)| format!("{name}={v:.2}"))
                .collect();
            eprintln!(
                "DBG window rows={} total={total:.2} ple={ple_ms:.2} sampling_setup={:.2} verifier={verifier_ms:.2} gpu_wait_and_head={:.2} {}",
                inputs.len(),
                total - ple_ms - verifier_ms,
                verifier_ms - sums[super::original_serve_pool::window_trace::POOL],
                parts.join(" ")
            );
        }
        match result {
            Ok(window) => {
                self.window_origin = Some(origin);
                Ok(window)
            }
            Err(error) => {
                if let Some(failure) = driver_failure.as_ref() {
                    operator_line("window", failure);
                }
                // A pool refusal is the cause; the driver error it provoked is its echo.
                Err(pool_error.unwrap_or(error))
            }
        }
    }

    fn commit_enqueued(&mut self, keep: usize) -> Result<()> {
        self.ledger.commit_enqueued(keep)
    }

    fn publish_committed<R>(&mut self, verifier: &mut OriginalVerifier<'ctx, R>, position: i64, committed: &[i32]) -> Result<()>
    where
        R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>,
    {
        let p = profile::span("publish.witnesses");
        let origin_after = self.session.original_origin_after(committed.len())?;
        let witnesses = self.session.original_qsa_witnesses()?;
        drop(p);
        let mut next: [Option<_>; 48] = std::array::from_fn(|_| None);
        {
            let p = profile::span("publish.workspace");
            let mut workspace = self.dense.native_batch_workspace(self.binding, self.context)?.ok_or(Error::IdentityMismatch)?;
            drop(p);
            // The twelve index checkpoints in one batch after the commit event (one stream drain, pooled buffers),
            // or one by one with a context synchronize each (LELEKA_SERVE_PUBLISH=serial, the earlier path).
            let p = profile::span("publish.index_checkpoint");
            let mut batched = if serial_publish() {
                None
            } else {
                Some(verifier.checkpoint_committed_qsa_all(&mut workspace).map_err(|e| driver_error(&e))?.map(Some))
            };
            drop(p);
            for (journal_layer, &slot) in self.slots.iter().enumerate() {
                let prior = witnesses[slot].as_ref().ok_or(Error::IdentityMismatch)?;
                let p = profile::span("publish.index_checkpoint");
                let index = match batched.as_mut() {
                    Some(all) => all[journal_layer].take().ok_or(Error::IdentityMismatch)?,
                    None => verifier
                        .with_committed_qsa(journal_layer, |index| index.checkpoint(&mut workspace))
                        .map_err(|e| driver_error(&e))?,
                };
                drop(p);
                let p = profile::span("publish.kv_prefix");
                let kv = self.qsa.committed_mapped_prefix(journal_layer).map_err(|e| driver_error(&e))?;
                drop(p);
                next[slot] = Some(prior.advanced(origin_after.clone(), index, kv)?);
            }
        }
        let p = profile::span("publish.session");
        if serial_publish() {
            self.session.publish_original_verified_rows(committed, self.ledger.limit(), next)?;
        } else {
            // fenced: the commit event was waited and the batched witness checkpoints drained above
            self.session.publish_original_verified_rows_fenced(committed, self.ledger.limit(), next)?;
        }
        drop(p);
        self.ledger.published(position, committed)
    }

    fn begin_adaptation(&mut self, next_round: u64) -> Result<()> {
        // generate.cpp `adapt()` when `(rounds + 1) % adapt_every == 0`, issued before the commit; its copies
        // run on the tier's own stream beside the commit and the draft (no work for the all-CPU tier).
        // The planning and the queueing are host work (0.6 ms on an adaptation round) that sat between the window and the commit/draft
        // launch; with the deferral they run once the draft is launched (`run_deferred_adaptation`) or, at the latest, at the join,
        // always before the next round's `apply_pending`. Opt-in (LELEKA_SERVE_ADAPT_DEFER=on); by default they run here as before.
        if adapt_defer() {
            if self.deferred_adaptation.is_some() {
                return Err(Error::IdentityMismatch);
            }
            self.deferred_adaptation = Some(next_round);
            return Ok(());
        }
        self.pool.begin_adaptation(next_round)
    }
    fn run_deferred_adaptation(&mut self) -> Result<()> {
        match self.deferred_adaptation.take() {
            Some(round) => self.pool.begin_adaptation(round),
            None => Ok(()),
        }
    }
    fn join_adaptation(&mut self, _work: ()) -> Result<()> {
        self.run_deferred_adaptation()
    }
    fn stage_draft_history(&mut self, consumed: &[i32], next: i32) -> Result<()> {
        self.executor.set_mtp_draft_history(self.binding, consumed, next)
    }

    fn draft_committed(
        &mut self,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        position: i64,
        accepted_row: usize,
        max_drafts: usize,
        min_p: f32,
        _coupled: bool,
    ) -> Result<DraftCompletion> {
        let before = self.window_origin.take().ok_or(Error::IdentityMismatch)?;
        let first = u64::try_from(position).map_err(|_| Error::InvalidPosition)?;
        if before.next_position() != first {
            return Err(Error::IdentityMismatch);
        }
        // The actor drafts the chain length it is configured with: the request's cap, or the adaptive window's plan for this round.
        self.apply_draft_cap(max_drafts)?;
        let p = profile::span("draft.receipt");
        let receipt = OriginalCommittedMtpReceipt::for_published_window(
            self.binding,
            self.session,
            self.context,
            window,
            selection,
            before,
            accepted_row,
        )?;
        drop(p);
        let _p = profile::span("draft.drafter");
        let drafted = self.executor.draft_committed_mtp(self.binding, self.session, self.draft, receipt, min_p, self.policy)?;
        let first_cell = i64::try_from(drafted.first_position()).map_err(|_| Error::Overflow)?
            + i64::try_from(drafted.accepted_row()).map_err(|_| Error::Overflow)?;
        Ok(DraftCompletion {
            ids: drafted.ids().to_vec(),
            probabilities: drafted.probabilities().to_vec(),
            first_cell,
            accepted_row: drafted.accepted_row(),
        })
    }
    fn launch_draft(
        &mut self,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        position: i64,
        accepted_row: usize,
        max_drafts: usize,
        min_p: f32,
        after: Option<&mut OriginalGpuEvent<'ctx>>,
    ) -> Result<()> {
        if self.launched.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let before = self.window_origin.take().ok_or(Error::IdentityMismatch)?;
        let first = u64::try_from(position).map_err(|_| Error::InvalidPosition)?;
        if before.next_position() != first {
            return Err(Error::IdentityMismatch);
        }
        // The actor drafts the chain length it is configured with: the request's cap, or the adaptive window's plan for this round.
        self.apply_draft_cap(max_drafts)?;
        let launched = self.executor.launch_committing_mtp(
            self.binding,
            self.session,
            self.draft,
            window,
            selection,
            before,
            accepted_row,
            min_p,
            self.policy,
            after,
        )?;
        self.launched = Some(launched);
        Ok(())
    }
    fn finish_draft(&mut self) -> Result<DraftCompletion> {
        let launched = self.launched.take().ok_or(Error::IdentityMismatch)?;
        let drafted = self.executor.finish_committing_mtp(self.binding, self.session, self.draft, launched, self.policy)?;
        let first_cell = i64::try_from(drafted.first_position()).map_err(|_| Error::Overflow)?
            + i64::try_from(drafted.accepted_row()).map_err(|_| Error::Overflow)?;
        Ok(DraftCompletion {
            ids: drafted.ids().to_vec(),
            probabilities: drafted.probabilities().to_vec(),
            first_cell,
            accepted_row: drafted.accepted_row(),
        })
    }
    fn drain_draft(&mut self) -> Result<()> {
        self.executor.mtp_idle(self.binding)
    }
    fn draft_first(
        &mut self,
        _seed: &(),
        _t: usize,
        _cell: i64,
        _token: i32,
        _max_drafts: usize,
        _min_p: f32,
        _coupled: bool,
    ) -> Result<DraftCompletion> {
        // generate.cpp calls `draft_first` only on the CLI's first window; the serve loop drafts from the
        // verifier window of the first decode round. There is no seed receipt to draft from here.
        Err(Error::Unsupported(Stage::Session))
    }
    fn drain_first(&mut self) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn greedy() -> SamplerParams {
        crate::qwen_forward::original_serve_config::greedy_params(1)
    }

    #[test]
    fn a_greedy_request_without_penalties_does_not_enable_the_sampling_head() {
        let sampling = RequestSampling::new(greedy(), SamplerPath::Split).unwrap();
        assert!(!sampling.enabled());
        let mut penalized = greedy();
        penalized.penalty_last_n = 64;
        assert!(RequestSampling::new(penalized, SamplerPath::Split).unwrap().enabled());
        let mut stochastic = SamplerParams::default();
        stochastic.temperature = 0.7;
        stochastic.greedy = false;
        assert!(RequestSampling::new(stochastic, SamplerPath::OneBlock).unwrap().enabled());
    }

    #[test]
    fn invalid_sampler_parameters_are_refused_before_any_window() {
        let mut bad = greedy();
        bad.top_p = 1.5;
        assert!(RequestSampling::new(bad, SamplerPath::Split).is_err());
        let mut nan = greedy();
        nan.temperature = f32::NAN;
        assert!(RequestSampling::new(nan, SamplerPath::Split).is_err());
    }

    #[test]
    fn the_host_outcome_names_the_four_things_the_stack_decides_on() {
        let outcome = HostOutcome { failed: false, dirty: true, state_lag: true, position: 9 };
        assert!(outcome.dirty && outcome.state_lag && !outcome.failed);
        assert_eq!(outcome.position, 9);
    }
}
