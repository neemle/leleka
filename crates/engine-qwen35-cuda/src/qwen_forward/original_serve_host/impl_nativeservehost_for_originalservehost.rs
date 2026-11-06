//! Moved out of the parent module by STRA-338: impl NativeServeHost_for_OriginalServeHost.

#[allow(unused_imports)]
use super::*;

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
        let window_clock = super::super::original_serve_pool::window_trace::now();
        let _ = super::super::original_serve_pool::window_trace::take();
        let session_position = self.position()?;
        self.ledger.begin_window(position, inputs, consumed, session_position)?;
        let first = usize::try_from(position).map_err(|_| Error::InvalidPosition)?;
        let origin = self.session.target_origin()?;
        let ple_span = profile::span("window.ple");
        let ple = if self.session.original_ple_required() {
            let predecessors = self.session.original_predecessors()?;
            Some(InputStage::original_window_ple(
                self.binding,
                self.kar.as_deref_mut(),
                self.context,
                predecessors,
                inputs,
            )?)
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
        let ledger = &*ledger;
        let result = history.with_sampling(
            binding,
            &**session,
            &origin,
            consumed,
            inputs,
            params,
            path,
            enabled,
            || if ledger.agrees_with(consumed) { Ok(()) } else { Err(Error::IdentityMismatch) },
            |sampling| {
                history_span.stop();
                let _p = profile::span("window.verifier");
                let verifier_clock = super::super::original_serve_pool::window_trace::now();
                let ran = verifier.run(inputs, first, ple.as_deref(), sampling, |rows, sink, copy| {
                    let group_clock = super::super::original_serve_pool::window_trace::now();
                    let ran = pool.run_group(rows, sink, copy).map_err(|error| {
                        pool_error = Some(error);
                        leleka_cuda_driver::Error::InvalidDriverValue(
                            "Original serve expert pool refused a layer group",
                        )
                    });
                    if let Some(c) = group_clock {
                        super::super::original_serve_pool::window_trace::add(
                            super::super::original_serve_pool::window_trace::POOL,
                            c.elapsed().as_secs_f64() * 1e3,
                        );
                    }
                    ran
                });
                if let Some(c) = verifier_clock {
                    verifier_ms = c.elapsed().as_secs_f64() * 1e3;
                }
                ran.map_err(|error| {
                    let failure = ServeFailure::from(error);
                    let class = failure.error;
                    driver_failure = Some(failure);
                    class
                })
            },
        );
        if let (Some(c), Some(ple_ms)) = (window_clock, ple_ms) {
            let total = c.elapsed().as_secs_f64() * 1e3;
            let sums = super::super::original_serve_pool::window_trace::take();
            let parts: Vec<String> = super::super::original_serve_pool::window_trace::NAMES
                .iter()
                .zip(sums)
                .map(|(name, v)| format!("{name}={v:.2}"))
                .collect();
            eprintln!(
                "DBG window rows={} total={total:.2} ple={ple_ms:.2} sampling_setup={:.2} verifier={verifier_ms:.2} gpu_wait_and_head={:.2} {}",
                inputs.len(),
                total - ple_ms - verifier_ms,
                verifier_ms - sums[super::super::original_serve_pool::window_trace::POOL],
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

    fn publish_committed<R>(
        &mut self,
        verifier: &mut OriginalVerifier<'ctx, R>,
        position: i64,
        committed: &[i32],
    ) -> Result<()>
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
            let mut workspace =
                self.dense.native_batch_workspace(self.binding, self.context)?.ok_or(Error::IdentityMismatch)?;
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
        // always before the next round's `apply_pending`. LELEKA_SERVE_ADAPT_DEFER=off runs them here as before.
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
        let drafted =
            self.executor.draft_committed_mtp(self.binding, self.session, self.draft, receipt, min_p, self.policy)?;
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
        let drafted =
            self.executor.finish_committing_mtp(self.binding, self.session, self.draft, launched, self.policy)?;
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
