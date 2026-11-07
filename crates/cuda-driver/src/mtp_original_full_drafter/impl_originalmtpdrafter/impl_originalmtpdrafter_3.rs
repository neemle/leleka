//! Moved out of the parent module by STRA-338: impl OriginalMtpDrafter (3).

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalMtpDrafter<'ctx> {
    /// Read back the first graph of the draft `launch_inner` enqueued, run the chain and close the ring mutation:
    /// the second half of `draft_from_verifier`, over the same ring and prior.
    pub(in super::super) fn finish_inner(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        let InFlightDraft { window, key, generation, a, rows, first, max_drafts, min_p, coupled: cp, policy_key } =
            self.in_flight.take().ok_or(Error::InvalidQwenShape)?;
        self.finish_admit(ring, prior, policy, policy_key)?;
        let (ids, probabilities, count) = self.finish_chain(ring, key, policy, (a, cp, first, max_drafts, min_p))?;
        window.validate_context(self.context)?;
        let end = first.checked_add(rows.max(a + count)).ok_or(Error::InvalidSize)?;
        let _span_ring = crate::host_profile::span("mtp.finish_ring");
        let snapshot = ring.finish_original_graph_mutation(prior, first, end, generation)?;
        Ok(CompletedOriginalMtpDraft {
            snapshot,
            generation,
            window,
            ids,
            probabilities,
            count,
            first,
            accepted_row: a,
        })
    }

    /// The first step's token (read back from the launched graph) and the chain steps that follow it.
    fn finish_chain(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        key: OriginalGraphKey,
        policy: &OriginalMtpFullPolicy,
        (a, cp, first, max_drafts, min_p): (usize, bool, usize, i32, f32),
    ) -> Result<([i32; 8], [f32; 8], usize)> {
        let mut ids = [0i32; 8];
        let mut probabilities = [0f32; 8];
        let output = self.finish_first_step(key)?;
        ids[0] = output.token;
        probabilities[0] = output.probability;
        // draft j writes the cell first + a + j, and the ring ends at MTP_ORIGINAL_MAX_CELLS (upstream `max_steps`)
        let limit = crate::original_mtp_actor::chain_end_within_cells(
            (self.max_t as i32 - 1).min(max_drafts),
            first.saturating_add(a),
            MTP_ORIGINAL_MAX_CELLS,
        );
        let count = self.finish_chain_steps(ring, policy, (cp, limit, min_p), (&mut ids, &mut probabilities))?;
        Ok((ids, probabilities, count))
    }

    fn finish_first_step(&mut self, key: OriginalGraphKey) -> Result<OriginalMtpStepOutput> {
        let graphs = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?;
        let stream = self.stream.as_mut().ok_or(Error::ContextPoisoned)?;
        let graph = graphs.find_mut(key)?.ok_or(Error::InvalidQwenShape)?;
        let span_first = crate::host_profile::span("mtp.finish_first_step");
        let first_result = graph.mtp_finish_step(stream);
        drop(span_first);
        first_result.inspect_err(|_| {
            if self.context.is_poisoned() {
                self.failed = true;
            }
        })
    }

    /// Runs chain steps 1.. while the draft probability stays at or above `min_p`; returns the token count.
    fn finish_chain_steps(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        policy: &OriginalMtpFullPolicy,
        (cp, limit, min_p): (bool, i32, f32),
        (ids, probabilities): (&mut [i32; 8], &mut [f32; 8]),
    ) -> Result<usize> {
        let full = self.full.as_ref().ok_or(Error::ContextPoisoned)?;
        let scalar = self.scalar.as_ref().ok_or(Error::ContextPoisoned)?;
        let graphs = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?;
        let stream = self.stream.as_mut().ok_or(Error::ContextPoisoned)?;
        let mut j = 1usize;
        while (j as i32) < limit && probabilities[j - 1] >= min_p {
            let parts = (full, scalar, &mut *graphs, &mut *stream);
            let step = Self::chain_step(self.context, parts, (&mut self.graph_metadata, &mut *ring), (j, cp, policy))?;
            let output = step.inspect_err(|_| {
                if self.context.is_poisoned() {
                    self.failed = true;
                }
            })?;
            ids[j] = output.token;
            probabilities[j] = output.probability;
            j += 1;
        }
        Ok(j)
    }

    fn finish_admit(
        &self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        policy: &OriginalMtpFullPolicy,
        policy_key: [u32; 23],
    ) -> Result<()> {
        self.validate_context(self.context)?;
        policy.validate_selected()?;
        ring.validate_snapshot(prior)?;
        if policy.capture_key() != policy_key
            || self.ring_owner.as_ref().is_none_or(|old| !old.same_owner(&prior.owner_id()))
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }

    /// Records (once) and runs the chain-step graph `j`; the outer error is a setup failure, the inner one the
    /// step's own (which fails the drafter when it poisoned the context).
    #[allow(clippy::type_complexity)]
    fn chain_step(
        context: &'ctx Context<'ctx>,
        (full, scalar, graphs, stream): (
            &OriginalMtpFullForward<'ctx>,
            &OriginalMtpScalarPrefill<'ctx>,
            &mut OriginalGraphRegistry<'ctx, OriginalMtpDraftProgram<'ctx>>,
            &mut OriginalGpuStream<'ctx>,
        ),
        (graph_metadata, ring): (&mut usize, &mut MtpOriginalInt8<'ctx>),
        (j, cp, policy): (usize, bool, &OriginalMtpFullPolicy),
    ) -> Result<Result<OriginalMtpStepOutput>> {
        let _span_chain = crate::host_profile::span("mtp.chain_step");
        let key = OriginalGraphKey::MtpStep { step: j as u8, coupled: cp };
        let pol = policy.for_capture(j, cp);
        let first_capture = graphs.find_mut(key)?.is_none();
        let graph = graphs.record(key, stream, || full.prepare_step(scalar, ring, j, &pol), |c, r| r.capture(c))?;
        if first_capture {
            *graph_metadata =
                graph_metadata.checked_add(graph.mtp_resource_metadata()?).ok_or(Error::BudgetExceeded)?;
            if crate::host_profile::enabled() {
                eprintln!("DBG mtp chain-step graph {j} (coupled {cp}): {:?} nodes", graph.nodes());
            }
        }
        graph.mtp_stage_chain()?;
        Ok(Self::chain_step_run(context, graph, stream))
    }

    /// Enqueues the staged step graph and reads its token back; with the serve profile on, the GPU time of the
    /// graph is measured with events around the launch.
    fn chain_step_run(
        context: &'ctx Context<'ctx>,
        graph: &mut crate::original_gpu_schedule::OriginalGpuGraph<'ctx, OriginalMtpDraftProgram<'ctx>>,
        stream: &mut OriginalGpuStream<'ctx>,
    ) -> Result<OriginalMtpStepOutput> {
        // LELEKA_SERVE_PROFILE: the GPU time of the step's graph (events around the launch), next to its wall time
        let mut timing = Self::timing_events(context);
        if let Some((a, _)) = timing.as_mut() {
            let _ = a.record(stream);
        }
        let step_result = graph.enqueue(stream).and_then(|_| {
            if let Some((_, b)) = timing.as_mut() {
                let _ = b.record(stream);
            }
            graph.mtp_finish_step(stream)
        });
        if let Some((a, b)) = timing.as_ref() {
            if let Ok(ms) = a.elapsed_ms(b) {
                crate::host_profile::add("gpu.mtp_chain_step", f64::from(ms));
            }
        }
        step_result
    }

    /// A pair of timing events when the serve profile is on and both can be created.
    fn timing_events(context: &'ctx Context<'ctx>) -> Option<(OriginalGpuEvent<'ctx>, OriginalGpuEvent<'ctx>)> {
        if !crate::host_profile::enabled() {
            return None;
        }
        match (
            context.original_gpu_event(crate::OriginalEventKind::Timing),
            context.original_gpu_event(crate::OriginalEventKind::Timing),
        ) {
            (Ok(a), Ok(b)) => Some((a, b)),
            _ => None,
        }
    }

    /// End of a verifier's life (the serve stack assembles a NEW verifier bank per request). The cached round programs
    /// of the direct mode captured the OLD bank's final-R span and keep its completed window alive, and the tail owner
    /// keeps the last staged window: that blocks `OriginalVerifyBank::close` (the bank is still shared) and makes the
    /// next request's first draft refuse (`stage_round`: the new bank's R is another address). Drain the draft stream,
    /// drop the cached programs and the staged window and forget the direct mode, so the next request captures against
    /// its own bank. The ring, the scalar prefix and the weights are untouched.
    pub fn release_verifier_bindings(&mut self) -> Result<()> {
        self.validate_context(self.context)?;
        self.stream.as_ref().ok_or(Error::ContextPoisoned)?.synchronize()?;
        // a launched draft that was never finished is drained with the stream; its ring mutation stays open
        self.in_flight = None;
        let cleared = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?.clear();
        self.graph_metadata = 0;
        self.direct_window_mode = None;
        let source = self.full.as_ref().ok_or(Error::ContextPoisoned)?.release_staged_source();
        if cleared.is_err() || source.is_err() {
            self.failed = true;
        }
        combine(cleared, source)
    }
    /// The scalar (non-MMQ) draft K/V prefill of a short prompt, run on THIS drafter's own scalar owner. The ring of
    /// the shared layout is paired with that owner's main arena (`validate_original_main`): a standalone
    /// `original_mtp_scalar_prefill` owns another scratch bank and is refused with InvalidQwenShape. `Drafter::new`
    /// moved the owner's stream into the drafter, so it is lent back for the call (the Original's `mtp.prefill` runs on
    /// the drafter's `cs_`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_scalar_prefill<'arena, 'loan>(
        &mut self,
        residual: &mut crate::OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut crate::NativeBatchWorkspace<'ctx>,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        tokens: &[i32],
        cell0: usize,
        first_needed: usize,
        retained: Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
        policy: &OriginalMtpScalarPolicy,
        cancelled: impl FnMut() -> bool,
    ) -> Result<DraftKvOutcome> {
        self.validate_context(self.context)?;
        let stream = self.stream.take().ok_or(Error::ContextPoisoned)?;
        let scalar = self.scalar.as_mut().ok_or(Error::ContextPoisoned)?;
        scalar.stream = Some(stream);
        let result =
            scalar.record(residual, workspace, ring, prior, tokens, cell0, first_needed, retained, policy, cancelled);
        self.stream = scalar.stream.take();
        if self.stream.is_none() || result.is_err() && self.context.is_poisoned() {
            self.failed = true;
        }
        result
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let graphs = self.graphs.take().map_or(Ok(()), OriginalGraphRegistry::close);
        let scalar = self.scalar.take().map_or(Ok(()), OriginalMtpScalarPrefill::close);
        let stream = self.stream.take().map_or(Ok(()), OriginalGpuStream::close);
        let full = self.full.take().map_or(Ok(()), OriginalMtpFullForward::close);
        combine(combine(combine(graphs, scalar), stream), full)
    }
}
