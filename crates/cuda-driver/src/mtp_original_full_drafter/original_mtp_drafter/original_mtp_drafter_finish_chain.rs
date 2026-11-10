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
        // draft j writes the cell first + a + j, and the ring ends at MTP_ORIGINAL_MAX_CELLS (upstream `max_steps`)
        let limit = crate::original_mtp_actor::chain_end_within_cells(
            (self.max_t as i32 - 1).min(max_drafts),
            first.saturating_add(a),
            MTP_ORIGINAL_MAX_CELLS,
        );
        crate::host_profile::add(chain_gate(policy.chain_pipeline, (cp, min_p, limit)), 0.0);
        if policy.chain_pipeline && !cp && min_p <= 0.0 && limit > 2 {
            let count = self.finish_chain_pipelined(ring, policy, (key, limit), (&mut ids, &mut probabilities))?;
            return Ok((ids, probabilities, count));
        }
        let output = self.finish_first_step(key)?;
        ids[0] = output.token;
        probabilities[0] = output.probability;
        let count = self.finish_chain_steps(ring, policy, (cp, limit, min_p), (&mut ids, &mut probabilities))?;
        Ok((ids, probabilities, count))
    }

    /// Chain steps 1..limit enqueued back to back behind the round graph (greedy drafts with `min_p` 0: the depth is
    /// known up front, every step's cell record is static and its token comes from the device), one stream drain, then
    /// every step's output is read and the shared numerical flags are checked once. The kernels and their order are
    /// those of the sequential path; only the host round trip between two steps (stream sync, flag read-back, record
    /// write, launch) is gone. The step graphs of this path are recorded without the flag resets, so a fault of any
    /// step stays set until the single read. While a graph is missing it is recorded first, on the idle stream.
    fn finish_chain_pipelined(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        policy: &OriginalMtpFullPolicy,
        (key, limit): (OriginalGraphKey, i32),
        (ids, probabilities): (&mut [i32; 8], &mut [f32; 8]),
    ) -> Result<usize> {
        let steps = 1..limit as usize;
        let first = if self.chain_graphs_recorded(steps.clone())? {
            None
        } else {
            let first = self.finish_first_step(key)?;
            self.record_chain_graphs(ring, policy, steps.clone())?;
            Some(first)
        };
        let _span = crate::host_profile::span("mtp.chain_pipelined");
        let stream = self.stream.as_mut().ok_or(Error::ContextPoisoned)?;
        let graphs = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?;
        let outputs = Self::run_chain(self.context, (graphs, stream), (key, steps), first);
        let outputs = outputs.inspect_err(|_| self.fail_if_poisoned())?;
        for (j, output) in outputs.into_iter().enumerate() {
            ids[j] = output.token;
            probabilities[j] = output.probability;
        }
        Ok(limit as usize)
    }

    /// Enqueues the steps back to back, drains the stream once and reads every output.
    fn run_chain(
        context: &'ctx Context<'ctx>,
        (graphs, stream): (&mut ChainGraphs<'ctx>, &mut OriginalGpuStream<'ctx>),
        (key, steps): (OriginalGraphKey, std::ops::Range<usize>),
        first: Option<OriginalMtpStepOutput>,
    ) -> Result<Vec<OriginalMtpStepOutput>> {
        // LELEKA_SERVE_PROFILE: the GPU time of the whole run (events around the enqueues), next to its wall time
        let mut timing = Self::timing_events(context);
        if let Some((a, _)) = timing.as_mut() {
            let _ = a.record(stream);
        }
        Self::enqueue_chain(graphs, stream, steps.clone())?;
        if let Some((_, b)) = timing.as_mut() {
            let _ = b.record(stream);
        }
        let done = stream.synchronize_with_receipt()?;
        if let Some(ms) = timing.as_ref().and_then(|(a, b)| a.elapsed_ms(b).ok()) {
            crate::host_profile::add("gpu.mtp_chain_pipelined", f64::from(ms));
        }
        Self::chain_outputs(graphs, key, steps, &done, first)
    }

    fn enqueue_chain(
        graphs: &mut ChainGraphs<'ctx>,
        stream: &mut OriginalGpuStream<'ctx>,
        steps: std::ops::Range<usize>,
    ) -> Result<()> {
        for j in steps {
            let graph = graphs.find_mut(chain_key(j))?.ok_or(Error::InvalidQwenShape)?;
            graph.mtp_stage_chain_ahead()?;
            graph.enqueue(stream)?;
        }
        Ok(())
    }

    /// The outputs of the round graph (when its read was deferred) and of every step, after the one drain; the flag
    /// words are checked with the last step.
    fn chain_outputs(
        graphs: &mut ChainGraphs<'ctx>,
        key: OriginalGraphKey,
        steps: std::ops::Range<usize>,
        done: &crate::OriginalStreamDrained<'ctx>,
        first: Option<OriginalMtpStepOutput>,
    ) -> Result<Vec<OriginalMtpStepOutput>> {
        let mut outputs = Vec::with_capacity(steps.len() + 1);
        outputs.push(match first {
            Some(output) => output,
            None => graphs.find_mut(key)?.ok_or(Error::InvalidQwenShape)?.mtp_finish_drained(done, false)?,
        });
        let last = steps.end - 1;
        for j in steps {
            let graph = graphs.find_mut(chain_key(j))?.ok_or(Error::InvalidQwenShape)?;
            outputs.push(graph.mtp_finish_drained(done, j == last)?);
        }
        Ok(outputs)
    }

    fn chain_graphs_recorded(&mut self, steps: std::ops::Range<usize>) -> Result<bool> {
        let graphs = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?;
        for j in steps {
            if graphs.find_mut(chain_key(j))?.is_none() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Records the missing no-reset step graphs; the stream must be idle (the round graph was read back).
    fn record_chain_graphs(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        policy: &OriginalMtpFullPolicy,
        steps: std::ops::Range<usize>,
    ) -> Result<()> {
        for j in steps {
            self.record_chain_graph(ring, policy, j)?;
        }
        Ok(())
    }

    fn record_chain_graph(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        policy: &OriginalMtpFullPolicy,
        j: usize,
    ) -> Result<()> {
        let full = self.full.as_ref().ok_or(Error::ContextPoisoned)?;
        let scalar = self.scalar.as_ref().ok_or(Error::ContextPoisoned)?;
        let graphs = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?;
        let stream = self.stream.as_mut().ok_or(Error::ContextPoisoned)?;
        let captures = graphs.captures();
        let pol = policy.for_capture(j, false);
        let graph = graphs.record(
            chain_key(j),
            stream,
            || full.prepare_chain_step(scalar, ring, j, &pol),
            |c, r| r.capture(c),
        )?;
        let metadata = graph.mtp_resource_metadata()?;
        if graphs.captures() != captures {
            self.graph_metadata = self.graph_metadata.checked_add(metadata).ok_or(Error::BudgetExceeded)?;
        }
        Ok(())
    }

    fn fail_if_poisoned(&mut self) {
        if self.context.is_poisoned() {
            self.failed = true;
        }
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
    pub fn record_scalar_prefill<'arena, 'loan>(
        &mut self,
        residual: &mut crate::OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        run: &mut RecordRun<'_, 'ctx, impl FnMut() -> bool>,
        rows: PrefillRows<'_>,
        sources: ScalarDraftKvSources<'_, 'ctx>,
    ) -> Result<DraftKvOutcome> {
        self.validate_context(self.context)?;
        let stream = self.stream.take().ok_or(Error::ContextPoisoned)?;
        let scalar = self.scalar.as_mut().ok_or(Error::ContextPoisoned)?;
        scalar.stream = Some(stream);
        let result = scalar.record(residual, run, rows, sources);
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

type ChainGraphs<'ctx> = OriginalGraphRegistry<'ctx, OriginalMtpDraftProgram<'ctx>>;

/// The graph key of the no-reset chain step `j`.
fn chain_key(j: usize) -> OriginalGraphKey {
    OriginalGraphKey::MtpChain { step: j as u8 }
}

/// Which condition of the pipelined chain decided this draft (profile counters `mtp.chain_gate.*`, one per draft).
fn chain_gate(switch_on: bool, (coupled, min_p, limit): (bool, f32, i32)) -> &'static str {
    if !switch_on {
        "mtp.chain_gate.switch_off"
    } else if coupled {
        "mtp.chain_gate.coupled"
    } else if min_p > 0.0 {
        "mtp.chain_gate.min_p"
    } else if limit <= 2 {
        "mtp.chain_gate.short"
    } else {
        "mtp.chain_gate.pipelined"
    }
}
