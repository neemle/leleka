//! Moved out of the parent module by STRA-338: impl OriginalMtpDrafter.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalMtpDrafter<'ctx> {
    pub fn new(
        full: OriginalMtpFullForward<'ctx>,
        mut scalar: OriginalMtpScalarPrefill<'ctx>,
    ) -> Result<Self> {
        full.validate_context(scalar.context)?;
        scalar.validate()?;
        if full.inner.max_t != scalar.max_t || scalar.has_pending {
            return Err(Error::InvalidQwenShape);
        }
        let c = scalar.context;
        let max_t = scalar.max_t;
        let stream = scalar.stream.take().ok_or(Error::ContextPoisoned)?;
        let mut result = Self {
            full: Some(full),
            scalar: Some(scalar),
            graphs: None,
            stream: Some(stream),
            context: c,
            failed: false,
            max_t,
            graph_metadata: 0,
            direct_window_mode: None,
            ring_owner: None,
            policy_key: None,
            in_flight: None,
        };
        let op = (|| {
            result.graphs = Some(OriginalGraphRegistry::new(
                c,
                2 * (max_t + max_t.saturating_sub(2)),
            )?);
            Ok(())
        })();
        if let Err(primary) = op {
            return combine(Err(primary), result.close_inner());
        }
        Ok(result)
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(self.context, c) {
            return Err(Error::ContextMismatch);
        }
        if self.failed || c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        self.full
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .validate_context(c)?;
        validate_scalar_prefix(self.scalar.as_ref().ok_or(Error::ContextPoisoned)?)?;
        self.stream
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .validate_context(c)
    }
    pub fn metadata_bytes(&self) -> Result<usize> {
        Ok(std::mem::size_of::<Self>()
            + self
                .graphs
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .metadata_bytes()
            + self.graph_metadata)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    /// Original source does not clamp min_p or turn max_drafts==0 into no work:
    /// draft0 always runs; continuation uses the literal comparison below.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        a: usize,
        max_drafts: i32,
        min_p: f32,
        policy: &OriginalMtpFullPolicy,
        coupled: Option<(SamplerParams, &[i32; 4096])>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        self.draft_inner(
            ring, prior, window, selection, a, max_drafts, min_p, policy, coupled, None, false,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn draft_first(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        rows: usize,
        max_drafts: i32,
        min_p: f32,
        policy: &OriginalMtpFullPolicy,
        coupled: Option<(SamplerParams, &[i32; 4096])>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        self.draft_inner(
            ring,
            prior,
            window,
            selection,
            0,
            max_drafts,
            min_p,
            policy,
            coupled,
            Some(rows),
            false,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_inner(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        a: usize,
        max_drafts: i32,
        min_p: f32,
        policy: &OriginalMtpFullPolicy,
        coupled: Option<(SamplerParams, &[i32; 4096])>,
        first_rows: Option<usize>,
        direct_window: bool,
        after: Option<&mut OriginalGpuEvent<'ctx>>,
    ) -> Result<()> {
        if self.in_flight.is_some() {
            return Err(Error::InvalidQwenShape);
        }
        self.validate_context(self.context)?;
        policy.validate_selected()?;
        ring.validate_snapshot(prior)?;
        window.validate_context(self.context)?;
        window.validate_selection(&selection)?;
        let rows = first_rows.unwrap_or(window.rows());
        let first = window.first_position();
        if first_rows.is_some() && window.rows() != 1 {
            return Err(Error::InvalidQwenShape);
        }
        if rows == 0
            || rows > self.max_t
            || a >= rows
            || first > prior.0.end
            || first
                .checked_add(rows.max(a + 1))
                .is_none_or(|n| n > MTP_ORIGINAL_MAX_CELLS)
        {
            return Err(Error::InvalidQwenShape);
        }
        if self
            .direct_window_mode
            .is_some_and(|old| old != direct_window)
        {
            return Err(Error::InvalidQwenShape);
        }
        self.direct_window_mode = Some(direct_window);
        let owner = prior.owner_id();
        let policy_key = policy.capture_key();
        if self
            .ring_owner
            .as_ref()
            .is_some_and(|old| !old.same_owner(&owner))
            || self.policy_key.is_some_and(|old| old != policy_key)
        {
            return Err(Error::InvalidQwenShape);
        }
        self.ring_owner = Some(owner);
        self.policy_key = Some(policy_key);
        let cp = coupled.is_some();
        if cp
            && !self
                .full
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .inner
                .coupled
        {
            return Err(Error::InvalidQwenShape);
        }
        let window = Rc::new(window);
        let mut selection = Some(selection);
        if first_rows.is_some() {
            let full = self.full.as_ref().ok_or(Error::ContextPoisoned)?;
            if direct_window {
                full.stage_first_residual_direct(
                    Rc::clone(&window),
                    selection.take().ok_or(Error::InvalidQwenShape)?,
                    rows,
                )?;
            } else {
                full.stage_first_residual(
                    Rc::clone(&window),
                    selection.take().ok_or(Error::InvalidQwenShape)?,
                    rows,
                )?;
            }
        }
        let pol = policy.for_capture(0, cp);
        let key = OriginalGraphKey::MtpRound {
            rows: rows as u8,
            coupled: cp,
        };
        let full = self.full.as_ref().ok_or(Error::ContextPoisoned)?;
        let scalar = self.scalar.as_ref().ok_or(Error::ContextPoisoned)?;
        let graphs = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?;
        let stream = self.stream.as_mut().ok_or(Error::ContextPoisoned)?;
        let span_record = crate::host_profile::span("mtp.launch_record");
        let first_capture = graphs.find_mut(key)?.is_none();
        let graph = graphs.record(
            key,
            stream,
            || {
                if direct_window {
                    full.prepare_round_from_verifier_rows(
                        scalar,
                        ring,
                        Rc::clone(&window),
                        rows,
                        first_rows.is_some(),
                        &pol,
                    )
                } else {
                    full.prepare_round(scalar, ring, rows, &pol)
                }
            },
            |c, r| r.capture(c),
        )?;
        drop(span_record);
        if first_capture {
            self.graph_metadata = self
                .graph_metadata
                .checked_add(graph.mtp_resource_metadata()?)
                .ok_or(Error::BudgetExceeded)?;
            if crate::host_profile::enabled() {
                eprintln!("DBG mtp round graph rows {rows} (coupled {cp}): {:?} nodes", graph.nodes());
            }
        }
        let _span_stage = crate::host_profile::span("mtp.launch_stage_enqueue");
        // generate.cpp enqueues the draft on the commit's stream: here the draft stream waits the verifier's
        // commit event before its first command, so the GPU orders them without a host wait.
        if let Some(event) = after {
            event.wait_on(stream)?;
        }
        // Literal capture happens before h_tok/h_step/h_pos/h_row writes. Its real
        // mapped residual staging retains the completed verifier window before DMA.
        if first_rows.is_some() {
            graph.mtp_stage_first_after_capture()?;
        } else {
            graph.mtp_stage_window(
                stream,
                Rc::clone(&window),
                selection.take().ok_or(Error::InvalidQwenShape)?,
                a,
            )?;
        }
        if let Some((params, history)) = coupled {
            graph.mtp_stage_sampling(params, history)?;
        }
        let generation = ring.begin_original_graph_mutation(prior)?;
        if let Err(error) = graph.enqueue(stream) {
            if self.context.is_poisoned() {
                self.failed = true;
            }
            return Err(error);
        }
        self.in_flight = Some(InFlightDraft {
            window,
            key,
            generation,
            a,
            rows,
            first,
            max_drafts,
            min_p,
            coupled: cp,
            policy_key,
        });
        Ok(())
    }

    /// Read back the first graph of the draft `launch_inner` enqueued, run the chain and close the ring mutation:
    /// the second half of `draft_from_verifier`, over the same ring and prior.
    pub(super) fn finish_inner(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        let InFlightDraft { window, key, generation, a, rows, first, max_drafts, min_p, coupled: cp, policy_key } =
            self.in_flight.take().ok_or(Error::InvalidQwenShape)?;
        self.validate_context(self.context)?;
        policy.validate_selected()?;
        ring.validate_snapshot(prior)?;
        if policy.capture_key() != policy_key
            || self.ring_owner.as_ref().is_none_or(|old| !old.same_owner(&prior.owner_id()))
        {
            return Err(Error::InvalidQwenShape);
        }
        let full = self.full.as_ref().ok_or(Error::ContextPoisoned)?;
        let scalar = self.scalar.as_ref().ok_or(Error::ContextPoisoned)?;
        let graphs = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?;
        let stream = self.stream.as_mut().ok_or(Error::ContextPoisoned)?;
        let graph = graphs.find_mut(key)?.ok_or(Error::InvalidQwenShape)?;
        let mut ids = [0i32; 8];
        let mut probabilities = [0f32; 8];
        let mut count;
        let span_first = crate::host_profile::span("mtp.finish_first_step");
        let first_result = graph.mtp_finish_step(stream);
        drop(span_first);
        let output = match first_result {
            Ok(o) => o,
            Err(error) => {
                if self.context.is_poisoned() {
                    self.failed = true;
                }
                return Err(error);
            }
        };
        ids[0] = output.token;
        probabilities[0] = output.probability;
        count = 1;
        // draft j writes the cell first + a + j, and the ring ends at MTP_ORIGINAL_MAX_CELLS (upstream `max_steps`)
        let limit = crate::original_mtp_actor::chain_end_within_cells(
            (self.max_t as i32 - 1).min(max_drafts),
            first.saturating_add(a),
            MTP_ORIGINAL_MAX_CELLS,
        );
        let mut j = 1usize;
        while (j as i32) < limit && probabilities[j - 1] >= min_p {
            let _span_chain = crate::host_profile::span("mtp.chain_step");
            let key = OriginalGraphKey::MtpStep {
                step: j as u8,
                coupled: cp,
            };
            let pol = policy.for_capture(j, cp);
            let first_capture = graphs.find_mut(key)?.is_none();
            let graph = graphs.record(
                key,
                stream,
                || full.prepare_step(scalar, ring, j, &pol),
                |c, r| r.capture(c),
            )?;
            if first_capture {
                self.graph_metadata = self
                    .graph_metadata
                    .checked_add(graph.mtp_resource_metadata()?)
                    .ok_or(Error::BudgetExceeded)?;
                if crate::host_profile::enabled() {
                    eprintln!("DBG mtp chain-step graph {j} (coupled {cp}): {:?} nodes", graph.nodes());
                }
            }
            graph.mtp_stage_chain()?;
            // LELEKA_SERVE_PROFILE: the GPU time of the step's graph (events around the launch), next to its wall time
            let mut timing = if crate::host_profile::enabled() {
                match (
                    self.context.original_gpu_event(crate::OriginalEventKind::Timing),
                    self.context.original_gpu_event(crate::OriginalEventKind::Timing),
                ) {
                    (Ok(a), Ok(b)) => Some((a, b)),
                    _ => None,
                }
            } else {
                None
            };
            if let Some((a, _)) = timing.as_mut() {
                let _ = a.record(stream);
            }
            let step_result = graph
                .enqueue(stream)
                .and_then(|_| {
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
            let output = match step_result {
                Ok(o) => o,
                Err(error) => {
                    if self.context.is_poisoned() {
                        self.failed = true;
                    }
                    return Err(error);
                }
            };
            ids[j] = output.token;
            probabilities[j] = output.probability;
            count += 1;
            j += 1;
        }
        window.validate_context(self.context)?;
        let end = first
            .checked_add(rows.max(a + count))
            .ok_or(Error::InvalidSize)?;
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
    /// End of a verifier's life (the serve stack assembles a NEW verifier bank per request). The cached round programs of the
    /// direct mode captured the OLD bank's final-R span and keep its completed window alive, and the tail owner keeps the last
    /// staged window: that blocks `OriginalVerifyBank::close` (the bank is still shared) and makes the next request's first
    /// draft refuse (`stage_round`: the new bank's R is another address). Drain the draft stream, drop the cached programs and
    /// the staged window and forget the direct mode, so the next request captures against its own bank. The ring, the scalar
    /// prefix and the weights are untouched.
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
    /// The scalar (non-MMQ) draft K/V prefill of a short prompt, run on THIS drafter's own scalar owner. The ring of the shared
    /// layout is paired with that owner's main arena (`validate_original_main`): a standalone `original_mtp_scalar_prefill`
    /// owns another scratch bank and is refused with InvalidQwenShape. `Drafter::new` moved the owner's stream into the drafter,
    /// so it is lent back for the call (the Original's `mtp.prefill` runs on the drafter's `cs_`).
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
        let result = scalar.record(
            residual, workspace, ring, prior, tokens, cell0, first_needed, retained, policy, cancelled,
        );
        self.stream = scalar.stream.take();
        if self.stream.is_none() || result.is_err() && self.context.is_poisoned() {
            self.failed = true;
        }
        result
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let graphs = self
            .graphs
            .take()
            .map_or(Ok(()), OriginalGraphRegistry::close);
        let scalar = self
            .scalar
            .take()
            .map_or(Ok(()), OriginalMtpScalarPrefill::close);
        let stream = self.stream.take().map_or(Ok(()), OriginalGpuStream::close);
        let full = self
            .full
            .take()
            .map_or(Ok(()), OriginalMtpFullForward::close);
        combine(combine(combine(graphs, scalar), stream), full)
    }
}
