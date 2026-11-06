//! Moved out of the parent module by STRA-338: impl OriginalMtpDrafter (2).

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalMtpDrafter<'ctx> {
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn launch_inner(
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
        let cp = coupled.is_some();
        let (window, mut selection, (rows, first, policy_key)) =
            self.launch_prepare(ring, prior, (window, selection), (a, first_rows, direct_window, cp), policy)?;
        let key = OriginalGraphKey::MtpRound { rows: rows as u8, coupled: cp };
        let pol = policy.for_capture(0, cp);
        self.launch_record(ring, key, (&window, rows, cp), (first_rows.is_some(), direct_window, &pol))?;
        let stage = (&window, &mut selection, a);
        let generation = self.launch_enqueue(ring, prior, key, stage, (first_rows.is_some(), coupled, after))?;
        self.in_flight =
            Some(InFlightDraft { window, key, generation, a, rows, first, max_drafts, min_p, coupled: cp, policy_key });
        Ok(())
    }

    /// Admits the request, shares the window and stages the first residual of a one-row first draft.
    #[allow(clippy::type_complexity)]
    fn launch_prepare(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        (window, selection): (OriginalVerifyWindow<'ctx>, NativeHeadSelection),
        request: (usize, Option<usize>, bool, bool),
        policy: &OriginalMtpFullPolicy,
    ) -> Result<(Rc<OriginalVerifyWindow<'ctx>>, Option<NativeHeadSelection>, (usize, usize, [u32; 23]))> {
        let (_, first_rows, direct_window, _) = request;
        let admitted = self.launch_admit(ring, prior, (&window, &selection), request, policy)?;
        let window = Rc::new(window);
        let mut selection = Some(selection);
        if first_rows.is_some() {
            self.launch_stage_first(&window, &mut selection, admitted.0, direct_window)?;
        }
        Ok((window, selection, admitted))
    }

    /// Records (once) the round graph for `key` under the `mtp.launch_record` span.
    fn launch_record(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        key: OriginalGraphKey,
        (window, rows, cp): (&Rc<OriginalVerifyWindow<'ctx>>, usize, bool),
        (first_rows, direct_window, pol): (bool, bool, &OriginalMtpFullPolicy),
    ) -> Result<()> {
        let full = self.full.as_ref().ok_or(Error::ContextPoisoned)?;
        let scalar = self.scalar.as_ref().ok_or(Error::ContextPoisoned)?;
        let graphs = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?;
        let stream = self.stream.as_mut().ok_or(Error::ContextPoisoned)?;
        let span_record = crate::host_profile::span("mtp.launch_record");
        let first_capture = graphs.find_mut(key)?.is_none();
        let prepare =
            || Self::prepare_launch_round((full, scalar, &mut *ring), window, (rows, first_rows, direct_window), pol);
        let graph = graphs.record(key, stream, prepare, |c, r| r.capture(c))?;
        drop(span_record);
        if first_capture {
            Self::note_first_capture(&mut self.graph_metadata, graph, (rows, cp))?;
        }
        Ok(())
    }

    /// Stages the window and sampling state on the recorded graph, opens the ring mutation and enqueues the graph;
    /// returns the ring generation.
    fn launch_enqueue(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        key: OriginalGraphKey,
        stage: (&Rc<OriginalVerifyWindow<'ctx>>, &mut Option<NativeHeadSelection>, usize),
        flow: (bool, Option<(SamplerParams, &[i32; 4096])>, Option<&mut OriginalGpuEvent<'ctx>>),
    ) -> Result<u64> {
        let graphs = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?;
        let stream = self.stream.as_mut().ok_or(Error::ContextPoisoned)?;
        let graph = graphs.find_mut(key)?.ok_or(Error::InvalidQwenShape)?;
        let _span_stage = crate::host_profile::span("mtp.launch_stage_enqueue");
        Self::launch_stage_graph(graph, stream, stage, flow)?;
        let generation = ring.begin_original_graph_mutation(prior)?;
        Self::enqueue_round(self.context, &mut self.failed, graph, stream)?;
        Ok(generation)
    }

    /// Charges the metadata of a newly captured round graph to the draft budget.
    fn note_first_capture(
        graph_metadata: &mut usize,
        graph: &crate::original_gpu_schedule::OriginalGpuGraph<'ctx, OriginalMtpDraftProgram<'ctx>>,
        (rows, cp): (usize, bool),
    ) -> Result<()> {
        *graph_metadata = graph_metadata.checked_add(graph.mtp_resource_metadata()?).ok_or(Error::BudgetExceeded)?;
        if crate::host_profile::enabled() {
            eprintln!("DBG mtp round graph rows {rows} (coupled {cp}): {:?} nodes", graph.nodes());
        }
        Ok(())
    }

    /// Enqueues the staged round graph; a failure that poisoned the context fails the drafter.
    fn enqueue_round(
        context: &'ctx Context<'ctx>,
        failed: &mut bool,
        graph: &mut crate::original_gpu_schedule::OriginalGpuGraph<'ctx, OriginalMtpDraftProgram<'ctx>>,
        stream: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()> {
        if let Err(error) = graph.enqueue(stream) {
            if context.is_poisoned() {
                *failed = true;
            }
            return Err(error);
        }
        Ok(())
    }

    /// Validates the draft request against the ring, window and prior state; latches the owner, policy and window
    /// mode. Returns `(rows, first position, policy key)`.
    fn launch_admit(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        (window, selection): (&OriginalVerifyWindow<'ctx>, &NativeHeadSelection),
        (a, first_rows, direct_window, cp): (usize, Option<usize>, bool, bool),
        policy: &OriginalMtpFullPolicy,
    ) -> Result<(usize, usize, [u32; 23])> {
        self.launch_validate(ring, prior, (window, selection), policy)?;
        let (rows, first) = self.launch_shape(prior, window, (a, first_rows))?;
        if self.direct_window_mode.is_some_and(|old| old != direct_window) {
            return Err(Error::InvalidQwenShape);
        }
        self.direct_window_mode = Some(direct_window);
        let policy_key = self.launch_latch(prior, policy)?;
        if cp && !self.full.as_ref().ok_or(Error::ContextPoisoned)?.inner.coupled {
            return Err(Error::InvalidQwenShape);
        }
        Ok((rows, first, policy_key))
    }

    fn launch_validate(
        &self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        (window, selection): (&OriginalVerifyWindow<'ctx>, &NativeHeadSelection),
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        if self.in_flight.is_some() {
            return Err(Error::InvalidQwenShape);
        }
        self.validate_context(self.context)?;
        policy.validate_selected()?;
        ring.validate_snapshot(prior)?;
        window.validate_context(self.context)?;
        window.validate_selection(selection)
    }

    /// `(rows, first position)` of the draft, within the ring cells and the prior's end.
    fn launch_shape(
        &self,
        prior: &MtpInt8Snapshot,
        window: &OriginalVerifyWindow<'ctx>,
        (a, first_rows): (usize, Option<usize>),
    ) -> Result<(usize, usize)> {
        let rows = first_rows.unwrap_or(window.rows());
        let first = window.first_position();
        if first_rows.is_some() && window.rows() != 1 {
            return Err(Error::InvalidQwenShape);
        }
        if rows == 0
            || rows > self.max_t
            || a >= rows
            || first > prior.0.end
            || first.checked_add(rows.max(a + 1)).is_none_or(|n| n > MTP_ORIGINAL_MAX_CELLS)
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok((rows, first))
    }

    /// The ring owner and policy key may not change between rounds.
    fn launch_latch(&mut self, prior: &MtpInt8Snapshot, policy: &OriginalMtpFullPolicy) -> Result<[u32; 23]> {
        let owner = prior.owner_id();
        let policy_key = policy.capture_key();
        if self.ring_owner.as_ref().is_some_and(|old| !old.same_owner(&owner))
            || self.policy_key.is_some_and(|old| old != policy_key)
        {
            return Err(Error::InvalidQwenShape);
        }
        self.ring_owner = Some(owner);
        self.policy_key = Some(policy_key);
        Ok(policy_key)
    }

    /// Stages the first residual of the verifier window for a one-row first draft.
    fn launch_stage_first(
        &self,
        window: &Rc<OriginalVerifyWindow<'ctx>>,
        selection: &mut Option<NativeHeadSelection>,
        rows: usize,
        direct_window: bool,
    ) -> Result<()> {
        let full = self.full.as_ref().ok_or(Error::ContextPoisoned)?;
        if direct_window {
            full.stage_first_residual_direct(
                Rc::clone(window),
                selection.take().ok_or(Error::InvalidQwenShape)?,
                rows,
            )?;
        } else {
            full.stage_first_residual(Rc::clone(window), selection.take().ok_or(Error::InvalidQwenShape)?, rows)?;
        }
        Ok(())
    }

    /// The program the round graph captures: from verifier rows when the window is direct, else from scratch.
    fn prepare_launch_round(
        (full, scalar, ring): (
            &OriginalMtpFullForward<'ctx>,
            &OriginalMtpScalarPrefill<'ctx>,
            &mut MtpOriginalInt8<'ctx>,
        ),
        window: &Rc<OriginalVerifyWindow<'ctx>>,
        (rows, first_rows, direct_window): (usize, bool, bool),
        pol: &OriginalMtpFullPolicy,
    ) -> Result<OriginalMtpDraftProgram<'ctx>> {
        if direct_window {
            full.prepare_round_from_verifier_rows(scalar, ring, Rc::clone(window), rows, first_rows, pol)
        } else {
            full.prepare_round(scalar, ring, rows, pol)
        }
    }

    /// Waits the commit event, then stages the window (or the first residual) and the sampling state.
    fn launch_stage_graph(
        graph: &mut crate::original_gpu_schedule::OriginalGpuGraph<'ctx, OriginalMtpDraftProgram<'ctx>>,
        stream: &mut OriginalGpuStream<'ctx>,
        (window, selection, a): (&Rc<OriginalVerifyWindow<'ctx>>, &mut Option<NativeHeadSelection>, usize),
        (first_rows, coupled, after): (
            bool,
            Option<(SamplerParams, &[i32; 4096])>,
            Option<&mut OriginalGpuEvent<'ctx>>,
        ),
    ) -> Result<()> {
        // generate.cpp enqueues the draft on the commit's stream: here the draft stream waits the verifier's
        // commit event before its first command, so the GPU orders them without a host wait.
        if let Some(event) = after {
            event.wait_on(stream)?;
        }
        // Literal capture happens before h_tok/h_step/h_pos/h_row writes. Its real
        // mapped residual staging retains the completed verifier window before DMA.
        if first_rows {
            graph.mtp_stage_first_after_capture()?;
        } else {
            graph.mtp_stage_window(stream, Rc::clone(window), selection.take().ok_or(Error::InvalidQwenShape)?, a)?;
        }
        if let Some((params, history)) = coupled {
            graph.mtp_stage_sampling(params, history)?;
        }
        Ok(())
    }
}
