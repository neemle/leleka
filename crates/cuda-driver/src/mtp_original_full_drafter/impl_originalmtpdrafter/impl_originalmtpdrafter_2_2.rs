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
}
