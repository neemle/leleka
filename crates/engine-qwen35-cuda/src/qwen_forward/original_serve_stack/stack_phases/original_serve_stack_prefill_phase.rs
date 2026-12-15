//! The prefill phase of OriginalServeStack: conditions prompt[resume..n-1] chunk by chunk, refills lent expert
//! slots, seeds the expert tier from the prompt's routing and sets up the MTP actor and prompt options.

use super::{
    Clock, Error, ModelBinding, OriginalPromptInput, OriginalServeStack, PlanLimits, PromptOptions, PromptPath,
    PromptPlan, Rc, Result, ResumePoint, SeedReport, ServeRequest, SpecError, dbg_el, original_serve_residency,
    original_serve_seed, plan_error, profile,
};
use crate::model_binding::weight_binding::RoutedShape;

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// Condition `prompt[resume..n-1]` through the batched Original prefill, one chunk transaction at a time
    /// (the session and the draft ring stand at `resume`; with the conversation cache's `STRATA_CKPT_REREAD`
    /// they stand at 0 and the reread segment comes first). After each published chunk the conversation cache
    /// takes its periodic and turn/root checkpoints.
    ///
    /// With the expert tier, the swaps in flight land first (generate.cpp `apply_pending(true)`), every chunk
    /// borrows the cache's last slots (`prefill_chunk`) and every lent slot is refilled before the decode
    /// phase, whatever the read's outcome (generate.cpp `refill`).
    pub(in super::super) fn prefill_phase(
        &mut self,
        request: &ServeRequest,
        resume: usize,
        cancel: &mut impl FnMut() -> bool,
    ) -> std::result::Result<(), SpecError> {
        let seeding = self.begin_prefill(cold_start(request.prompt.len(), resume))?;
        let p = profile::span("prefill.read");
        let read = self.prefill_actions(request, resume, cancel);
        drop(p);
        let _p = profile::span("prefill.refill");
        let defer = self.refill_deferred(read.is_ok(), seeding);
        let refilled = self.refill_after_read(defer);
        let routing = if seeding { self.moe.take_prompt_routing() } else { None };
        let seeded = self.seed_after_read((&read, &refilled), routing, defer);
        self.state.refill_due = defer;
        match (read, refilled, seeded) {
            (Ok(()), Err(error), _) | (Ok(()), Ok(()), Err(error)) => {
                self.mark_broken(error);
                Err(SpecError::Forward(error))
            }
            (read, _, _) => read,
        }
    }
    /// A failed or cancelled read still refills at once (generate.cpp `refill`); a good one overlaps the copies with
    /// the decode phase's host-side assembly (the prompt-routing seed needs the lent slots refilled first, so it
    /// turns the deferral off for its requests).
    fn refill_deferred(&self, read_ok: bool, seeding: bool) -> bool {
        read_ok
            && !seeding
            && self.binding.settings().memory.refill_defer
            && self.tier.loan.is_some()
            && self.expert_cache.is_some()
    }
    /// The start of a request's prompt phase: swaps in flight land first, and the MoE stage starts counting routes
    /// when the prompt seeds the placement (only at a `cold_start`). Returns whether it does.
    fn begin_prefill(&mut self, cold: bool) -> std::result::Result<bool, SpecError> {
        self.tier.residency.begin_request();
        self.state.seed_report = None;
        if let Some(cache) = self.expert_cache.as_mut() {
            let _p = profile::span("prefill.wait_swaps");
            cache
                .wait_swaps()
                .map_err(|e| SpecError::Forward(super::super::super::original_serve_verifier::driver_error(&e)))?;
        }
        // LELEKA_ORIGINAL_SERVE_SEED: the MoE stage adds its host-known route counts per (layer, expert)
        let seeding = cold && self.config.expert_tier.seed_swaps > 0 && self.expert_cache.is_some();
        if seeding {
            let entries = self.binding.routed_shape().table_len();
            self.moe.capture_prompt_routing(Some(entries), self.config.expert_tier.seed_decay);
        }
        Ok(seeding)
    }
    /// The lent slots' refill after the read, unless it is deferred into the decode phase.
    fn refill_after_read(&mut self, defer: bool) -> Result<()> {
        match (self.tier.loan, self.expert_cache.as_mut()) {
            (Some(_), Some(cache)) if !defer => original_serve_residency::refill_lent(
                self.binding,
                &self.moe,
                cache,
                &mut self.tier.residency.spans,
                false,
            )
            .map(|_| ()),
            _ => Ok(()),
        }
    }
    fn seed_after_read(
        &mut self,
        (read, refilled): (&std::result::Result<(), SpecError>, &Result<()>),
        routing: Option<Vec<f32>>,
        defer: bool,
    ) -> Result<()> {
        match (read, refilled, routing) {
            (Ok(()), Ok(()), Some(counts)) if !defer => {
                let _p = profile::span("prefill.seed");
                self.seed_residency(&counts)
            }
            _ => Ok(()),
        }
    }

    /// Put the prompt's own routing into the tier's placement before the first window (see `original_serve_seed`).
    pub(in super::super) fn seed_residency(&mut self, counts: &[f32]) -> Result<()> {
        let tier = &self.config.expert_tier;
        let (max, keep, usage) = (tier.seed_swaps, tier.seed_keep, tier.seed_usage);
        let Some(cache) = self.expert_cache.as_mut() else { return Ok(()) };
        let started = self.config.clock.now();
        let shape = self.binding.routed_shape();
        if seed_rows_capped(shape, tier.seed_max_rows, counts, self.binding.settings().diagnostics.seed_trace) {
            return Ok(());
        }
        let swaps = original_serve_seed::plan(shape, counts, cache, (max, keep), tier.adapt_tuning);
        let planned = self.config.clock.since(started);
        let mut report = original_serve_seed::summarize(shape, counts, &swaps);
        let mut sources = original_serve_seed::SwapSources {
            binding: self.binding,
            moe: &self.moe,
            cpu: &mut self.pool,
            known: &mut self.tier.residency.spans,
        };
        original_serve_seed::queue_swaps(&mut sources, cache, &swaps)?;
        report.plan_ms = planned.as_secs_f64() * 1e3;
        report.queue_ms = (self.config.clock.since(started) - planned).as_secs_f64() * 1e3;
        self.tier.residency.add_usage(counts, usage);
        trace_seed_report(&report, self.binding.settings().diagnostics.seed_trace);
        self.state.seed_report = Some(report);
        if self.binding.settings().diagnostics.seed_trace {
            self.state.seed_counts = Some(counts.to_vec());
        }
        Ok(())
    }

    /// `LELEKA_SEED_TRACE`: how much of the request's decode routing (the adaptive counts, so for a static arm) the
    /// resident set covers: the starting profile's set, the prompt's top experts (what the seed installs, per layer
    /// slot counts of the profile) and the best any static set could do (the decode's own top experts).
    pub(in super::super) fn seed_coverage_trace(&mut self) {
        let Some(prompt) = self.state.seed_counts.take() else { return };
        let usage = self.tier.residency.usage();
        if usage.len() != prompt.len() || self.config.expert_tier.adapt_every != 0 {
            return;
        }
        let shape = self.binding.routed_shape();
        let mut slots = vec![0usize; shape.layers];
        let mut initial = vec![false; shape.table_len()];
        for &(layer, expert) in self.tier.initial_owners.iter().flatten() {
            slots[layer] += 1;
            initial[layer * shape.experts + expert] = true;
        }
        let total: f64 = usage.iter().map(|&u| f64::from(u)).sum();
        if total <= 0.0 {
            return;
        }
        let (by_prompt, oracle, by_initial) = coverage_by_layer(shape, (usage, &prompt), (&slots, &initial));
        // Opt-in: `seed_counts` is only recorded under LELEKA_SEED_TRACE, so this returns early (and prints nothing)
        // otherwise.
        eprintln!(
            "DBG seed-coverage: decode entries {total:.0}; covered by the starting set {:.1}%, \
             the prompt's top experts {:.1}%, the decode's own top experts {:.1}% (oracle)",
            100.0 * by_initial / total,
            100.0 * by_prompt / total,
            100.0 * oracle / total
        );
    }

    pub(in super::super) fn prefill_actions(
        &mut self,
        request: &ServeRequest,
        resume: usize,
        cancel: &mut impl FnMut() -> bool,
    ) -> std::result::Result<(), SpecError> {
        let binding: &ModelBinding = self.binding;
        let n = request.prompt.len();
        crate::bringup_trace!("DBG[{:.0}s] prefill_phase start n={n} resume={resume}", dbg_el());
        self.prefill_mtp_setup(request, n)?;
        if n < 2 {
            return Ok(());
        }
        let setup_span = profile::span("prefill.setup");
        let tokens: Vec<u32> = request.prompt.iter().map(|&t| t as u32).collect();
        let source = OriginalPromptInput::from_tokenized(binding, &tokens)?;
        let plan = self.prompt_plan(&tokens, resume, n)?;
        drop(setup_span);
        for action in plan {
            if self.prefill_action(request, &source, action, cancel)?.is_break() {
                break;
            }
        }
        if self.session.target_origin()?.next_position() != (n as u64 - 1) {
            return Err(Error::IdentityMismatch.into());
        }
        self.prefix_after_prefill(&request.prompt);
        Ok(())
    }
    /// generate.cpp: mtp.set_prompt_len(n) before the prompt is read; the draft cap and the request's
    /// sampling parameters configure the actor for the whole request.
    fn prefill_mtp_setup(&mut self, request: &ServeRequest, n: usize) -> std::result::Result<(), SpecError> {
        let binding: &ModelBinding = self.binding;
        let mtp_setup_span = profile::span("prefill.mtp_setup");
        self.executor.set_mtp_prompt_len(binding, n as i64)?;
        self.executor.set_mtp_max_drafts(
            binding,
            i32::try_from(self.policy.settings.max_drafts()).map_err(|_| Error::Overflow)?,
        )?;
        self.executor.set_mtp_draft_sampling(binding, &request.params)?;
        drop(mtp_setup_span);
        Ok(())
    }
    fn prompt_options(&self, resume: usize) -> Result<(PromptOptions, Option<usize>)> {
        let options = PromptOptions {
            context_tokens: usize::try_from(self.config.max_context).map_err(|_| Error::Overflow)?,
            prompt_cache: false,
            turn_token: None,
            root_min: 0,
            // every conditioning read goes through the batched prefill (the verify-window read of short
            // prompts needs the verifier during the prompt phase; see the open items)
            short_read: 64,
            force_batched: true,
            verify_width: 4,
            auto_max: 8192,
            grid: 0,
        };
        Ok(match (&self.prefix, &self.conversation) {
            // the prefix cache reads on its grid and has no turn/root cuts: every checkpoint is a pure function of its
            // tokens (a request that resumes between two grid points, from a request-end checkpoint, reads its suffix
            // in as few chunks as the capacity allows: its states are not grid-canonical anyway)
            (Some(prefix), _) => {
                let grid = if resume.rem_euclid(prefix.block_tokens()) == 0 { prefix.block_tokens() } else { 0 };
                (PromptOptions { grid, ..options }, None)
            }
            (None, Some(conversation)) => (conversation.config().plan_options(options), conversation.reread_to()),
            (None, None) => (options, None),
        })
    }
    fn prompt_plan<'t>(
        &self,
        tokens: &'t [u32],
        resume: usize,
        n: usize,
    ) -> std::result::Result<PromptPlan<'t>, SpecError> {
        let (options, reread_to) = self.prompt_options(resume)?;
        let capacity = self.config.capacity;
        let plan = PromptPlan::new_in_context(
            self.binding.input_constants().bound_cells(),
            tokens,
            ResumePoint { resume, reread_to },
            None,
            PlanLimits::new(options, capacity),
        )
        .map_err(|e| {
            crate::bringup_trace!("DBG[{:.0}s] PromptPlan::new err {e:?} (n={n} capacity={capacity})", dbg_el());
            plan_error(e)
        })?;
        crate::bringup_trace!("DBG[{:.0}s] prompt plan ok", dbg_el());
        Ok(plan)
    }
    /// One planned prompt action: a batched chunk read, or the final seed that ends the conditioning.
    fn prefill_action(
        &mut self,
        request: &ServeRequest,
        source: &Rc<OriginalPromptInput>,
        action: crate::backend::original_prompt::PromptAction,
        cancel: &mut impl FnMut() -> bool,
    ) -> std::result::Result<std::ops::ControlFlow<()>, SpecError> {
        trace_action(&action);
        if action.path == PromptPath::FinalSeed {
            // the last prompt token is the first verify input of the decode phase
            return Ok(std::ops::ControlFlow::Break(()));
        }
        let PromptPath::Batched { .. } = action.path else {
            return Err(Error::IdentityMismatch.into());
        };
        if self.session.target_origin()?.next_position() != action.first as u64 {
            return Err(Error::IdentityMismatch.into());
        }
        if cancel() {
            return Err(SpecError::Cancelled);
        }
        if let Some(prefix) = self.prefix.as_mut() {
            prefix.before_chunk(action.first);
        }
        self.prefill_chunk(source, action.count, cancel)?;
        self.after_prompt_action(&request.prompt, &action);
        self.prefix_after_chunk(&request.prompt, action.first + action.count);
        Ok(std::ops::ControlFlow::Continue(()))
    }
}

/// Whether the request starts cold: its prompt phase reads at least as many tokens as it reuses. Only such a prompt's
/// routing seeds the placement. After a short append the routing of the few new tokens says less about the session than
/// the placement the adaptation has learned, and moving experts for it costs the request time.
fn cold_start(prompt_tokens: usize, resume: usize) -> bool {
    prompt_tokens.saturating_sub(resume) >= resume
}

fn trace_action(action: &crate::backend::original_prompt::PromptAction) {
    crate::bringup_trace!(
        "DBG[{:.0}s] prompt action path={:?} first={} count={}",
        dbg_el(),
        action.path,
        action.first,
        action.count
    );
}
/// True when the prompt routed more rows than the seed cap allows (the seed is skipped).
fn seed_rows_capped(shape: RoutedShape, max_rows: usize, counts: &[f32], seed_trace: bool) -> bool {
    if max_rows == 0 {
        return false;
    }
    let rows = original_serve_seed::summarize(shape, counts, &[]).rows;
    if rows <= max_rows as u64 {
        return false;
    }
    if seed_trace {
        eprintln!("DBG seed: skipped, the prompt routed {rows} rows (cap {max_rows})");
    }
    true
}
fn trace_seed_report(report: &SeedReport, seed_trace: bool) {
    if seed_trace {
        eprintln!(
            "DBG seed: prompt rows {} routed -> {} swaps (gain {:.0}, most in one layer {}), plan {:.2} ms, \
             queue {:.2} ms",
            report.rows, report.planned, report.gain, report.max_layer_swaps, report.plan_ms, report.queue_ms
        );
    }
}
/// What the decode's routing hits per layer in the prompt's top experts, the decode's own top experts and the
/// starting set.
fn coverage_by_layer(
    shape: RoutedShape,
    (usage, prompt): (&[f32], &[f32]),
    (slots, initial): (&[usize], &[bool]),
) -> (f64, f64, f64) {
    let (mut by_prompt, mut oracle, mut by_initial) = (0f64, 0f64, 0f64);
    for (layer, &layer_slots) in slots.iter().enumerate().take(shape.layers) {
        let range = layer * shape.experts..(layer + 1) * shape.experts;
        let mut order: Vec<usize> = (0..shape.experts).collect();
        order.sort_by(|&a, &b| prompt[range.start + b].total_cmp(&prompt[range.start + a]));
        by_prompt += order.iter().take(layer_slots).map(|&e| f64::from(usage[range.start + e])).sum::<f64>();
        let mut best: Vec<f32> = usage[range.clone()].to_vec();
        best.sort_by(|a, b| b.total_cmp(a));
        oracle += best.iter().take(layer_slots).map(|&u| f64::from(u)).sum::<f64>();
        let held = (0..shape.experts).filter(|&e| initial[range.start + e]);
        by_initial += held.map(|e| f64::from(usage[range.start + e])).sum::<f64>();
    }
    (by_prompt, oracle, by_initial)
}

#[cfg(test)]
mod tests {
    use super::cold_start;

    #[test]
    fn the_seed_is_for_a_prompt_that_reads_at_least_what_it_reuses() {
        // nothing reused: a fresh process, a compacted conversation
        assert!(cold_start(231_953, 0));
        // only the shared system prompt reused
        assert!(cold_start(11_000, 2048));
        assert!(cold_start(4096, 2048));
        // a tool result appended to a long conversation
        assert!(!cold_start(11_446, 10_987));
        assert!(!cold_start(4096, 2049));
        // a repeated request reads nothing
        assert!(!cold_start(13_242, 13_238));
    }
}
