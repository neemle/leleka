//! Moved out of the parent module by STRA-338: impl OriginalServeStack (5).

#[allow(unused_imports)]
use super::*;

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
        cancel: &mut dyn FnMut() -> bool,
    ) -> std::result::Result<(), SpecError> {
        self.residency.begin_request();
        self.seed_report = None;
        if let Some(cache) = self.expert_cache.as_mut() {
            let _p = profile::span("prefill.wait_swaps");
            cache
                .wait_swaps()
                .map_err(|e| SpecError::Forward(super::super::super::original_serve_verifier::driver_error(&e)))?;
        }
        // LELEKA_ORIGINAL_SERVE_SEED: the MoE stage adds its host-known route counts per (layer, expert)
        let seeding = self.config.expert_tier.seed_swaps > 0 && self.expert_cache.is_some();
        if seeding {
            self.moe.capture_prompt_routing(true, self.config.expert_tier.seed_decay);
        }
        let p = profile::span("prefill.read");
        let read = self.prefill_actions(request, resume, cancel);
        drop(p);
        let _p = profile::span("prefill.refill");
        // a failed or cancelled read still refills at once (generate.cpp `refill`); a good one overlaps the copies with the
        // decode phase's host-side assembly
        // (the prompt-routing seed needs the lent slots refilled first, so it turns the deferral off for its requests)
        let defer = read.is_ok()
            && !seeding
            && original_serve_residency::refill_defer_enabled()
            && self.loan.is_some()
            && self.expert_cache.is_some();
        let refilled = match (self.loan, self.expert_cache.as_mut()) {
            (Some(_), Some(cache)) if !defer => {
                original_serve_residency::refill_lent(self.binding, &self.moe, cache, &mut self.residency.spans, false)
                    .map(|_| ())
            }
            _ => Ok(()),
        };
        let routing = if seeding { self.moe.take_prompt_routing() } else { None };
        let seeded = match (&read, &refilled, routing) {
            (Ok(()), Ok(()), Some(counts)) if !defer => {
                let _p = profile::span("prefill.seed");
                self.seed_residency(&counts)
            }
            _ => Ok(()),
        };
        self.refill_due = defer;
        match (read, refilled, seeded) {
            (Ok(()), Err(error), _) | (Ok(()), Ok(()), Err(error)) => {
                self.mark_broken(error);
                Err(SpecError::Forward(error))
            }
            (read, _, _) => read,
        }
    }

    /// Put the prompt's own routing into the tier's placement before the first window (see `original_serve_seed`).
    pub(in super::super) fn seed_residency(&mut self, counts: &[f32]) -> Result<()> {
        let tier = &self.config.expert_tier;
        let (max, keep, usage) = (tier.seed_swaps, tier.seed_keep, tier.seed_usage);
        let Some(cache) = self.expert_cache.as_mut() else { return Ok(()) };
        let started = self.config.clock.now();
        let max_rows = tier.seed_max_rows;
        if max_rows > 0 {
            let rows = original_serve_seed::summarize(counts, &[]).rows;
            if rows > max_rows as u64 {
                if crate::settings::process().diagnostics.seed_trace {
                    eprintln!("DBG seed: skipped, the prompt routed {rows} rows (cap {max_rows})");
                }
                return Ok(());
            }
        }
        let swaps = original_serve_seed::plan(counts, cache, max, keep);
        let planned = self.config.clock.since(started);
        let mut report = original_serve_seed::summarize(counts, &swaps);
        original_serve_seed::queue_swaps(
            self.binding,
            &self.moe,
            cache,
            &mut self.pool,
            &mut self.residency.spans,
            &swaps,
        )?;
        report.plan_ms = planned.as_secs_f64() * 1e3;
        report.queue_ms = (self.config.clock.since(started) - planned).as_secs_f64() * 1e3;
        self.residency.add_usage(counts, usage);
        if crate::settings::process().diagnostics.seed_trace {
            eprintln!(
                "DBG seed: prompt rows {} routed -> {} swaps (gain {:.0}, most in one layer {}), plan {:.2} ms, queue {:.2} ms",
                report.rows, report.planned, report.gain, report.max_layer_swaps, report.plan_ms, report.queue_ms
            );
        }
        self.seed_report = Some(report);
        if crate::settings::process().diagnostics.seed_trace {
            self.seed_counts = Some(counts.to_vec());
        }
        Ok(())
    }

    /// `LELEKA_SEED_TRACE`: how much of the request's decode routing (the adaptive counts, so for a static arm) the resident
    /// set covers: the starting profile's set, the prompt's top experts (what the seed installs, per layer slot counts of the
    /// profile) and the best any static set could do (the decode's own top experts).
    pub(in super::super) fn seed_coverage_trace(&mut self) {
        let Some(prompt) = self.seed_counts.take() else { return };
        let usage = self.residency.usage();
        if usage.len() != prompt.len() || self.config.expert_tier.adapt_every != 0 {
            return;
        }
        let mut slots = [0usize; 48];
        let mut initial = vec![false; 48 * 512];
        for &(layer, expert) in self.initial_owners.iter().flatten() {
            slots[layer] += 1;
            initial[layer * 512 + expert] = true;
        }
        let total: f64 = usage.iter().map(|&u| f64::from(u)).sum();
        if total <= 0.0 {
            return;
        }
        let (mut by_prompt, mut oracle, mut by_initial) = (0f64, 0f64, 0f64);
        for layer in 0..48 {
            let range = layer * 512..(layer + 1) * 512;
            let mut order: Vec<usize> = (0..512).collect();
            order.sort_by(|&a, &b| prompt[range.start + b].total_cmp(&prompt[range.start + a]));
            by_prompt += order.iter().take(slots[layer]).map(|&e| f64::from(usage[range.start + e])).sum::<f64>();
            let mut best: Vec<f32> = usage[range.clone()].to_vec();
            best.sort_by(|a, b| b.total_cmp(a));
            oracle += best.iter().take(slots[layer]).map(|&u| f64::from(u)).sum::<f64>();
            by_initial +=
                (0..512).filter(|&e| initial[range.start + e]).map(|e| f64::from(usage[range.start + e])).sum::<f64>();
        }
        // Opt-in: `seed_counts` is only recorded under LELEKA_SEED_TRACE, so this returns early (and prints nothing) otherwise.
        eprintln!(
            "DBG seed-coverage: decode entries {total:.0}; covered by the starting set {:.1}%, the prompt's top experts {:.1}%, the decode's own top experts {:.1}% (oracle)",
            100.0 * by_initial / total,
            100.0 * by_prompt / total,
            100.0 * oracle / total
        );
    }

    pub(in super::super) fn prefill_actions(
        &mut self,
        request: &ServeRequest,
        resume: usize,
        cancel: &mut dyn FnMut() -> bool,
    ) -> std::result::Result<(), SpecError> {
        let binding: &ModelBinding = self.binding;
        let n = request.prompt.len();
        crate::bringup_trace!("DBG[{:.0}s] prefill_phase start n={n} resume={resume}", dbg_el());
        // generate.cpp: mtp.set_prompt_len(n) before the prompt is read; the draft cap and the request's
        // sampling parameters configure the actor for the whole request.
        let mtp_setup_span = profile::span("prefill.mtp_setup");
        self.executor.set_mtp_prompt_len(binding, n as i64)?;
        self.executor
            .set_mtp_max_drafts(binding, i32::try_from(self.settings.max_drafts()).map_err(|_| Error::Overflow)?)?;
        self.executor.set_mtp_draft_sampling(binding, &request.params)?;
        drop(mtp_setup_span);
        if n < 2 {
            return Ok(());
        }
        let setup_span = profile::span("prefill.setup");
        let tokens: Vec<u32> = request.prompt.iter().map(|&t| t as u32).collect();
        let source = OriginalPromptInput::from_tokenized(binding, &tokens)?;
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
        let (options, reread_to) = match (&self.prefix, &self.conversation) {
            // the prefix cache reads on its grid and has no turn/root cuts: every checkpoint is a pure function of its tokens
            // (a request that resumes between two grid points, from a request-end checkpoint, reads its suffix in as few chunks as the
            // capacity allows: its states are not grid-canonical anyway)
            (Some(prefix), _) => (
                PromptOptions {
                    grid: if resume % prefix.block_tokens() == 0 { prefix.block_tokens() } else { 0 },
                    ..options
                },
                None,
            ),
            (None, Some(conversation)) => (conversation.config().plan_options(options), conversation.reread_to()),
            (None, None) => (options, None),
        };
        let capacity = self.config.capacity;
        let plan = PromptPlan::new_in_context(
            crate::qwen_forward::contract::serving_cells(),
            &tokens,
            resume,
            reread_to,
            None,
            options,
            capacity,
        )
        .map_err(|e| {
            crate::bringup_trace!("DBG[{:.0}s] PromptPlan::new err {e:?} (n={n} capacity={capacity})", dbg_el());
            plan_error(e)
        })?;
        crate::bringup_trace!("DBG[{:.0}s] prompt plan ok", dbg_el());
        drop(setup_span);
        for action in plan {
            crate::bringup_trace!(
                "DBG[{:.0}s] prompt action path={:?} first={} count={}",
                dbg_el(),
                action.path,
                action.first,
                action.count
            );
            if action.path == PromptPath::FinalSeed {
                // the last prompt token is the first verify input of the decode phase
                break;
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
            self.prefill_chunk(&source, action.count, cancel)?;
            self.after_prompt_action(&request.prompt, &action);
            self.prefix_after_chunk(&request.prompt, action.first + action.count);
        }
        if self.session.target_origin()?.next_position() != (n as u64 - 1) {
            return Err(Error::IdentityMismatch.into());
        }
        self.prefix_after_prefill(&request.prompt);
        Ok(())
    }
}
