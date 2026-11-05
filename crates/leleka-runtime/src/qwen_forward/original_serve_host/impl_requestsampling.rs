//! Moved out of the parent module by STRA-338: impl RequestSampling, fn serial_publish, fn operator_line, impl OriginalServeHost, fn adapt_defer, impl OriginalServeHost.

#[allow(unused_imports)]
use super::*;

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

/// `LELEKA_SERVE_PUBLISH=serial`: the per-layer checkpoint publication (A/B control of the batched one).
pub(super) fn serial_publish() -> bool {
    static SERIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SERIAL.get_or_init(|| std::env::var("LELEKA_SERVE_PUBLISH").is_ok_and(|v| v == "serial"))
}

pub(super) fn operator_line(what: &str, failure: &ServeFailure) {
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

    pub(super) fn position(&self) -> Result<u64> {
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

/// `LELEKA_SERVE_ADAPT_DEFER=off`: plan and queue the adaptive swaps before the commit (the earlier order; the A/B control).
pub(super) fn adapt_defer() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LELEKA_SERVE_ADAPT_DEFER").is_ok_and(|v| v == "off" || v == "0"))
}

impl<'a, 'ctx> OriginalServeHost<'a, 'ctx> {
    /// The MTP actor drafts as many chain steps as it is configured for (`set_max_drafts`); an adaptive round's plan is
    /// applied here (the engine has already bounded it by the request's cap). Equal values cost one comparison.
    pub(super) fn apply_draft_cap(&mut self, max_drafts: usize) -> Result<()> {
        let want = i32::try_from(max_drafts).map_err(|_| Error::Overflow)?;
        let actor = self.executor.mtp_actor(self.binding)?;
        if actor.settings().max_drafts() != want {
            actor.set_max_drafts(want);
        }
        Ok(())
    }
}
