//! Start of a request for OriginalSpecController: construction and host byte accounting, `begin_request` (precharge
//! of all append capacity, reset of the suffix state per request), read-only views, round stats and `abort`. Window
//! policy and the adaptive cadence survive across requests; the prompt history does not.

use super::{
    AdaptivePolicy, DraftBatch, DraftPolicy, Error, MAX_T, OriginalSpecController, OriginalSpecEngine, PrefixMemo, Rc,
    Request, Result, SpecConfig, SpecError, SpecStats, SuffixDrafter,
};

impl OriginalSpecController {
    /// Conservative preallocation ledger for Root before construction. Actual
    /// allocator capacities are checked by host_bytes() before publication.
    #[cfg(test)]
    pub(crate) fn planned_host_bytes(
        config: &SpecConfig,
        prompt_len: usize,
        max_new: usize,
        eos_count: usize,
    ) -> Result<usize> {
        if prompt_len == 0 || prompt_len > config.max_context as usize {
            return Err(Error::InvalidDimension);
        }
        let h = (config.max_context as usize).checked_add(4096).ok_or(Error::Overflow)?;
        let table = h.checked_mul(2).and_then(usize::checked_next_power_of_two).ok_or(Error::Overflow)?;
        let history = prompt_len
            .checked_add(max_new)
            .and_then(|n| n.checked_add(config.max_t))
            .ok_or(Error::Overflow)?
            .min(config.max_context as usize + MAX_T);
        table
            .checked_mul(32)
            .and_then(|n| n.checked_add(h.checked_mul(4)?))
            .and_then(|n| n.checked_add(history.checked_mul(4)?))
            .and_then(|n| n.checked_add(eos_count.checked_mul(4)?))
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>() + 256))
            .ok_or(Error::Overflow)
    }
    pub(crate) fn new(config: SpecConfig) -> Result<Self> {
        let cap = (config.max_context as usize).checked_add(4096).ok_or(Error::Overflow)?;
        let suffix =
            SuffixDrafter::new(config.suffix_min_match.max(1), 64, cap)?.with_sparse_reset(config.suffix_sparse_reset);
        let policy = DraftPolicy::new(config.max_t, 0.03)?;
        let adaptive = config.adaptive.map(AdaptivePolicy::new);
        Ok(Self {
            config,
            policy,
            suffix,
            request: None,
            rounds: 0,
            failed: false,
            owner: Rc::new(()),
            final_draft: false,
            adaptive,
            plan: None,
            stats: SpecStats::default(),
            chain_clamped: false,
            windows_checked: 0,
        })
    }
    /// See `final_draft`; set before `begin_request`.
    pub(crate) fn set_final_draft(&mut self, on: bool) {
        self.final_draft = on;
    }
    /// Policy and adaptive round cadence survive requests, exactly like serve.
    /// Prompt suffix/history is reset for each request, including resumed ones.
    /// Root reads the prompt only through n-2; row n-1 is first verify input.
    pub(crate) fn begin_request(&mut self, prompt: &[i32], max_new: usize, min_p: f32, eos_ids: &[i32]) -> Result<()> {
        self.check_begin(prompt, min_p, eos_ids)?;
        let (consumed, eos) = self.precharge(prompt, max_new, eos_ids)?;
        self.reset_for_request(prompt, min_p)?;
        self.request = Some(Request {
            consumed,
            input: prompt[prompt.len() - 1],
            position: prompt.len() as i64 - 1,
            first_window: true,
            produced: 0,
            max_new,
            min_p,
            eos,
            drafts: DraftBatch::empty(),
            pending_draft: false,
            finished: max_new == 0,
            vetted: PrefixMemo::new(),
        });
        Ok(())
    }
    fn check_begin(&self, prompt: &[i32], min_p: f32, eos_ids: &[i32]) -> Result<()> {
        if self.failed {
            return Err(Error::IdentityMismatch);
        }
        if self.request.as_ref().is_some_and(|r| !r.finished || r.pending_draft) {
            return Err(Error::IdentityMismatch);
        }
        if prompt.is_empty() || prompt.len() > self.config.max_context as usize || !min_p.is_finite() {
            return Err(Error::InvalidDimension);
        }
        let valid = |v: i32| v >= 0 && (v as u32) < self.config.vocabulary;
        if prompt.iter().chain(eos_ids).any(|&v| !valid(v)) {
            return Err(Error::InvalidToken);
        }
        Ok(())
    }
    /// Precharge all append capacity BEFORE actual inference. Original
    /// reserves n+max_new+S; max-context+S also bounds accepted overshoot.
    fn precharge(&self, prompt: &[i32], max_new: usize, eos_ids: &[i32]) -> Result<(Vec<i32>, Vec<i32>)> {
        let cap = prompt
            .len()
            .checked_add(max_new)
            .and_then(|n| n.checked_add(self.config.max_t))
            .ok_or(Error::Overflow)?
            .min((self.config.max_context as usize).checked_add(MAX_T).ok_or(Error::Overflow)?);
        let mut consumed = Vec::new();
        consumed.try_reserve_exact(cap).map_err(|_| Error::InputAllocation)?;
        consumed.extend_from_slice(&prompt[..prompt.len() - 1]);
        let mut eos = Vec::new();
        eos.try_reserve_exact(eos_ids.len()).map_err(|_| Error::InputAllocation)?;
        eos.extend_from_slice(eos_ids);
        Ok((consumed, eos))
    }
    /// Reserve/admit before resetting the previous suffix state.
    fn reset_for_request(&mut self, prompt: &[i32], min_p: f32) -> Result<()> {
        self.suffix.reserve_reset(prompt.len())?;
        self.suffix.reset();
        if self.config.suffix_min_match > 0 {
            self.suffix.append(prompt)?;
        }
        self.plan = None;
        if let Some(pol) = self.adaptive.as_mut() {
            pol.begin_request(min_p);
            self.plan = Some(pol.draft_plan());
        }
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn consumed(&self) -> Result<&[i32]> {
        Ok(&self.request.as_ref().ok_or(Error::IdentityMismatch)?.consumed)
    }
    pub(crate) fn finished(&self) -> bool {
        self.request.as_ref().is_none_or(|r| r.finished)
    }
    #[cfg(test)]
    pub(crate) fn adaptive(&self) -> Option<&AdaptivePolicy> {
        self.adaptive.as_ref()
    }
    /// The round counters since the last call (per request in the serve loop), for every window policy.
    pub(crate) fn take_stats(&mut self) -> SpecStats {
        std::mem::take(&mut self.stats)
    }
    /// Whether the operator asked for the request stats line (`LELEKA_SPEC_STATS`).
    pub(crate) fn stats_traced(&self) -> bool {
        self.config.trace_stats
    }
    pub(crate) fn is_failed(&self) -> bool {
        self.failed
    }

    pub(in super::super) fn abort<E: OriginalSpecEngine>(
        &mut self,
        engine: &mut E,
        target: &E::TargetCheckpoint,
        draft: &E::DraftCheckpoint,
        primary: SpecError,
    ) -> SpecError {
        // Always attempt BOTH. Actual adapters fence poison and retain unknown
        // completion even if the callback primary remains the returned error.
        let target_restore = engine.restore_target(target);
        let draft_restore = engine.restore_draft(draft);
        self.failed |= target_restore.is_err() || draft_restore.is_err();
        // STRA-507: the round's window ran on the device and nothing was committed for it. Left outstanding, the
        // teardown of the device owners closes the verifier by abandoning its graphs, and the bounded drain of that
        // abandon poisons the context: every later CUDA call in the process then refuses, and the worker restarts.
        // Both checkpoints now stand where the request did, so the window is taken back exactly as the NaN guard's
        // retry takes a refused window back between rounds.
        if target_restore.is_ok() && draft_restore.is_ok() {
            if let Err(error) = engine.discard_window() {
                // The window is still in the verifier, so the close that follows is the last resort. It says so.
                eprintln!("leleka-serve abort: the window of the aborted round was not taken back ({error:?})");
            }
        } else {
            // A restore failure is the one driver failure of the cancel path that used to leave no trace at all:
            // the primary error is a cancel, and the CUDA failure behind the restore would be swallowed with it.
            eprintln!(
                "leleka-serve abort: the aborted round was not restored to its checkpoints \
                 (target {target_restore:?}, draft {draft_restore:?})"
            );
        }
        if let Some(r) = self.request.as_mut() {
            r.finished = true;
        }
        primary
    }
}
