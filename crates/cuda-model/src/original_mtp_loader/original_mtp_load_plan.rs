//! The whole load plan of the original MTP draft: validates a startup capture against the closed profile,
//! then derives the weight bank, K/V plan, mapped staging, bind reserve and coupled layout from it.

use super::{
    CLOSED_MAX_CELLS, CLOSED_WINDOW, CoupledPlan, KvInputs, KvMode, KvPlan, LoaderError, OriginalMtpCapture,
    OriginalMtpLoadPlan, PlanResult, VOCABULARY_LIMIT, WeightBankPlan, coupled_plan, mapped_staging,
    original_mtp_bind_reserve,
};

impl OriginalMtpLoadPlan {
    pub fn new(capture: OriginalMtpCapture, dense_file_bytes: u64) -> PlanResult<Self> {
        Self::check_profile(&capture)?;
        Self::check_session(&capture)?;
        let kv_inputs = Self::kv_inputs(&capture);
        let plan = kv_inputs.plan()?;
        // The retained owner first attempts the window ring over pinned host
        // pages and only then (pin failure) the fully resident state. A plan
        // that starts resident or streamed has no retained counterpart.
        if plan.mode != KvMode::WindowRing {
            return Err(LoaderError::ClosedProfile("draft K/V mode"));
        }
        Ok(Self {
            capture,
            kv_inputs,
            bank: WeightBankPlan::new(dense_file_bytes, capture.n_expert, &capture.shape)?,
            kv: plan,
            staging: mapped_staging(capture.max_t, capture.shape.heads as u64)?,
        })
    }
    fn kv_inputs(capture: &OriginalMtpCapture) -> KvInputs {
        let kv = capture.kv;
        KvInputs {
            max_cells: capture.max_cells,
            max_t: capture.max_t,
            requested_window: capture.window,
            resident_cells: kv.resident_cells,
            ring_off: kv.ring_off,
            main_off: kv.main_off,
            heads: capture.shape.heads as u64,
            kv_heads: capture.shape.kv_heads as u64,
            head_dim: capture.shape.head_dim as u64,
            index_dim: capture.shape.index_dim as u64,
            int8: kv.int8,
            hybrid: kv.hybrid,
            q4: kv.q4,
            int8_rotated: kv.int8_rotated,
        }
    }
    fn check_profile(capture: &OriginalMtpCapture) -> PlanResult<()> {
        if capture.max_t < 1 || capture.max_t > 8 {
            return Err(LoaderError::MaxTOutOfRange);
        }
        if capture.device < 0 {
            return Err(LoaderError::ClosedProfile("device ordinal"));
        }
        if capture.n_expert != capture.shape.experts as u64 {
            return Err(LoaderError::ClosedProfile("expert count"));
        }
        if capture.top_k != capture.shape.experts_used as u64 {
            return Err(LoaderError::ClosedProfile("routed expert count"));
        }
        Ok(())
    }
    fn check_session(capture: &OriginalMtpCapture) -> PlanResult<()> {
        // the draft session is sized from the serving context: any whole-page count past the draft window up to the
        // trained cells (a smaller launch context shrinks it). A session inside the window keeps its K/V resident and
        // one past the trained cells is scaled; neither has a retained owner.
        let window = CLOSED_WINDOW as u64;
        if capture.max_cells <= window || capture.max_cells > CLOSED_MAX_CELLS || !capture.max_cells.is_multiple_of(4) {
            return Err(LoaderError::ClosedProfile("session cell capacity"));
        }
        if capture.window != CLOSED_WINDOW {
            return Err(LoaderError::ClosedProfile("draft attention window"));
        }
        if capture.vocabulary == 0 || capture.vocabulary > VOCABULARY_LIMIT {
            return Err(LoaderError::ClosedProfile("vocabulary"));
        }
        let kv = capture.kv;
        // The retained draft state is the INT8 owner; whole-Q4 or F16 draft
        // KV have no retained representation.
        if kv.q4 || !(kv.int8 || kv.hybrid) {
            return Err(LoaderError::ClosedProfile("draft K/V format"));
        }
        Ok(())
    }
    pub fn capture(&self) -> &OriginalMtpCapture {
        &self.capture
    }
    pub fn weight_bank(&self) -> &WeightBankPlan {
        &self.bank
    }
    pub fn kv(&self) -> &KvPlan {
        &self.kv
    }
    pub fn staging(&self) -> &[u64; 6] {
        &self.staging
    }
    /// The effective window `first_needed()` uses (`window_` of mtp.cpp:222).
    pub fn effective_window(&self) -> i64 {
        self.kv.effective_window as i64
    }
    /// `bind_bytes` with the capture's `max_t`/vocabulary/coupled preference.
    /// Neither the logits nor a subset are owned before bind, so this is the
    /// literal upper estimate the startup reserve subtracts.
    pub fn bind_reserve(&self, observed_subset_file_bytes: Option<u64>, head_row_bytes: u64) -> PlanResult<u64> {
        original_mtp_bind_reserve(&self.capture, observed_subset_file_bytes, head_row_bytes)
    }
    /// Whether the retained full-forward layout must be built with the coupled
    /// resources: `setup_coupled` reaches device allocation for this subset
    /// width (a too-wide vocabulary is the argmax fallback, not coupled).
    pub fn coupled_layout(&self, subset_vocabulary: Option<u64>) -> PlanResult<bool> {
        Ok(matches!(self.coupled(subset_vocabulary)?, CoupledPlan::Allocate { .. }))
    }
    /// `setup_coupled` plan for the real subset width (None = whole vocabulary).
    pub fn coupled(&self, subset_vocabulary: Option<u64>) -> PlanResult<CoupledPlan> {
        coupled_plan(self.capture.coupled_requested, self.capture.max_t, self.capture.vocabulary, subset_vocabulary)
    }
    /// Admit the retained ring's ACTUAL mode: the window ring is the planned
    /// path; a fully resident ring is the Original retry (`ring = -1`) after a
    /// mapped-host failure, and its plan is returned instead.
    pub fn admit_ring(&self, fully_resident: bool) -> PlanResult<KvPlan> {
        if fully_resident { self.kv_inputs.fully_resident_retry() } else { Ok(self.kv) }
    }
}
