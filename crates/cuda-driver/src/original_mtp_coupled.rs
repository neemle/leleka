//! Unregistered Original coupled-drafter host-policy port.
//!
//! Source coverage: core/mtp.cpp setup_coupled/set_draft_sampling/set_draft_history
//! (326–378), core/coupled_draft.hpp, kernels/sampler.hpp::penalty_rows and
//! cuda/sampler.cu::coupled_draft_scratch_bytes/coupled_stage_kernel.
//! mtp.cpp SHA25671d8a93f6edc18916a5df9954cba372833f3cfd4efd952e2aedaed089a8d3fb4.
//! Original loader resource formulas and captured kernel implementation remain
//! owned by original_mtp_loader / frozen full-forward; they are not recopied here.
//!
//! This file owns only ordinary host request/history policy. Its arrays are NOT
//! mapped CUDA owners, and its output is NOT a device-ready/finite/source receipt.
//! setup_device() explicitly refuses: missing dependencies are actual dedicated
//! params/ring/scratch/inverse buffers, two mapped host owners, their capture-stream
//! association, confirmed device setup drain and retained teardown resources.
//! No caller bool can set coupled_ok; no fake mapped pointer or completion exists.
//! Root must implement that closed actual owner before this module is selected.
//!
//! Original setup ordering: allocate params→ring→scratch→mapped params→mapped
//! history; initialize device ring and host history to -1; optional subset D2H,
//! first-occurrence inverse map, inverse allocation/H2D; device synchronize;
//! only then coupled_ok=true. A zero split scratch is successful argmax fallback,
//! not coupled-ready. Constructor error retains every already allocated owner
//! until real drain/teardown; unknown completion retains DMA/ABI/device/mapped
//! owners and driver, preserving primary transport error. Never free before drain.
//! Original destructor: stream sync; graph retirement; params/ring/inverse/scratch;
//! mapped params/history; stream destruction. This module performs none of those
//! operations and owns no corresponding CUDA resources.

use crate::original_sampler::SamplerParams;

pub(crate) const HISTORY_CAPACITY: usize = 4096;
pub(crate) const MAX_DRAFT_ROWS: usize = 8;
pub(crate) const MAX_COUPLED_VOCABULARY: usize = 262_144;
pub(crate) const SETUP_ALLOCATION_ERROR: &str =
    "mtp: the coupled draft sampler's buffers do not fit";
pub(crate) const SETUP_TOKEN_MAP_ERROR: &str =
    "mtp: the coupled draft sampler's token map does not fit";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CoupledError {
    InvalidGeometry,
    Overflow,
    HostAllocation,
    MissingDeviceOwner,
}
type PolicyResult<T> = std::result::Result<T, CoupledError>;

/// Preference only: original's once-read STRATA_SPEC_COUPLED value is enabled
/// for any nonempty C-string other than exactly "0". The explicit CLI setter
/// overrides that preference. Neither path certifies loaded device resources.
pub(crate) struct CoupledPreference { enabled: bool }
impl CoupledPreference {
    pub fn from_observed_env(value: Option<&[u8]>) -> Self {
        let enabled = value.is_some_and(|bytes| {
            let end = bytes.iter().position(|v| *v == 0).unwrap_or(bytes.len());
            let value = &bytes[..end];
            !value.is_empty() && value != b"0"
        });
        Self { enabled }
    }
    pub fn set(&mut self, enabled: bool) { self.enabled = enabled; }
    pub fn enabled(&self) -> bool { self.enabled }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SetupDisposition {
    Disabled,
    /// Literal setup_coupled returns true, but coupled_ok remains false.
    ArgmaxFallback,
    NeedsActualDeviceSetup,
}
/// Eligibility only; selected subset width is used when a real subset exists.
/// This does not allocate or duplicate loader resource accounting.
pub(crate) fn setup_disposition(preference: &CoupledPreference,
    vocabulary: usize, subset: Option<usize>) -> SetupDisposition {
    if !preference.enabled() { return SetupDisposition::Disabled; }
    let width = subset.unwrap_or(vocabulary);
    if width == 0 || width > MAX_COUPLED_VOCABULARY {
        SetupDisposition::ArgmaxFallback
    } else { SetupDisposition::NeedsActualDeviceSetup }
}

/// Literal valid-domain arithmetic; checked signed overflow is a Rust boundary
/// refusal, not a new wraparound position. No window/source authority is minted.
pub(crate) fn draft_cell(position: i64, accepted: i32, step: i32) -> PolicyResult<i64> {
    position.checked_add(i64::from(accepted))
        .and_then(|v| v.checked_add(i64::from(step)))
        .ok_or(CoupledError::Overflow)
}
/// Counter is cell+1, NOT the staged params.counter. This includes first-draft
/// cell p-1. The CUDA kernel reads actual step_rec[0] on every graph replay.
pub(crate) fn draft_counter(cell: i64) -> PolicyResult<u64> {
    Ok(cell.checked_add(1).ok_or(CoupledError::Overflow)? as u64)
}
/// Literal coupled_merge_kernel local copy. Seed/chain remain the actual request
/// values; only the counter comes from its real step-record cell. No CPU Philox
/// draw or substitute sample is produced here; the existing GPU kernel owns it.
pub(crate) fn params_at_cell(params: &SamplerParams, cell: i64) -> PolicyResult<SamplerParams> {
    let mut copy = *params;
    copy.counter = draft_counter(cell)?;
    Ok(copy)
}
pub(crate) fn history_length(penalty_last_n: i32) -> usize {
    if penalty_last_n <= 0 { 0 }
    else { (penalty_last_n as usize).min(HISTORY_CAPACITY) }
}
pub(crate) fn history_start(step: usize, history_len: usize) -> PolicyResult<usize> {
    if step >= MAX_DRAFT_ROWS || history_len > HISTORY_CAPACITY {
        return Err(CoupledError::InvalidGeometry);
    }
    // Source coupled_hist_start(cap,j,h)=cap+j-h.
    Ok(HISTORY_CAPACITY + step - history_len)
}

/// Original host penalty_rows(tail,window=[next],T=1,h). Preserve token IDs
/// verbatim, including invalid/-1 IDs: sampler penalties ignore them later.
/// The most recent ID is LAST; unused slots are -1 at the front.
pub(crate) fn history_base(tail: &[i32], next: i32, output: &mut [i32]) -> PolicyResult<()> {
    if output.len() > HISTORY_CAPACITY { return Err(CoupledError::InvalidGeometry); }
    if output.is_empty() { return Ok(()); }
    let available = tail.len().checked_add(1).ok_or(CoupledError::Overflow)?;
    let take = output.len().min(available);
    let prefix = output.len() - take;
    output[..prefix].fill(-1);
    let first = available - take;
    for (j, slot) in output[prefix..].iter_mut().enumerate() {
        let index = first + j;
        *slot = if index < tail.len() { tail[index] } else { next };
    }
    Ok(())
}

/// Source subset inverse map: ignore out-of-range IDs and preserve the FIRST
/// subset index for duplicates. This is host data, never a descriptor certificate.
/// Caller must obtain subset_ids from the original actual dvocab D2H dependency.
pub(crate) fn subset_inverse(vocabulary: usize, subset_ids: &[i32]) -> PolicyResult<Vec<i32>> {
    if vocabulary > i32::MAX as usize || subset_ids.len() > i32::MAX as usize {
        return Err(CoupledError::InvalidGeometry);
    }
    let mut inverse = Vec::new();
    inverse.try_reserve_exact(vocabulary).map_err(|_| CoupledError::HostAllocation)?;
    inverse.resize(vocabulary, -1);
    for (index, id) in subset_ids.iter().copied().enumerate() {
        if id >= 0 && let Some(slot) = inverse.get_mut(id as usize) && *slot < 0 {
            *slot = index as i32;
        }
    }
    Ok(inverse)
}

/// The request policy deliberately does NOT use SamplerParams::for_request or
/// validate: Original set_draft_sampling performs no extra clamp/finite checks.
/// In particular NaN temperature fails >0, while inactive params/history remain
/// untouched. Request parsing and actual sampler math retain their own policies.
pub(crate) struct CoupledDraftHost {
    coupled_ok: bool,
    active: bool,
    params: Option<SamplerParams>,
    history: [i32; HISTORY_CAPACITY],
}
impl CoupledDraftHost {
    pub fn unselected() -> Self {
        Self { coupled_ok: false, active: false, params: None,
            // Plain host storage. Actual mapped owner is zeroed by mapped()
            // then set to -1 by successful original setup; no such setup here.
            history: [0; HISTORY_CAPACITY] }
    }
    /// Missing real owner/drain prevents readiness. There is deliberately no
    /// setter taking a readiness bool, raw addresses or caller completion.
    pub fn setup_device(&mut self) -> PolicyResult<()> {
        Err(CoupledError::MissingDeviceOwner)
    }
    pub fn set_draft_sampling(&mut self, params: &SamplerParams) {
        self.active = self.coupled_ok && !params.greedy && params.temperature > 0.0;
        if !self.active { return; }
        self.params = Some(*params);
        self.history.fill(-1);
    }
    pub fn set_draft_history(&mut self, tail: &[i32], next: i32) -> PolicyResult<()> {
        if !self.active { return Ok(()); }
        let params = self.params.as_ref().ok_or(CoupledError::MissingDeviceOwner)?;
        let h = history_length(params.penalty_last_n);
        history_base(tail, next, &mut self.history[HISTORY_CAPACITY - h..])
    }
    pub fn is_active(&self) -> bool { self.active }
    /// No public mutable storage: when actually integrated, host updates must
    /// occur only after the previous real captured round has synchronized.
    pub fn staged_host_values(&self) -> Option<(&SamplerParams, &[i32; HISTORY_CAPACITY])> {
        if !self.active { return None; }
        self.params.as_ref().map(|params| (params, &self.history))
    }
    pub fn close(&mut self) {
        // Host policy reset only. No CUDA free/unregister/graph retirement claim.
        self.active = false;
        self.coupled_ok = false;
        self.params = None;
    }
}
impl Drop for CoupledDraftHost {
    fn drop(&mut self) { self.close(); }
}
