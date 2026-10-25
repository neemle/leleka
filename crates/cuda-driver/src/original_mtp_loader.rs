//! Load-time port of Original `core/mtp.cpp:80-415` (`MtpDrafter::load`/`bind`).
//!
//! This file is the pure half: checked resource plans, the captured
//! geometry/session/device inputs of `load` (`OriginalMtpCapture`), and the
//! admission of the retained ring against the Original KV-mode plan. It reads
//! no file and touches no CUDA object. Its callers are
//! `original_mtp_rt` (RT directory bytes), `original_mtp_bank` (device banks and
//! the nine-name check), `original_mtp_draft_head` (optional `draft_vocab.bin`
//! head gather) and the runtime assembly that binds those to the genuine
//! `mtp_original_full_*` / session owners.
//!
//! Original dense.bin is a whole-file fread after 64-bit seek/tell. Only
//! experts.bin uses the 64 MiB initialized chunk, then synchronous H2D per chunk;
//! this is not a 64 MiB libc stream-buffer/setvbuf policy.
//!
//! The Rust owners are closed to the shipped profile (256K cells, fixed 32768
//! window, INT8 ring, 512 experts); `OriginalMtpLoadPlan::new` refuses any
//! capture outside it instead of silently planning something the retained
//! owners cannot represent.
//!
//! Trace: imported mtp.cpp SHA256
//! 71d8a93f6edc18916a5df9954cba372833f3cfd4efd952e2aedaed089a8d3fb4;
//! layer.cpp 9f4b15c92a0794872e0c2f86b4b822d4e88707d4c6e0e87dacb1ca9c1010cc5b;
//! sampler.cu 035497c8880a7951641fd9274b42306852fcbcff09fadb40294c9cd6ddfb8b4c.
//! Imported source is not labelled byte-equal to historical attested live code.

pub(crate) const EXPERT_READ_BYTES: u64 = 64 << 20;
pub(crate) const EXPERT_BLOB_BYTES: u64 = 1_382_400;
pub(crate) const COUPLED_HISTORY: u64 = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoaderError {
    Geometry,
    Overflow,
    /// `load` step 1: `max_t < 1 || max_t > kVerifyMaxT`.
    MaxTOutOfRange,
    /// A capture value the closed retained owners cannot represent.
    ClosedProfile(&'static str),
    /// The retained ring's actual mode contradicts the Original KV plan.
    RingMode,
}
impl LoaderError {
    pub fn message(self) -> String {
        match self {
            Self::MaxTOutOfRange => "mtp: max_t out of range".into(),
            Self::Geometry => "mtp: invalid geometry".into(),
            Self::Overflow => "mtp: resource size overflow".into(),
            Self::ClosedProfile(what) => format!("mtp: unsupported {what} for the retained Original owners"),
            Self::RingMode => "mtp: the draft K/V ring does not match the planned KV mode".into(),
        }
    }
}
type PlanResult<T> = std::result::Result<T, LoaderError>;

fn add(a: u64, b: u64) -> PlanResult<u64> {
    a.checked_add(b).ok_or(LoaderError::Overflow)
}
fn mul(a: u64, b: u64) -> PlanResult<u64> {
    a.checked_mul(b).ok_or(LoaderError::Overflow)
}
fn ceil(n: u64, d: u64) -> PlanResult<u64> {
    if d == 0 { return Err(LoaderError::Geometry); }
    Ok(add(n, d - 1)? / d)
}
fn aligned(n: u64, alignment: u64) -> PlanResult<u64> {
    mul(ceil(n, alignment)?, alignment)
}

/// The Original `load`/`bind` actions in source order. Performed by:
/// 1-3 `Context::original_mtp_rt_bank`; 4 its final nine-name check; 5-8 the
/// retained `original_mtp_shared_layout_with_ring` (state, mapped staging,
/// scratch arena, ring mode fallback); 9 its capture stream; 10
/// `Context::original_mtp_draft_head`; 11 the coupled layout +
/// `OriginalMtpActor::adopt`. The list is the audit order, not an executor.
pub(crate) const LOAD_ORDER: &[&str] = &[
    "capture actual current CUDA device/session geometry",
    "dense.txt parse; whole dense.bin read; dense allocation and H2D",
    "experts.bin open; whole device bank allocation; 64MiB read/H2D loop",
    "required nine q8_0 names checked after both banks",
    "temporarily force with-key/nonhybrid draft KV; hybrid becomes INT8",
    "state allocation/init; mapped-host failure may retry fully resident",
    "restore global INT8/hybrid settings; state zero; device synchronize",
    "six separate zeroed mapped staging owners; one aligned scratch arena",
    "identity IDs H2D; nonblocking capture stream creation",
    "bind actual native head; optional subset gather and synchronize",
    "optional coupled resources, inverse map, synchronize, then coupled_ok",
];

/// Destructor order from mtp.cpp:102–128. Unknown-completion retention must be
/// supplied by the Rust driver, rather than pretending a failed drain is done.
pub(crate) const RELEASE_ORDER: &[&str] = &[
    "capture stream synchronize", "prefill graph executables", "prefill device arena",
    "round/step and coupled graph executables", "coupled params/ring/inverse/scratch",
    "coupled mapped params/history", "capture stream", "dense", "experts",
    "KV state arena", "scratch arena", "head logits/subset head/subset IDs",
    "six mapped token/step/position/row/output/probability owners",
];

/// The scalar/full-forward donor already owns role extents and GPU arithmetic.
/// This ledger covers loader bank bytes, not copies of those retained owners.
#[derive(Debug, Clone, Copy)]
pub struct WeightBankPlan {
    pub dense_file_bytes: u64,
    pub expert_device_bytes: u64,
    pub device_bytes: u64,
    pub dense_host_peak: u64,
    pub expert_host_peak: u64,
}
impl WeightBankPlan {
    pub fn new(dense_file_bytes: u64, actual_experts: u64) -> PlanResult<Self> {
        let expert_device_bytes = mul(actual_experts, EXPERT_BLOB_BYTES)?;
        Ok(Self {
            dense_file_bytes, expert_device_bytes,
            device_bytes: add(dense_file_bytes, expert_device_bytes)?,
            dense_host_peak: dense_file_bytes,
            // Original creates the full chunk even when the last read is short.
            expert_host_peak: EXPERT_READ_BYTES,
        })
    }
    pub fn expert_reads(&self) -> ExpertReads {
        ExpertReads { offset: 0, end: self.expert_device_bytes }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct ReadRange { pub offset: u64, pub bytes: u64 }
pub struct ExpertReads { offset: u64, end: u64 }
impl Iterator for ExpertReads {
    type Item = ReadRange;
    fn next(&mut self) -> Option<ReadRange> {
        if self.offset == self.end { return None; }
        let bytes = EXPERT_READ_BYTES.min(self.end - self.offset);
        let range = ReadRange { offset: self.offset, bytes };
        self.offset += bytes;
        Some(range)
    }
}
pub(crate) const REQUIRED_Q8_NAMES: &[&str] = &[
    "fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight",
    "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
    "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
];

/// Values must come from actual ModelGeometry/current primary QSA state and the
/// already selected Original startup settings; this plan does not read env vars.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KvInputs {
    pub max_cells: u64, pub max_t: u64, pub requested_window: i64,
    pub resident_cells: u64, pub ring_off: bool, pub main_off: bool,
    pub heads: u64, pub kv_heads: u64, pub head_dim: u64, pub index_dim: u64,
    pub int8: bool, pub hybrid: bool, pub q4: bool, pub int8_rotated: bool,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvMode { Resident, Streamed, WindowRing }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvFormat { F16, Int8 { rotated: bool }, Q4 }
#[derive(Debug, Clone, Copy)]
pub struct KvPlan {
    pub mode: KvMode, pub format: KvFormat,
    pub pages: u64, pub slots: u64, pub pooled_rows: u64,
    pub effective_window: u64, pub attention_capacity: u64,
    pub attention_scratch_floats: u64,
    pub state_device_allocation: u64,
    pub authoritative_host_allocation: u64,
    pub state_mapped_step_bytes: u64, pub state_mapped_position_bytes: u64,
}
impl KvInputs {
    pub fn plan(self) -> PlanResult<KvPlan> { self.plan_mode(false) }
    /// Only an ACTUAL failed mapped state-init, with nonzero original kv_mode,
    /// authorizes the caller to free/reset the state and use this retry plan.
    /// This method itself does not observe such failure or select the fallback.
    pub fn fully_resident_retry(self) -> PlanResult<KvPlan> { self.plan_mode(true) }
    fn plan_mode(self, force_resident: bool) -> PlanResult<KvPlan> {
        if self.max_cells == 0 || !(1..=8).contains(&self.max_t)
            || self.heads == 0 || self.kv_heads == 0 || self.index_dim == 0
            || self.head_dim != 256 || self.heads != mul(self.kv_heads, 12)? {
            return Err(LoaderError::Geometry);
        }
        let pages = ceil(self.max_cells, 4)?;
        let window = if self.requested_window > 0
            && (self.requested_window as u64) < self.max_cells {
            self.requested_window as u64
        } else { 0 };
        let mut mode = KvMode::Resident;
        let mut slots = pages;
        let mut pooled_rows = add(self.max_cells / 4, 2)?;
        if !force_resident && self.resident_cells > 0 {
            if window > 0 && !self.ring_off {
                let ring = add(add(window, mul(4, self.max_t)?)?, 64)?;
                let requested_slots = ceil(ring, 4)?;
                if requested_slots < pages {
                    mode = KvMode::WindowRing;
                    slots = requested_slots;
                    pooled_rows = 2;
                }
            } else if window == 0 && !self.main_off {
                let requested_slots = ceil(self.resident_cells.max(20480), 4)?;
                if requested_slots < pages {
                    mode = KvMode::Streamed;
                    slots = requested_slots;
                }
            }
        }
        // mtp.cpp disables keyless and hybrid for its state. Hybrid input sets
        // INT8 on, but layer.cpp still gives a selected whole Q4 format priority.
        let format = if self.q4 { KvFormat::Q4 }
            else if self.int8 || self.hybrid { KvFormat::Int8 { rotated: self.int8_rotated } }
            else { KvFormat::F16 };
        let bytes_per_cell = match format {
            KvFormat::F16 => mul(mul(self.kv_heads, self.head_dim)?, 4)?,
            KvFormat::Int8 { .. } => add(mul(mul(self.kv_heads, self.head_dim)?, 2)?,
                mul(mul(self.kv_heads, self.head_dim / 64)?, 4)?)?,
            KvFormat::Q4 => mul(mul(self.kv_heads, self.head_dim / 32)?, 36)?,
        };
        let pool = mul(mul(slots, 4)?, bytes_per_cell)?;
        let pool = if format == KvFormat::F16 { pool } else { add(pool, 64)? };
        // Exact qsa_state_bytes(...with_rope=false) upper allocation, not the
        // cursor's smaller actual-used figure. RoPE tables belong to primary.
        let mut device = add(pool, 4 * 16)?;
        device = add(device, mul(pages, 4)?)?;
        if mode == KvMode::Streamed {
            device = add(device, add(add(mul(slots, 20)?, 64)?, 6 * 16)?)?;
        }
        device = add(device, mul(3, mul(self.index_dim, 4)?)?)?;
        device = add(device, mul(self.index_dim, 4)?)?;
        device = add(device, mul(pooled_rows, mul(self.index_dim, 4)?)?)?;
        device = add(device, 16)?;
        device = add(device, 16 + 16)?; // four step ints + attention status/alignment
        device = add(device, mul(self.heads, 4)?)?;
        device = add(aligned(device, 16)?, 256)?;
        let host = if mode == KvMode::Resident { 0 }
            else { add(mul(mul(pages, 4)?, bytes_per_cell)?, 4 * 256)? };
        let cap = aligned(if window > 0 { window } else { self.max_cells }, 64)?;
        let scratch = add(mul(mul(ceil(cap, 64)?, self.heads)?, 258)?, 64)?;
        Ok(KvPlan { mode, format, pages, slots, pooled_rows,
            effective_window: window, attention_capacity: cap,
            attention_scratch_floats: scratch,
            state_device_allocation: device, authoritative_host_allocation: host,
            state_mapped_step_bytes: 20, state_mapped_position_bytes: mul(self.heads, 4)?,
        })
    }
}

/// Six separate Original mapped allocations; no concatenated replacement.
pub(crate) fn mapped_staging(max_t: u64, heads: u64) -> PlanResult<[u64; 6]> {
    if !(1..=8).contains(&max_t) || heads == 0 { return Err(LoaderError::Geometry); }
    Ok([add(mul(max_t, 4)?, 64)?, add(mul(max_t, 32)?, 64)?,
        add(mul(mul(max_t, heads)?, 8)?, 64)?, 64,
        add(mul(max_t, 4)?, 64)?, add(mul(max_t, 4)?, 64)?])
}

#[derive(Debug, Clone, Copy)]
pub enum CoupledPlan {
    Off,
    /// Literal setup_coupled succeeds without enabling it when scratch==0.
    ArgmaxVocabularyTooWide,
    Allocate { params: u64, ring: u64, scratch: u64, inverse_map: u64,
        mapped_params: u64, mapped_history: u64, device_total: u64 },
}
pub(crate) fn coupled_plan(enabled: bool, max_t: u64, vocabulary: u64,
    subset_vocabulary: Option<u64>) -> PlanResult<CoupledPlan> {
    if !(1..=8).contains(&max_t) { return Err(LoaderError::Geometry); }
    if !enabled { return Ok(CoupledPlan::Off); }
    let sampled = subset_vocabulary.unwrap_or(vocabulary);
    if sampled == 0 || ceil(sampled, 4096)? > 64 {
        return Ok(CoupledPlan::ArgmaxVocabularyTooWide);
    }
    let ring = mul(add(COUPLED_HISTORY, max_t)?, 4)?;
    let scratch = mul(ceil(sampled, 4096)?, 64 * 8)?;
    let inverse_map = if subset_vocabulary.is_some() { mul(vocabulary, 4)? } else { 0 };
    Ok(CoupledPlan::Allocate { params: 64, ring, scratch, inverse_map,
        mapped_params: 64, mapped_history: COUPLED_HISTORY * 4,
        device_total: add(add(add(64, ring)?, scratch)?, inverse_map)?,
    })
}

/// Original bind_bytes is an upper estimate, deliberately distinct from actual
/// setup allocation. A valid optional draft_vocab file is >=4B and divisible by4;
/// otherwise Original ignores it. Existing actual owners add zero new charge.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BindInputs {
    pub max_t: u64, pub vocabulary: u64, pub head_row_bytes: u64,
    pub logits_already_owned: bool, pub subset_already_owned: bool,
    pub observed_subset_file_bytes: Option<u64>, pub coupled_enabled: bool,
    pub coupled_params_already_owned: bool,
}
pub(crate) fn bind_bytes(input: BindInputs) -> PlanResult<u64> {
    let BindInputs { max_t, vocabulary, head_row_bytes, logits_already_owned,
        subset_already_owned, observed_subset_file_bytes, coupled_enabled,
        coupled_params_already_owned } = input;
    if !(1..=8).contains(&max_t) { return Err(LoaderError::Geometry); }
    let mut bytes = if logits_already_owned { 0 } else { mul(mul(max_t, vocabulary)?, 4)? };
    if !subset_already_owned && let Some(size) = observed_subset_file_bytes
        && size >= 4 && size % 4 == 0 {
        bytes = add(bytes, add(mul(size / 4, head_row_bytes)?, size)?)?;
    }
    if coupled_enabled && !coupled_params_already_owned {
        bytes = add(bytes, add(add(mul(vocabulary, 4)?,
            mul(add(COUPLED_HISTORY, max_t)?, 4)?)?, 64 * 64 * 8 + 4096)?)?;
    }
    Ok(bytes)
}

/// The shipped profile every retained owner is closed to. The first six equal
/// `OriginalSessionGeometry::original()` (asserted in tests on Linux); the last
/// two equal `MTP_ORIGINAL_MAX_CELLS` / `MTP_ORIGINAL_WINDOW`.
pub(crate) const PROFILE_N_EXPERT: u64 = 512;
pub(crate) const PROFILE_TOP_K: u64 = 10;
pub(crate) const PROFILE_HEADS: u64 = 24;
pub(crate) const PROFILE_KV_HEADS: u64 = 2;
pub(crate) const PROFILE_HEAD_DIM: u64 = 256;
pub(crate) const PROFILE_INDEX_DIM: u64 = 128;
pub(crate) const CLOSED_MAX_CELLS: u64 = 262_144;
pub(crate) const CLOSED_WINDOW: i64 = 32_768;
pub(crate) const VOCABULARY_LIMIT: u64 = 262_144;

/// Original startup globals the draft state reads (`qsa_*` settings), resolved
/// once by the operator adapter, never inferred during load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OriginalMtpKvStartup {
    pub resident_cells: u64,
    pub ring_off: bool,
    pub main_off: bool,
    pub int8: bool,
    pub hybrid: bool,
    pub q4: bool,
    pub int8_rotated: bool,
}

impl OriginalMtpKvStartup {
    /// The shipped retained configuration: INT8 draft K/V (no hybrid, no Q4),
    /// window ring and main streaming enabled, `resident_cells` of resident
    /// budget (`qsa_set_kv_resident`; `qsa_kv_resident_min()` is 20480).
    pub fn ring_int8(resident_cells: u64) -> Self {
        Self {
            resident_cells,
            ring_off: false,
            main_off: false,
            int8: true,
            hybrid: false,
            q4: false,
            int8_rotated: false,
        }
    }
}

/// Everything `MtpDrafter::load`/`bind` capture from `ModelGeometry`,
/// `SessionState`, the current device and the call arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OriginalMtpCapture {
    /// `cudaGetDevice` at load: the drafter lives on this device.
    pub device: i32,
    /// `g.n_expert` and `ss.k`.
    pub n_expert: u64,
    pub top_k: u64,
    /// `ss.qsa_states[ss.qsa_primary()].max_cells`.
    pub max_cells: u64,
    pub max_t: u64,
    /// `load(..., window)`; Original default 32768.
    pub window: i64,
    /// `output.weight` `ne1` (checked at bind).
    pub vocabulary: u64,
    pub kv: OriginalMtpKvStartup,
    /// `coupled_draft_env()` preference.
    pub coupled_requested: bool,
}

/// `MtpDrafter::bind_bytes` for the startup reserve (generate.cpp:2781), before
/// any bank exists. `observed_subset_file_bytes` is the `draft_vocab.bin` size
/// from `original_mtp_draft_vocab_bytes`; `head_row_bytes` the native head's
/// bytes per vocabulary row. Only the captured `max_t`, vocabulary and coupled
/// preference matter here; the rest of the capture is checked by `load`.
pub fn original_mtp_bind_reserve(
    capture: &OriginalMtpCapture,
    observed_subset_file_bytes: Option<u64>,
    head_row_bytes: u64,
) -> PlanResult<u64> {
    if capture.vocabulary == 0 || capture.vocabulary > VOCABULARY_LIMIT {
        return Err(LoaderError::ClosedProfile("vocabulary"));
    }
    bind_bytes(BindInputs {
        max_t: capture.max_t,
        vocabulary: capture.vocabulary,
        head_row_bytes,
        logits_already_owned: false,
        subset_already_owned: false,
        observed_subset_file_bytes,
        coupled_enabled: capture.coupled_requested,
        coupled_params_already_owned: false,
    })
}

/// The planned resources of one load. Immutable; admission against the actual
/// ring and the reserve for `bind` are methods so no caller recomputes them.
#[derive(Debug, Clone, Copy)]
pub struct OriginalMtpLoadPlan {
    capture: OriginalMtpCapture,
    kv_inputs: KvInputs,
    bank: WeightBankPlan,
    kv: KvPlan,
    staging: [u64; 6],
}
impl OriginalMtpLoadPlan {
    pub fn new(capture: OriginalMtpCapture, dense_file_bytes: u64) -> PlanResult<Self> {
        if capture.max_t < 1 || capture.max_t > 8 {
            return Err(LoaderError::MaxTOutOfRange);
        }
        if capture.device < 0 {
            return Err(LoaderError::ClosedProfile("device ordinal"));
        }
        if capture.n_expert != PROFILE_N_EXPERT {
            return Err(LoaderError::ClosedProfile("expert count"));
        }
        if capture.top_k != PROFILE_TOP_K {
            return Err(LoaderError::ClosedProfile("routed expert count"));
        }
        if capture.max_cells != CLOSED_MAX_CELLS {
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
        let kv_inputs = KvInputs {
            max_cells: capture.max_cells,
            max_t: capture.max_t,
            requested_window: capture.window,
            resident_cells: kv.resident_cells,
            ring_off: kv.ring_off,
            main_off: kv.main_off,
            heads: PROFILE_HEADS,
            kv_heads: PROFILE_KV_HEADS,
            head_dim: PROFILE_HEAD_DIM,
            index_dim: PROFILE_INDEX_DIM,
            int8: kv.int8,
            hybrid: kv.hybrid,
            q4: kv.q4,
            int8_rotated: kv.int8_rotated,
        };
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
            bank: WeightBankPlan::new(dense_file_bytes, capture.n_expert)?,
            kv: plan,
            staging: mapped_staging(capture.max_t, PROFILE_HEADS)?,
        })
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

#[cfg(test)]
mod tests {
    use super::*;

    fn kv() -> OriginalMtpKvStartup {
        OriginalMtpKvStartup {
            resident_cells: 20480,
            ring_off: false,
            main_off: false,
            int8: true,
            hybrid: false,
            q4: false,
            int8_rotated: false,
        }
    }
    fn capture() -> OriginalMtpCapture {
        OriginalMtpCapture {
            device: 0,
            n_expert: 512,
            top_k: 10,
            max_cells: 262_144,
            max_t: 4,
            window: 32_768,
            vocabulary: 248_320,
            kv: kv(),
            coupled_requested: false,
        }
    }

    /// `StateLayout::new` of mtp_original_ring_state.rs, restated as numbers.
    fn ring_state_bytes(max_t: u64, resident: bool) -> u64 {
        let slots = if resident { 262_144 / 4 } else { (32_768 + 4 * max_t + 64).div_ceil(4) };
        let pooled = if resident { 262_144 / 4 + 2 } else { 2 };
        let raw = slots * 4224 + 128 + 65_536 * 4 + 1536 + 512 + pooled * 512 + 16 + 32 + 96;
        raw.div_ceil(16) * 16 + 256
    }

    #[test]
    fn plan_accepts_the_shipped_profile_and_matches_the_retained_ring_layout() {
        for max_t in 1..=8 {
            let plan = OriginalMtpLoadPlan::new(OriginalMtpCapture { max_t, ..capture() }, 116_099_072).unwrap();
            let kv = plan.kv();
            assert_eq!(kv.mode, KvMode::WindowRing);
            assert_eq!(kv.format, KvFormat::Int8 { rotated: false });
            assert_eq!(kv.slots, (32_768 + 4 * max_t + 64).div_ceil(4));
            assert_eq!(kv.pooled_rows, 2);
            assert_eq!(kv.effective_window, 32_768);
            assert_eq!(plan.effective_window(), 32_768);
            assert_eq!(kv.state_device_allocation, ring_state_bytes(max_t, false), "T={max_t}");
            assert_eq!(kv.authoritative_host_allocation, kv.pages * 4 * 1056 + 1024);
            assert_eq!(plan.staging()[0], max_t * 4 + 64);
            assert_eq!(plan.weight_bank().device_bytes, 116_099_072 + 707_788_800);
            // the pinned-host retry plan equals the fully resident retained layout
            let retry = plan.admit_ring(true).unwrap();
            assert_eq!(retry.mode, KvMode::Resident);
            assert_eq!(retry.slots, 65_536);
            assert_eq!(retry.state_device_allocation, ring_state_bytes(max_t, true), "T={max_t}");
            assert_eq!(retry.authoritative_host_allocation, 0);
            assert_eq!(plan.admit_ring(false).unwrap().mode, KvMode::WindowRing);
        }
    }

    #[test]
    fn hybrid_selects_int8_and_whole_q4_is_refused_for_the_retained_owner() {
        let hybrid = OriginalMtpKvStartup { int8: false, hybrid: true, int8_rotated: true, ..kv() };
        let plan = OriginalMtpLoadPlan::new(OriginalMtpCapture { kv: hybrid, ..capture() }, 1).unwrap();
        assert_eq!(plan.kv().format, KvFormat::Int8 { rotated: true });
        for refused in [
            OriginalMtpKvStartup { q4: true, ..kv() },
            OriginalMtpKvStartup { int8: false, hybrid: false, ..kv() },
        ] {
            assert_eq!(
                OriginalMtpLoadPlan::new(OriginalMtpCapture { kv: refused, ..capture() }, 1).unwrap_err(),
                LoaderError::ClosedProfile("draft K/V format")
            );
        }
    }

    #[test]
    fn captures_outside_the_closed_profile_are_refused_with_a_reason() {
        let cases: [(OriginalMtpCapture, LoaderError); 12] = [
            (OriginalMtpCapture { max_t: 0, ..capture() }, LoaderError::MaxTOutOfRange),
            (OriginalMtpCapture { max_t: 9, ..capture() }, LoaderError::MaxTOutOfRange),
            (OriginalMtpCapture { device: -1, ..capture() }, LoaderError::ClosedProfile("device ordinal")),
            (OriginalMtpCapture { n_expert: 256, ..capture() }, LoaderError::ClosedProfile("expert count")),
            (OriginalMtpCapture { top_k: 8, ..capture() }, LoaderError::ClosedProfile("routed expert count")),
            (OriginalMtpCapture { max_cells: 131_072, ..capture() }, LoaderError::ClosedProfile("session cell capacity")),
            (OriginalMtpCapture { window: 0, ..capture() }, LoaderError::ClosedProfile("draft attention window")),
            (OriginalMtpCapture { window: 16_384, ..capture() }, LoaderError::ClosedProfile("draft attention window")),
            (OriginalMtpCapture { vocabulary: 0, ..capture() }, LoaderError::ClosedProfile("vocabulary")),
            (OriginalMtpCapture { vocabulary: 262_145, ..capture() }, LoaderError::ClosedProfile("vocabulary")),
            // resident (no ring: kv streaming off) and streamed-main plans have no retained owner
            (
                OriginalMtpCapture { kv: OriginalMtpKvStartup { ring_off: true, ..kv() }, ..capture() },
                LoaderError::ClosedProfile("draft K/V mode"),
            ),
            (
                OriginalMtpCapture { kv: OriginalMtpKvStartup { resident_cells: 0, ..kv() }, ..capture() },
                LoaderError::ClosedProfile("draft K/V mode"),
            ),
        ];
        for (input, expected) in cases {
            assert_eq!(OriginalMtpLoadPlan::new(input, 1).unwrap_err(), expected, "{input:?}");
            assert!(expected.message().starts_with("mtp: "));
        }
        assert_eq!(LoaderError::MaxTOutOfRange.message(), "mtp: max_t out of range");
    }

    #[test]
    fn bank_plan_counts_expert_chunks_like_the_original_loop() {
        let plan = WeightBankPlan::new(116_099_072, 512).unwrap();
        assert_eq!(plan.expert_device_bytes, 707_788_800);
        assert_eq!(plan.device_bytes, 823_887_872);
        assert_eq!(plan.expert_host_peak, 64 << 20);
        let reads: Vec<_> = plan.expert_reads().collect();
        assert_eq!(reads.len(), 11);
        assert!(reads[..10].iter().all(|r| r.bytes == 64 << 20));
        assert_eq!(reads[10].bytes, 707_788_800 - 10 * (64 << 20));
        assert_eq!(reads.iter().map(|r| r.bytes).sum::<u64>(), 707_788_800);
        assert!(reads.windows(2).all(|w| w[0].offset + w[0].bytes == w[1].offset));
        assert_eq!(WeightBankPlan::new(1, 0).unwrap().expert_reads().count(), 0);
        assert_eq!(WeightBankPlan::new(u64::MAX, 1).unwrap_err(), LoaderError::Overflow);
        assert_eq!(WeightBankPlan::new(0, u64::MAX).unwrap_err(), LoaderError::Overflow);
    }

    #[test]
    fn bind_reserve_is_the_literal_upper_estimate() {
        let plan = OriginalMtpLoadPlan::new(capture(), 1).unwrap();
        let logits = 4 * 248_320 * 4;
        assert_eq!(plan.bind_reserve(None, 1440).unwrap(), logits);
        // a valid subset file adds the gathered rows plus the id list; invalid sizes are ignored
        assert_eq!(plan.bind_reserve(Some(400), 1440).unwrap(), logits + 100 * 1440 + 400);
        for ignored in [0, 3, 6] {
            assert_eq!(plan.bind_reserve(Some(ignored), 1440).unwrap(), logits);
        }
        let coupled = OriginalMtpLoadPlan::new(OriginalMtpCapture { coupled_requested: true, ..capture() }, 1).unwrap();
        assert_eq!(
            coupled.bind_reserve(None, 1440).unwrap(),
            logits + 248_320 * 4 + (4096 + 4) * 4 + 64 * 64 * 8 + 4096
        );
    }

    #[test]
    fn standalone_reserve_matches_the_plan_method_and_checks_its_inputs() {
        let plan = OriginalMtpLoadPlan::new(capture(), 1).unwrap();
        assert_eq!(
            original_mtp_bind_reserve(&capture(), Some(400), 1440).unwrap(),
            plan.bind_reserve(Some(400), 1440).unwrap()
        );
        assert_eq!(
            original_mtp_bind_reserve(&OriginalMtpCapture { vocabulary: 0, ..capture() }, None, 1).unwrap_err(),
            LoaderError::ClosedProfile("vocabulary")
        );
        assert_eq!(
            original_mtp_bind_reserve(&OriginalMtpCapture { max_t: 0, ..capture() }, None, 1).unwrap_err(),
            LoaderError::Geometry
        );
        assert_eq!(OriginalMtpKvStartup::ring_int8(20480), kv());
    }

    #[test]
    fn coupled_setup_plan_follows_setup_coupled() {
        let off = OriginalMtpLoadPlan::new(capture(), 1).unwrap();
        assert!(matches!(off.coupled(None).unwrap(), CoupledPlan::Off));
        let on = OriginalMtpLoadPlan::new(OriginalMtpCapture { coupled_requested: true, ..capture() }, 1).unwrap();
        match on.coupled(None).unwrap() {
            CoupledPlan::Allocate { params, ring, scratch, inverse_map, mapped_params, mapped_history, device_total } => {
                assert_eq!((params, ring, mapped_params, mapped_history), (64, (4096 + 4) * 4, 64, 4096 * 4));
                assert_eq!(scratch, 61 * 64 * 8); // ceil(248320 / 4096) = 61 split lists
                assert_eq!(inverse_map, 0);
                assert_eq!(device_total, params + ring + scratch);
            }
            other => panic!("{other:?}"),
        }
        match on.coupled(Some(1000)).unwrap() {
            CoupledPlan::Allocate { scratch, inverse_map, .. } => {
                assert_eq!(scratch, 64 * 8 / 1); // one split list
                assert_eq!(inverse_map, 248_320 * 4);
            }
            other => panic!("{other:?}"),
        }
        // 65 lists or a zero-width subset: successful argmax fallback, not coupled-ready
        assert!(matches!(
            coupled_plan(true, 4, 262_145, None).unwrap(),
            CoupledPlan::ArgmaxVocabularyTooWide
        ));
        assert!(matches!(coupled_plan(true, 4, 10, Some(0)).unwrap(), CoupledPlan::ArgmaxVocabularyTooWide));
        assert!(matches!(coupled_plan(true, 4, 262_144, None).unwrap(), CoupledPlan::Allocate { .. }));
        assert_eq!(coupled_plan(true, 0, 10, None).unwrap_err(), LoaderError::Geometry);
        assert_eq!(coupled_plan(false, 9, 10, None).unwrap_err(), LoaderError::Geometry);
    }

    #[test]
    fn staging_and_kv_geometry_validation() {
        let s = mapped_staging(4, 24).unwrap();
        assert_eq!(s, [80, 192, 4 * 24 * 8 + 64, 64, 80, 80]);
        assert_eq!(mapped_staging(0, 24).unwrap_err(), LoaderError::Geometry);
        assert_eq!(mapped_staging(4, 0).unwrap_err(), LoaderError::Geometry);
        let base = OriginalMtpLoadPlan::new(capture(), 1).unwrap();
        assert_eq!(base.kv_inputs.plan().unwrap().mode, KvMode::WindowRing);
        for bad in [
            KvInputs { head_dim: 128, ..base.kv_inputs },
            KvInputs { heads: 25, ..base.kv_inputs },
            KvInputs { max_cells: 0, ..base.kv_inputs },
            KvInputs { max_t: 9, ..base.kv_inputs },
            KvInputs { index_dim: 0, ..base.kv_inputs },
        ] {
            assert_eq!(bad.plan().unwrap_err(), LoaderError::Geometry);
        }
        // window 0 with a resident budget streams the main KV, as mtp.cpp does
        let streamed = KvInputs { requested_window: 0, ..base.kv_inputs }.plan().unwrap();
        assert_eq!(streamed.mode, KvMode::Streamed);
        assert_eq!(streamed.slots, 20_480 / 4);
        assert!(streamed.authoritative_host_allocation > 0);
        // overflow stays an error rather than a wrap
        let huge = KvInputs { max_cells: u64::MAX / 2, ..base.kv_inputs };
        assert!(huge.plan().is_err());
        // the orders are documented once each
        assert_eq!(LOAD_ORDER.len(), 11);
        assert_eq!(RELEASE_ORDER.len(), 13);
        assert_eq!(REQUIRED_Q8_NAMES.len(), 9);
    }

    /// The pure constants above restate the closed owners. This compile-checked
    /// test (runs on Linux/CI, not on the macOS harness) pins them to the
    /// session geometry and ring window the retained code actually uses.
    #[cfg(all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    ))]
    #[test]
    fn closed_profile_constants_match_the_retained_owners() {
        let g = crate::original_session_state::OriginalSessionGeometry::original();
        assert_eq!(g.experts as u64, PROFILE_N_EXPERT);
        assert_eq!(g.heads as u64, PROFILE_HEADS);
        assert_eq!(g.kv_heads as u64, PROFILE_KV_HEADS);
        assert_eq!(g.head_dim as u64, PROFILE_HEAD_DIM);
        assert_eq!(g.index_dim as u64, PROFILE_INDEX_DIM);
        assert_eq!(crate::MTP_ORIGINAL_WINDOW as i64, CLOSED_WINDOW);
        assert_eq!(EXPERT_BLOB_BYTES, 3 * (2560 * 640 * 18 / 64));
    }
}
