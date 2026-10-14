//! Private, unselected load-time port of Original `core/mtp.cpp:80–415`.
//!
//! Contract: this module owns only checked resource plans and read ranges. It
//! never mints loaded weights, a KV snapshot, a CUDA completion or model binding.
//! The selected IO/driver loader is NOT implemented: `select_operations` always
//! refuses. Root must connect the actual retained source/device/session owners
//! and preserve the stage/error/cleanup order below before selecting this leaf.
//!
//! Original dense.bin is a whole-file fread after 64-bit seek/tell. Only
//! experts.bin uses the 64 MiB initialized chunk, then synchronous H2D per chunk;
//! this is not a 64 MiB libc stream-buffer/setvbuf policy. No source file is opened
//! here. No digest, numeric, device-budget or finite admission is bypassed.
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
pub(crate) enum LoaderError {
    Geometry,
    Overflow,
    MissingOperations,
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

/// These are actual Original loader actions in order, not performed operations.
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
pub(crate) struct WeightBankPlan {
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
pub(crate) struct ReadRange { pub offset: u64, pub bytes: u64 }
pub(crate) struct ExpertReads { offset: u64, end: u64 }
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
pub(crate) enum KvMode { Resident, Streamed, WindowRing }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KvFormat { F16, Int8 { rotated: bool }, Q4 }
#[derive(Debug, Clone, Copy)]
pub(crate) struct KvPlan {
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
pub(crate) enum CoupledPlan {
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

/// Explicit absence of operational IO/CUDA/session ownership dependencies.
/// A plan is not a loader; Root must not turn this refusal into a Loaded receipt.
pub(crate) fn select_operations() -> PlanResult<()> {
    Err(LoaderError::MissingOperations)
}
