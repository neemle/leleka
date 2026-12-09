//! Sizing arithmetic of the original MTP draft loader: loader error messages, overflow-checked helpers,
//! weight-bank expert read ranges, the draft K/V placement and byte plan, the coupled-sampler plan, the bind reserve.

use super::{
    BindInputs, COUPLED_HISTORY, CoupledPlan, DraftShape, EXPERT_READ_BYTES, ExpertReads, KvFormat, KvInputs, KvMode,
    KvPlan, LoaderError, OriginalMtpCapture, OriginalMtpKvStartup, PlanResult, ReadRange, VOCABULARY_LIMIT,
    WeightBankPlan,
};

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

pub(super) fn add(a: u64, b: u64) -> PlanResult<u64> {
    a.checked_add(b).ok_or(LoaderError::Overflow)
}
pub(super) fn mul(a: u64, b: u64) -> PlanResult<u64> {
    a.checked_mul(b).ok_or(LoaderError::Overflow)
}
pub(super) fn ceil(n: u64, d: u64) -> PlanResult<u64> {
    if d == 0 {
        return Err(LoaderError::Geometry);
    }
    Ok(add(n, d - 1)? / d)
}
pub(super) fn aligned(n: u64, alignment: u64) -> PlanResult<u64> {
    mul(ceil(n, alignment)?, alignment)
}
impl WeightBankPlan {
    pub fn new(dense_file_bytes: u64, actual_experts: u64, shape: &DraftShape) -> PlanResult<Self> {
        let expert_device_bytes = mul(actual_experts, shape.expert_blob_bytes() as u64)?;
        Ok(Self {
            dense_file_bytes,
            expert_device_bytes,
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
impl Iterator for ExpertReads {
    type Item = ReadRange;
    fn next(&mut self) -> Option<ReadRange> {
        if self.offset == self.end {
            return None;
        }
        let bytes = EXPERT_READ_BYTES.min(self.end - self.offset);
        let range = ReadRange { offset: self.offset, bytes };
        self.offset += bytes;
        Some(range)
    }
}
impl KvInputs {
    pub fn plan(self) -> PlanResult<KvPlan> {
        self.plan_mode(false)
    }
    /// Only an ACTUAL failed mapped state-init, with nonzero original kv_mode,
    /// authorizes the caller to free/reset the state and use this retry plan.
    /// This method itself does not observe such failure or select the fallback.
    pub fn fully_resident_retry(self) -> PlanResult<KvPlan> {
        self.plan_mode(true)
    }
    pub(super) fn plan_mode(self, force_resident: bool) -> PlanResult<KvPlan> {
        self.check_geometry()?;
        let pages = ceil(self.max_cells, 4)?;
        let window = self.effective_window();
        let place = self.place(pages, window, force_resident)?;
        let format = self.format();
        let (bytes_per_cell, pool) = self.pool_bytes(place.slots, format)?;
        let device = self.state_device_bytes(&place, pages, pool)?;
        let host = place.host_bytes(pages, bytes_per_cell)?;
        let (cap, scratch) = self.attention_extent(window)?;
        Ok(KvPlan {
            mode: place.mode,
            format,
            pages,
            slots: place.slots,
            pooled_rows: place.pooled_rows,
            effective_window: window,
            attention_capacity: cap,
            attention_scratch_floats: scratch,
            state_device_allocation: device,
            authoritative_host_allocation: host,
            state_mapped_step_bytes: 20,
            state_mapped_position_bytes: mul(self.heads, 4)?,
        })
    }
    fn check_geometry(&self) -> PlanResult<()> {
        if self.max_cells == 0
            || !(1..=8).contains(&self.max_t)
            || self.heads == 0
            || self.kv_heads == 0
            || self.index_dim == 0
            || !self.compiled_attention()
        {
            return Err(LoaderError::Geometry);
        }
        Ok(())
    }
    /// Whether a compiled draft shape has this head layout.
    fn compiled_attention(&self) -> bool {
        let layout = (self.heads, self.kv_heads, self.head_dim);
        [DraftShape::FLASH_NEXT, DraftShape::QWEN4_35B]
            .iter()
            .any(|shape| (shape.heads as u64, shape.kv_heads as u64, shape.head_dim as u64) == layout)
    }
    fn effective_window(&self) -> u64 {
        if self.requested_window > 0 && (self.requested_window as u64) < self.max_cells {
            self.requested_window as u64
        } else {
            0
        }
    }
    /// Resident unless the window ring or the streamed main cache needs fewer slots than the pages.
    fn place(&self, pages: u64, window: u64, force_resident: bool) -> PlanResult<Placement> {
        let resident = Placement { mode: KvMode::Resident, slots: pages, pooled_rows: add(self.max_cells / 4, 2)? };
        if !force_resident && self.resident_cells > 0 {
            return Ok(self.reduced_placement(resident, window)?.unwrap_or(resident));
        }
        Ok(resident)
    }
    fn reduced_placement(&self, base: Placement, window: u64) -> PlanResult<Option<Placement>> {
        if window > 0 && !self.ring_off {
            let ring = add(add(window, mul(4, self.max_t)?)?, 64)?;
            let slots = ceil(ring, 4)?;
            return Ok((slots < base.slots).then_some(Placement { mode: KvMode::WindowRing, slots, pooled_rows: 2 }));
        }
        if window == 0 && !self.main_off {
            let slots = ceil(self.resident_cells.max(20480), 4)?;
            return Ok((slots < base.slots).then_some(Placement { mode: KvMode::Streamed, slots, ..base }));
        }
        Ok(None)
    }
    // mtp.cpp disables keyless and hybrid for its state. Hybrid input sets
    // INT8 on, but layer.cpp still gives a selected whole Q4 format priority.
    fn format(&self) -> KvFormat {
        if self.q4 {
            KvFormat::Q4
        } else if self.int8 || self.hybrid {
            KvFormat::Int8 { rotated: self.int8_rotated }
        } else {
            KvFormat::F16
        }
    }
    fn cell_bytes(&self, format: KvFormat) -> PlanResult<u64> {
        match format {
            KvFormat::F16 => mul(mul(self.kv_heads, self.head_dim)?, 4),
            KvFormat::Int8 { .. } => {
                add(mul(mul(self.kv_heads, self.head_dim)?, 2)?, mul(mul(self.kv_heads, self.head_dim / 64)?, 4)?)
            }
            KvFormat::Q4 => mul(mul(self.kv_heads, self.head_dim / 32)?, 36),
        }
    }
    /// `(bytes per cell, pool bytes)` of the main K/V pool.
    fn pool_bytes(&self, slots: u64, format: KvFormat) -> PlanResult<(u64, u64)> {
        let bytes_per_cell = self.cell_bytes(format)?;
        let pool = mul(mul(slots, 4)?, bytes_per_cell)?;
        Ok((bytes_per_cell, if format == KvFormat::F16 { pool } else { add(pool, 64)? }))
    }
    /// Exact qsa_state_bytes(...with_rope=false) upper allocation, not the
    /// cursor's smaller actual-used figure. RoPE tables belong to primary.
    fn state_device_bytes(&self, place: &Placement, pages: u64, pool: u64) -> PlanResult<u64> {
        let mut device = add(pool, 4 * 16)?;
        device = add(device, mul(pages, 4)?)?;
        if place.mode == KvMode::Streamed {
            device = add(device, add(add(mul(place.slots, 20)?, 64)?, 6 * 16)?)?;
        }
        self.state_device_tail(device, place.pooled_rows)
    }
    fn state_device_tail(&self, device: u64, pooled_rows: u64) -> PlanResult<u64> {
        let mut device = self.add_index_tables(device, pooled_rows)?;
        device = add(device, 16)?;
        device = add(device, 16 + 16)?; // four step ints + attention status/alignment
        device = add(device, mul(self.heads, 4)?)?;
        add(aligned(device, 16)?, 256)
    }
    fn add_index_tables(&self, device: u64, pooled_rows: u64) -> PlanResult<u64> {
        let mut device = add(device, mul(3, mul(self.index_dim, 4)?)?)?;
        device = add(device, mul(self.index_dim, 4)?)?;
        add(device, mul(pooled_rows, mul(self.index_dim, 4)?)?)
    }
    /// `(attention capacity, attention scratch floats)`.
    fn attention_extent(&self, window: u64) -> PlanResult<(u64, u64)> {
        let cap = aligned(if window > 0 { window } else { self.max_cells }, 64)?;
        let scratch = add(mul(mul(ceil(cap, 64)?, self.heads)?, 258)?, 64)?;
        Ok((cap, scratch))
    }
}

/// Where the main K/V cache lives and how many slots and pooled index rows it takes.
#[derive(Clone, Copy)]
struct Placement {
    mode: KvMode,
    slots: u64,
    pooled_rows: u64,
}

impl Placement {
    fn host_bytes(&self, pages: u64, bytes_per_cell: u64) -> PlanResult<u64> {
        if self.mode == KvMode::Resident { Ok(0) } else { add(mul(mul(pages, 4)?, bytes_per_cell)?, 4 * 256) }
    }
}

/// Six separate Original mapped allocations; no concatenated replacement.
pub fn mapped_staging(max_t: u64, heads: u64) -> PlanResult<[u64; 6]> {
    if !(1..=8).contains(&max_t) || heads == 0 {
        return Err(LoaderError::Geometry);
    }
    let word = padded(max_t, 4)?;
    Ok([word, padded(max_t, 32)?, padded(mul(max_t, heads)?, 8)?, 64, word, word])
}
/// `count * unit` plus the 64 bytes of padding of one mapped staging allocation.
fn padded(count: u64, unit: u64) -> PlanResult<u64> {
    add(mul(count, unit)?, 64)
}
pub fn coupled_plan(
    enabled: bool,
    max_t: u64,
    vocabulary: u64,
    subset_vocabulary: Option<u64>,
) -> PlanResult<CoupledPlan> {
    if !(1..=8).contains(&max_t) {
        return Err(LoaderError::Geometry);
    }
    if !enabled {
        return Ok(CoupledPlan::Off);
    }
    let sampled = subset_vocabulary.unwrap_or(vocabulary);
    if sampled == 0 || ceil(sampled, 4096)? > 64 {
        return Ok(CoupledPlan::ArgmaxVocabularyTooWide);
    }
    let inverse_map = subset_vocabulary.map(|_| vocabulary);
    coupled_sized(max_t, sampled, inverse_map)
}
/// The `Allocate` plan: `inverse_map` is the full vocabulary when a subset is drafted over.
fn coupled_sized(max_t: u64, sampled: u64, inverse_map: Option<u64>) -> PlanResult<CoupledPlan> {
    let ring = mul(add(COUPLED_HISTORY, max_t)?, 4)?;
    let scratch = mul(ceil(sampled, 4096)?, 64 * 8)?;
    let inverse_map = if let Some(vocabulary) = inverse_map { mul(vocabulary, 4)? } else { 0 };
    coupled_allocation(ring, scratch, inverse_map)
}
fn coupled_allocation(ring: u64, scratch: u64, inverse_map: u64) -> PlanResult<CoupledPlan> {
    Ok(CoupledPlan::Allocate {
        params: 64,
        ring,
        scratch,
        inverse_map,
        mapped_params: 64,
        mapped_history: COUPLED_HISTORY * 4,
        device_total: add(add(add(64, ring)?, scratch)?, inverse_map)?,
    })
}
pub fn bind_bytes(input: BindInputs) -> PlanResult<u64> {
    if !(1..=8).contains(&input.max_t) {
        return Err(LoaderError::Geometry);
    }
    let mut bytes = logits_bind_bytes(&input)?;
    bytes = add(bytes, subset_bind_bytes(&input)?)?;
    if input.coupled_enabled && !input.coupled_params_already_owned {
        bytes = add(bytes, coupled_bind_bytes(input.vocabulary, input.max_t)?)?;
    }
    Ok(bytes)
}
/// The logits charge of `bind_bytes`: zero when the actor already owns them.
fn logits_bind_bytes(input: &BindInputs) -> PlanResult<u64> {
    if input.logits_already_owned { Ok(0) } else { mul(mul(input.max_t, input.vocabulary)?, 4) }
}
/// The draft-vocabulary charge of `bind_bytes`: zero unless a new, whole-id subset file was observed.
fn subset_bind_bytes(input: &BindInputs) -> PlanResult<u64> {
    if !input.subset_already_owned
        && let Some(size) = input.observed_subset_file_bytes
        && size >= 4
        && size % 4 == 0
    {
        return add(mul(size / 4, input.head_row_bytes)?, size);
    }
    Ok(0)
}
/// The coupled-sampler parameter charge of `bind_bytes`: inverse map, ring and the fixed scratch.
fn coupled_bind_bytes(vocabulary: u64, max_t: u64) -> PlanResult<u64> {
    add(add(mul(vocabulary, 4)?, mul(add(COUPLED_HISTORY, max_t)?, 4)?)?, 64 * 64 * 8 + 4096)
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
