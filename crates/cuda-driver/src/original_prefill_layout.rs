//! Literal host port of Strata Prefill::Alloc/carve/bytes_needed.
//!
//! One attention/MoE arena is reused in original execution order. This file
//! describes actual byte spans, not allocation, completion or residency proofs.
//! The cache loan and CUDA owners must bind these spans before execution.
//! Every width and count comes from the model's `Dims`.
use crate::{Dims, Error, Result};

const GEMM_SCRATCH: usize = 32 << 20;
const GEMM_WS: usize = 32 << 20;
const MMQ_GROUP: usize = 16;
const MMQ_TAIL: usize = 4096;

mod carve_parts;
mod carve_regions;
mod mmq_identity;
use carve_parts::{merge_spans, take_kv_int8, take_kv_q4, take_ple};
use carve_regions::{gdn, moe, qsa};
use mmq_identity::mmq_identity_words;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillPhase {
    Common,
    Gdn,
    Qsa,
    Moe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillSpan {
    pub name: &'static str,
    pub phase: PrefillPhase,
    pub offset: usize,
    pub bytes: usize,
    pub allocation_bytes: usize,
}

#[derive(Clone, Copy, Debug)]
pub enum PrefillKvStage {
    None,
    Fp16 { rows: usize, head_dim: usize },
    Int8 { rows: usize, head_dim: usize, without_key: bool },
    Q4 { rows: usize, head_dim: usize },
}

/// Values come from the loaded original geometry, expert layout and session.
/// T is the actual allocation capacity, not the number of valid prompt rows.
#[derive(Clone, Copy, Debug)]
pub struct PrefillLayoutOptions {
    /// The widths and counts of the model the arena is carved for.
    pub model: Dims,
    pub capacity: usize,
    pub n_expert: usize,
    pub qsa_heads: usize,
    pub qsa_selection: usize,
    pub qsa_max_blocks: usize,
    pub mmq_any: bool,
    pub mmq_fallback: bool,
    pub mmq_gu_max: usize,
    pub mmq_down_max: usize,
    pub max_expert_blob: usize,
    pub pinned_share: f64,
    pub stream_all_min: usize,
    pub ring_override: Option<usize>,
    pub gr_unfused: bool,
    pub bf16x2: bool,
    pub bf16x2_hc: bool,
    pub kv_stage: PrefillKvStage,
    pub kv_stage_own: bool,
}

#[derive(Debug)]
pub struct OriginalPrefillLayout {
    pub model: Dims,
    pub capacity: usize,
    pub spans: Vec<PrefillSpan>,
    pub borrowed_bytes: usize,
    pub separately_owned_bytes: usize,
    pub separately_owned_spans: Vec<PrefillSpan>,
    pub source_bytes_needed: usize,
    pub shared_region_offset: usize,
    pub shared_region_bytes: usize,
    pub ring_slots: usize,
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::InvalidSize)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::InvalidSize)
}

struct Alloc {
    used: usize,
    base: usize,
    phase: PrefillPhase,
    spans: Vec<PrefillSpan>,
}
impl Alloc {
    fn new(phase: PrefillPhase) -> Self {
        Self { used: 0, base: 0, phase, spans: Vec::new() }
    }
    fn take(&mut self, name: &'static str, count: usize, width: usize) -> Result<usize> {
        let bytes = mul(count, width)?;
        // Original take<T>: (n*sizeof(T) + 256 + 255) & ~255.
        let allocation_bytes = add(bytes, 511)? & !255;
        let offset = add(self.base, self.used)?;
        self.used = add(self.used, allocation_bytes)?;
        self.spans.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        self.spans.push(PrefillSpan { name, phase: self.phase, offset, bytes, allocation_bytes });
        Ok(offset)
    }
    fn rows(&mut self, name: &'static str, t: usize, columns: usize, width: usize) -> Result<usize> {
        self.take(name, mul(t, columns)?, width)
    }
}

fn take_kv(a: &mut Alloc, stage: PrefillKvStage) -> Result<()> {
    match stage {
        PrefillKvStage::None => (),
        PrefillKvStage::Fp16 { rows, head_dim } => {
            a.rows("kv_k_pool", rows, head_dim, 2)?;
            a.rows("kv_v_pool", rows, head_dim, 2)?;
        }
        PrefillKvStage::Q4 { rows, head_dim } => take_kv_q4(a, rows, head_dim)?,
        PrefillKvStage::Int8 { rows, head_dim, without_key } => take_kv_int8(a, rows, head_dim, without_key)?,
    }
    Ok(())
}

impl PrefillLayoutOptions {
    pub fn original_ring_slots(&self) -> Result<usize> {
        if !self.pinned_share.is_finite() || !(0.0..=1.0).contains(&self.pinned_share) {
            return Err(Error::InvalidSize);
        }
        let selected = self.ring_override.unwrap_or(if self.pinned_share >= 0.9 { 384 } else { 96 });
        if self.ring_override == Some(8) {
            return Ok(8);
        }
        Ok(if self.capacity >= self.stream_all_min { selected.clamp(16, 512) } else { 8 })
    }

    pub fn carve(&self) -> Result<OriginalPrefillLayout> {
        self.check_sizes()?;
        let t = self.capacity;
        let mut a = Alloc::new(PrefillPhase::Common);
        self.take_common(&mut a, t)?;
        let (shared_region_offset, shared_region_bytes) = self.take_shared_region(&mut a, t)?;
        self.take_dequant_slots(&mut a)?;
        self.take_mmq_groups(&mut a, t)?;
        let ring_slots = self.take_ring(&mut a)?;
        take_ple(&mut a, self.model, t)?;
        let owned = self.take_kv_stages(&mut a)?;
        let source_bytes_needed = self.source_bytes_needed(&a, t)?;
        Ok(OriginalPrefillLayout {
            model: self.model,
            capacity: t,
            spans: a.spans,
            borrowed_bytes: a.used,
            separately_owned_bytes: owned.used,
            separately_owned_spans: owned.spans,
            source_bytes_needed,
            shared_region_offset,
            shared_region_bytes,
            ring_slots,
        })
    }

    fn check_sizes(&self) -> Result<()> {
        if self.has_empty_extent() || self.has_inconsistent_flags() {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }

    fn has_empty_extent(&self) -> bool {
        let m = self.model;
        self.capacity == 0
            || [m.n, m.hc, m.hc_lr, m.experts_used, m.ff, m.shared_ff, m.value_width(), m.conv_channels()].contains(&0)
            || [m.heads, m.kv_heads, m.head_dim, m.index_heads, m.index_dim].contains(&0)
            || self.n_expert == 0
            || self.n_expert > i32::MAX as usize
            || self.qsa_heads == 0
            || self.qsa_selection == 0
            || self.qsa_max_blocks == 0
            || self.max_expert_blob == 0
    }

    fn has_inconsistent_flags(&self) -> bool {
        self.bf16x2_hc && !self.bf16x2 || self.mmq_any && (self.mmq_gu_max == 0 || self.mmq_down_max == 0)
    }

    fn take_common(&self, a: &mut Alloc, t: usize) -> Result<()> {
        a.take("gemm_scratch", GEMM_SCRATCH, 2)?;
        a.take("gemm_workspace", GEMM_WS, 1)?;
        let (n, d, hc, lr) = (self.model.n, self.model.hc_width(), self.model.hc, self.model.hc_lr);
        let rows = [
            ("emb", n, 4, true),
            ("R", d, 4, true),
            ("xn", d, 4, self.gr_unfused),
            ("grs", hc, 4, true),
            ("xn16", d, 2, true),
            ("lo", lr, 4, true),
            ("lo16", lr, 2, true),
            ("gated", d, 4, true),
            ("inj", hc, 4, true),
            ("mixed", n, 4, true),
            ("mixed_bf", n, 2, true),
            ("mixed_h", n, 2, true),
            ("bo", n, 4, true),
            ("xn16_lo", d, 2, self.bf16x2_hc),
            ("lo16_lo", lr, 2, self.bf16x2_hc),
            ("mixed_bf_lo", n, 2, self.bf16x2),
            ("steps_dev", 4, 4, true),
        ];
        for (name, columns, width, wanted) in rows {
            if wanted {
                a.rows(name, t, columns, width)?;
            }
        }
        Ok(())
    }

    /// The attention / MoE halves share one region; returns its `(offset, bytes)`.
    fn take_shared_region(&self, a: &mut Alloc, t: usize) -> Result<(usize, usize)> {
        let mut shared = [gdn(self)?, qsa(self)?, moe(self)?];
        let shared_region_bytes = shared.iter().map(|x| x.used).max().ok_or(Error::InvalidSize)?;
        let shared_region_offset = a.take("attention_moe_region", shared_region_bytes, 1)?;
        for layout in &mut shared {
            merge_spans(a, layout, shared_region_offset)?;
        }
        Ok((shared_region_offset, shared_region_bytes))
    }

    fn take_dequant_slots(&self, a: &mut Alloc) -> Result<()> {
        for (gu, down) in [("dq_gu0", "dq_d0"), ("dq_gu1", "dq_d1")] {
            a.take(gu, 2 * self.model.ff * self.model.n, 2)?;
            a.take(down, self.model.n * self.model.ff, 2)?;
        }
        Ok(())
    }

    fn take_mmq_groups(&self, a: &mut Alloc, t: usize) -> Result<()> {
        if self.mmq_any {
            a.take("ids_identity", mmq_identity_words(t, self.model.experts_used)?, 4)?;
            let bounds = self.mmq_bounds_words()?;
            a.take("bounds_dev", bounds, 4)?;
            for (name, max) in [("grp_gu", self.mmq_gu_max), ("grp_d", self.mmq_down_max)] {
                a.take(name, add(mul(MMQ_GROUP, max)?, MMQ_TAIL)?, 1)?;
            }
        }
        Ok(())
    }

    fn mmq_bounds_words(&self) -> Result<usize> {
        mul(add(add(self.n_expert, self.n_expert / MMQ_GROUP)?, 2)?, 2)
    }

    /// The expert staging ring; returns the slot count.
    fn take_ring(&self, a: &mut Alloc) -> Result<usize> {
        let ring_slots = self.original_ring_slots()?;
        // Names intentionally share one role; the index is the span occurrence.
        // room for three page-aligned supersets (claude/ledger: LELEKA_PREFILL_ALIGNED_COPY, default on)
        let slot_bytes = if crate::mapped_expert_bank::aligned_copy_enabled() {
            add(self.max_expert_blob, crate::mapped_expert_bank::ALIGNED_COPY_SLACK)?
        } else {
            self.max_expert_blob
        };
        for _ in 0..ring_slots {
            a.take("stage_dev", slot_bytes, 1)?;
        }
        Ok(ring_slots)
    }

    /// Takes the KV staging rows into `a`, or into a separately owned allocation that is returned.
    fn take_kv_stages(&self, a: &mut Alloc) -> Result<Alloc> {
        let mut owned = Alloc::new(PrefillPhase::Common);
        if self.kv_stage_own {
            take_kv(&mut owned, self.kv_stage)?;
        } else {
            take_kv(a, self.kv_stage)?;
        }
        Ok(owned)
    }

    fn source_bytes_needed(&self, a: &Alloc, t: usize) -> Result<usize> {
        // Preserve Original's deliberately separate sizing sequence: it reserves
        // T*D FP32 `xn` even in fused mode, but does not count carve's T*HC `grs`.
        let xn = add(mul(mul(t, self.model.hc_width())?, 4)?, 511)? & !255;
        let grs = add(mul(mul(t, self.model.hc)?, 4)?, 511)? & !255;
        let source_count = if self.gr_unfused { a.used.checked_sub(grs) } else { add(a.used, xn)?.checked_sub(grs) }
            .ok_or(Error::InvalidSize)?;
        add(source_count, 8 << 20)
    }
}

impl OriginalPrefillLayout {
    /// The only overlapping spans are mutually exclusive attention/MoE halves
    /// and the explicit common parent region. A caller must drain before switching.
    pub fn span(&self, phase: PrefillPhase, name: &str) -> Option<PrefillSpan> {
        self.spans.iter().find(|s| s.phase == phase && s.name == name).copied()
    }
    pub fn staging_span(&self, index: usize) -> Option<PrefillSpan> {
        self.spans.iter().filter(|s| s.name == "stage_dev").nth(index).copied()
    }
}

#[cfg(test)]
mod dims_tests;
