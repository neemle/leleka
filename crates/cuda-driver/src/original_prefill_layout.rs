//! Literal host port of Strata Prefill::Alloc/carve/bytes_needed.
//!
//! One attention/MoE arena is reused in original execution order. This file
//! describes actual byte spans, not allocation, completion or residency proofs.
//! The cache loan and CUDA owners must bind these spans before execution.
use crate::{Error, Result};

const N: usize = 2560;
const D: usize = 10240;
const HC: usize = 4;
const LR: usize = 320;
const K: usize = 10;
const C: usize = 10240;
const ZV: usize = 6144;
const HV: usize = 48;
const GEMM_SCRATCH: usize = 32 << 20;
const GEMM_WS: usize = 32 << 20;
const MMQ_GROUP: usize = 16;
const MMQ_TAIL: usize = 4096;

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

fn q8_bytes(rows: usize, columns: usize) -> Result<usize> {
    let padded = add(columns, 511)? & !511;
    // block_q8_1_mmq = 144 bytes / 128 values; original spare128 blocks.
    add(mul(mul(rows, padded / 128)?, 144)?, 128 * 144)
}

fn gdn(t: usize) -> Result<Alloc> {
    let mut a = Alloc::new(PrefillPhase::Gdn);
    for (name, columns, width) in [
        ("qkv", C, 4),
        ("z", ZV, 4),
        ("ab", 2 * HV, 4),
        ("gate", HV, 4),
        ("beta", HV, 4),
        ("hbuf", C, 4),
        ("y", ZV, 4),
        ("y_h", ZV, 2),
    ] {
        a.rows(name, t, columns, width)?;
    }
    Ok(a)
}

fn qsa(o: &PrefillLayoutOptions) -> Result<Alloc> {
    let mut a = Alloc::new(PrefillPhase::Qsa);
    let t = o.capacity;
    for (name, columns, width) in [
        ("Kc", 512, 4),
        ("Vc", 512, 4),
        ("Qf", 12288, 4),
        ("q", ZV, 4),
        ("idx_raw", 128, 4),
        ("q_idx", 512, 4),
        ("attn", ZV, 4),
        ("attn_h", ZV, 2),
        ("sel_ids", o.qsa_selection, 4),
    ] {
        a.rows(name, t, columns, width)?;
    }
    a.rows("sel_scores", 256, o.qsa_max_blocks, 4)?;
    // qsa_decode_attn_scratch_floats: ceil(cap/64)*heads*(256+2)+64.
    let chunks = add(o.qsa_selection, 63)? / 64;
    let per_query = add(mul(mul(chunks, o.qsa_heads)?, 258)?, 64)?;
    a.rows("attn_scratch", 32, per_query, 4)?;
    Ok(a)
}

fn moe(o: &PrefillLayoutOptions) -> Result<Alloc> {
    let t = o.capacity;
    let tk = mul(t, K)?;
    let mut a = Alloc::new(PrefillPhase::Moe);
    a.rows("logits", t, o.n_expert, 4)?;
    for name in ["w", "ids", "slot_dev", "src_dev"] {
        a.take(name, tk, 4)?;
    }
    if o.mmq_fallback {
        a.rows("Xs", tk, N, 2)?;
    }
    a.rows("GU", tk, 1280, 4)?;
    if o.mmq_fallback {
        a.rows("Hh", tk, 640, 2)?;
    }
    a.rows("Dm", tk, N, 4)?;
    for (name, columns, width) in [("sgate", 640, 4), ("sup", 640, 4), ("sh_h", 640, 2), ("shared", N, 4), ("sg", 1, 4)]
    {
        a.rows(name, t, columns, width)?;
    }
    if o.mmq_any {
        a.take("Xq", q8_bytes(tk, N)?, 1)?;
        a.rows("H", tk, 640, 4)?;
        a.take("Hq", q8_bytes(tk, 640)?, 1)?;
    }
    Ok(a)
}

fn take_kv(a: &mut Alloc, stage: PrefillKvStage) -> Result<()> {
    match stage {
        PrefillKvStage::None => (),
        PrefillKvStage::Fp16 { rows, head_dim } => {
            a.rows("kv_k_pool", rows, head_dim, 2)?;
            a.rows("kv_v_pool", rows, head_dim, 2)?;
        }
        PrefillKvStage::Q4 { rows, head_dim } => {
            if head_dim == 0 || !head_dim.is_multiple_of(32) {
                return Err(Error::InvalidSize);
            }
            let per_head = mul(head_dim / 32, 18)?;
            a.rows("kv_k_q4", rows, per_head, 1)?;
            a.rows("kv_v_q4", rows, per_head, 1)?;
        }
        PrefillKvStage::Int8 { rows, head_dim, without_key } => {
            if head_dim == 0 || !head_dim.is_multiple_of(64) {
                return Err(Error::InvalidSize);
            }
            if !without_key {
                a.rows("kv_k_q", rows, head_dim, 1)?;
            }
            a.rows("kv_v_q", rows, head_dim, 1)?;
            if !without_key {
                a.rows("kv_k_scale", rows, head_dim / 64, 2)?;
            }
            a.rows("kv_v_scale", rows, head_dim / 64, 2)?;
        }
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
        if self.capacity == 0
            || self.n_expert == 0
            || self.n_expert > i32::MAX as usize
            || self.qsa_heads == 0
            || self.qsa_selection == 0
            || self.qsa_max_blocks == 0
            || self.max_expert_blob == 0
            || self.bf16x2_hc && !self.bf16x2
            || self.mmq_any && (self.mmq_gu_max == 0 || self.mmq_down_max == 0)
        {
            return Err(Error::InvalidSize);
        }
        let t = self.capacity;
        let mut a = Alloc::new(PrefillPhase::Common);
        a.take("gemm_scratch", GEMM_SCRATCH, 2)?;
        a.take("gemm_workspace", GEMM_WS, 1)?;
        a.rows("emb", t, N, 4)?;
        a.rows("R", t, D, 4)?;
        if self.gr_unfused {
            a.rows("xn", t, D, 4)?;
        }
        a.rows("grs", t, HC, 4)?;
        a.rows("xn16", t, D, 2)?;
        a.rows("lo", t, LR, 4)?;
        a.rows("lo16", t, LR, 2)?;
        a.rows("gated", t, D, 4)?;
        a.rows("inj", t, HC, 4)?;
        a.rows("mixed", t, N, 4)?;
        a.rows("mixed_bf", t, N, 2)?;
        a.rows("mixed_h", t, N, 2)?;
        a.rows("bo", t, N, 4)?;
        if self.bf16x2_hc {
            a.rows("xn16_lo", t, D, 2)?;
            a.rows("lo16_lo", t, LR, 2)?;
        }
        if self.bf16x2 {
            a.rows("mixed_bf_lo", t, N, 2)?;
        }
        a.rows("steps_dev", t, 4, 4)?;
        let mut shared = [gdn(t)?, qsa(self)?, moe(self)?];
        let shared_region_bytes = shared.iter().map(|x| x.used).max().ok_or(Error::InvalidSize)?;
        let shared_region_offset = a.take("attention_moe_region", shared_region_bytes, 1)?;
        for layout in &mut shared {
            for span in &mut layout.spans {
                span.offset = add(span.offset, shared_region_offset)?;
            }
            a.spans.try_reserve(layout.spans.len()).map_err(|_| Error::HostAllocation)?;
            a.spans.append(&mut layout.spans);
        }
        for (gu, down) in [("dq_gu0", "dq_d0"), ("dq_gu1", "dq_d1")] {
            a.take(gu, 1280 * 2560, 2)?;
            a.take(down, 2560 * 640, 2)?;
        }
        if self.mmq_any {
            a.rows("ids_identity", t, K, 4)?;
            let bounds = mul(add(add(self.n_expert, self.n_expert / MMQ_GROUP)?, 2)?, 2)?;
            a.take("bounds_dev", bounds, 4)?;
            a.take("grp_gu", add(mul(MMQ_GROUP, self.mmq_gu_max)?, MMQ_TAIL)?, 1)?;
            a.take("grp_d", add(mul(MMQ_GROUP, self.mmq_down_max)?, MMQ_TAIL)?, 1)?;
        }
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
        a.rows("ple_emb", t, N, 4)?;
        a.take("ple_norm", D, 4)?;
        let mut owned = Alloc::new(PrefillPhase::Common);
        if self.kv_stage_own {
            take_kv(&mut owned, self.kv_stage)?;
        } else {
            take_kv(&mut a, self.kv_stage)?;
        }
        // Preserve Original's deliberately separate sizing sequence: it reserves
        // T*D FP32 `xn` even in fused mode, but does not count carve's T*HC `grs`.
        let xn = (add(mul(mul(t, D)?, 4)?, 511)? & !255) as usize;
        let grs = (add(mul(mul(t, HC)?, 4)?, 511)? & !255) as usize;
        let source_count = if self.gr_unfused { a.used.checked_sub(grs) } else { add(a.used, xn)?.checked_sub(grs) }
            .ok_or(Error::InvalidSize)?;
        let source_bytes_needed = add(source_count, 8 << 20)?;
        Ok(OriginalPrefillLayout {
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
