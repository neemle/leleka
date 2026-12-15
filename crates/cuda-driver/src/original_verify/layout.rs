//! Literal Verifier::init count/carve. Spans describe bytes, never completion.
use super::gpu_plan::MAX_PCIE_FETCHES;
use super::window_plan::STAGING_BLOBS;
use crate::{Error, Result};
use leleka_model_profile::{Dims, KERNEL_SETS, KernelSet};
#[derive(Clone, Copy, Debug)]
pub struct OriginalVerifyGeometry {
    pub max_t: usize,
    /// Trunk layers of the model: the window runs all of them.
    pub layers: usize,
    pub n: usize,
    pub hc: usize,
    pub lr: usize,
    pub ff: usize,
    pub experts: usize,
    pub k: usize,
    pub channels: usize,
    pub value_heads: usize,
    pub key_heads: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    pub index_block: usize,
    pub selection: usize,
    pub max_cells: usize,
    pub vocabulary: usize,
    pub max_expert_blob: usize,
    /// Experts of one window layer that may be staged over PCIe, whole window.
    pub staging_blobs: usize,
}
#[derive(Clone, Copy, Debug)]
pub struct OriginalVerifySpan {
    pub name: &'static str,
    pub offset: usize,
    pub bytes: usize,
}
pub struct OriginalVerifyLayout {
    pub geometry: OriginalVerifyGeometry,
    pub spans: Vec<OriginalVerifySpan>,
    pub bytes: usize,
    pub plan_i32: usize,
    pub mapped_bytes: [usize; 15],
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::InvalidSize)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::InvalidSize)
}
fn align(n: usize, a: usize) -> Result<usize> {
    Ok(add(n, a - 1)? & !(a - 1))
}
/// The per-window sizes a model does not fix.
#[derive(Clone, Copy, Debug)]
pub struct OriginalVerifyExtent {
    pub max_t: usize,
    pub max_cells: usize,
    pub max_expert_blob: usize,
    pub staging_blobs: usize,
}
impl OriginalVerifyExtent {
    /// The staging blobs of a window of `max_t` rows over `set`: 16 where the CPU tier takes the rest of the misses,
    /// else every expert the rows can route (at most the PCIe fetch bound), as no other tier can serve a miss.
    pub fn staging_blobs_of(set: &KernelSet, max_t: usize) -> usize {
        let k = set.geometry.experts_used as usize;
        if set.cpu_expert_tier { STAGING_BLOBS } else { (max_t * k).clamp(STAGING_BLOBS, MAX_PCIE_FETCHES) }
    }
}
impl OriginalVerifyGeometry {
    /// The window geometry of a model of these widths.
    pub const fn of_model(d: Dims, extent: OriginalVerifyExtent) -> Self {
        Self {
            max_t: extent.max_t,
            layers: d.layers,
            n: d.n,
            hc: d.hc,
            lr: d.hc_lr,
            ff: d.ff,
            experts: d.experts,
            k: d.experts_used,
            channels: d.conv_channels(),
            value_heads: d.value_heads,
            key_heads: d.key_heads,
            heads: d.heads,
            kv_heads: d.kv_heads,
            head_dim: d.head_dim,
            index_heads: d.index_heads,
            index_dim: d.index_dim,
            index_block: d.index_block,
            selection: d.selection(),
            max_cells: extent.max_cells,
            vocabulary: d.vocabulary,
            max_expert_blob: extent.max_expert_blob,
            staging_blobs: extent.staging_blobs,
        }
    }
    /// Sparse attention layers (every fourth) of the window.
    pub const fn qsa_layers(&self) -> usize {
        self.layers / 4
    }
    /// Linear (GDN) layers of the window.
    pub const fn gdn_layers(&self) -> usize {
        self.layers - self.qsa_layers()
    }
    /// Floats of the PLE history image: nine rows of the residual width.
    pub const fn ple_history_words(&self) -> usize {
        9 * self.hc * self.n
    }
    pub fn validate(self) -> Result<()> {
        let extent_bad = !(2..=8).contains(&self.max_t)
            || self.bad_cells()
            || self.bad_expert_blob()
            || !(1..=MAX_PCIE_FETCHES).contains(&self.staging_blobs);
        if extent_bad || !self.is_compiled_shape() {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    /// Whether kernels of exactly this model shape are compiled in. The vocabulary is a launch argument.
    fn is_compiled_shape(&self) -> bool {
        let extent = OriginalVerifyExtent {
            max_t: self.max_t,
            max_cells: self.max_cells,
            max_expert_blob: 16,
            staging_blobs: self.staging_blobs,
        };
        KERNEL_SETS.iter().any(|set| self.model_words() == Self::of_model(set.geometry.dims(), extent).model_words())
    }
    fn model_words(&self) -> [usize; 17] {
        [
            self.layers,
            self.n,
            self.hc,
            self.lr,
            self.ff,
            self.experts,
            self.k,
            self.channels,
            self.value_heads,
            self.key_heads,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.index_heads,
            self.index_dim,
            self.index_block,
            self.selection,
        ]
    }
    fn bad_cells(&self) -> bool {
        self.max_cells < self.max_t
            || self.max_cells > crate::MAX_CONTEXT_CELLS
            || !self.max_cells.is_multiple_of(4)
            || self.vocabulary == 0
            || self.vocabulary > i32::MAX as usize
    }
    fn bad_expert_blob(&self) -> bool {
        self.max_expert_blob == 0 || self.max_expert_blob > 8 * 1024 * 1024 || !self.max_expert_blob.is_multiple_of(16)
    }
}
impl OriginalVerifyLayout {
    pub fn new(g: OriginalVerifyGeometry) -> Result<Self> {
        g.validate()?;
        let derived = Derived::of(&g)?;
        let mut builder = SpanBuilder::new()?;
        builder.take_tables(&g, &derived)?;
        if crate::settings::var_os("LELEKA_TRACE_LADDER").is_some() {
            builder.take("dbg_ladder", 96 * g.max_t * g.hc * g.n, 4)?;
        }
        let mapped_bytes = mapped_bytes(&g, derived.plan_i32);
        let bytes = align(builder.used, 256)?;
        Ok(Self { geometry: g, spans: builder.spans, bytes, plan_i32: derived.plan_i32, mapped_bytes })
    }
    pub fn span(&self, name: &str) -> Result<OriginalVerifySpan> {
        self.spans.iter().copied().find(|s| s.name == name).ok_or(Error::InvalidQwenShape)
    }
}

/// The sizes the span table is derived from.
struct Derived {
    plan_i32: usize,
    max_in: usize,
    scratch_floats: usize,
    max_blocks: usize,
    s2: usize,
    native: usize,
}

impl Derived {
    fn of(g: &OriginalVerifyGeometry) -> Result<Self> {
        let cap = g.max_t * g.k;
        let ptr_off = align(4 + (cap + 1) + cap + cap, 2)?;
        let plan_i32 = add(add(ptr_off, 4 * cap)?, cap + 2)?;
        let max_in = g.n.max(g.value_heads * 128).max(g.heads * g.head_dim);
        let scratch_floats = add(mul(g.selection.div_ceil(64), g.heads * (g.head_dim + 2))?, 64)?;
        let max_blocks = g.max_cells / g.index_block + 2;
        let s2 = shared_scratch_bytes(g, cap)?;
        let native = native_scratch_bytes(g, cap)?;
        Ok(Self { plan_i32, max_in, scratch_floats, max_blocks, s2, native })
    }
}

fn shared_scratch_bytes(g: &OriginalVerifyGeometry, cap: usize) -> Result<usize> {
    add(
        add(align(cap * 2 * g.ff * 4, 16)?, align(cap * (g.ff / 32) * 34, 16)?)?,
        add(2 * align(cap * (g.ff / 32) * 4, 16)?, align(g.n / 32 * 4, 16)?)?,
    )
}

fn native_scratch_bytes(g: &OriginalVerifyGeometry, cap: usize) -> Result<usize> {
    add(3 * align(cap * g.ff * 4, 256)?, align(cap * (g.ff / 32) * 36, 256)?)
}

/// Spans laid out one after the other, each 256-byte aligned.
struct SpanBuilder {
    spans: Vec<OriginalVerifySpan>,
    used: usize,
}

type SpanRow = (&'static str, usize, usize);

impl SpanBuilder {
    fn new() -> Result<Self> {
        let mut spans = Vec::new();
        spans.try_reserve_exact(64).map_err(|_| Error::HostAllocation)?;
        Ok(Self { spans, used: 0 })
    }
    fn take(&mut self, name: &'static str, count: usize, width: usize) -> Result<()> {
        let bytes = mul(count, width)?;
        let offset = align(self.used, 256)?;
        self.used = add(offset, bytes)?;
        self.spans.push(OriginalVerifySpan { name, offset, bytes });
        Ok(())
    }
    fn take_rows(&mut self, rows: &[SpanRow]) -> Result<()> {
        for &(name, count, width) in rows {
            self.take(name, count, width)?;
        }
        Ok(())
    }
    fn take_tables(&mut self, g: &OriginalVerifyGeometry, d: &Derived) -> Result<()> {
        self.take_rows(&input_rows(g))?;
        self.take_rows(&gdn_rows(g))?;
        self.take_rows(&attention_rows(g, d))?;
        self.take_rows(&moe_rows(g, d))?;
        self.take_rows(&head_rows(g))
    }
}

fn input_rows(g: &OriginalVerifyGeometry) -> [SpanRow; 15] {
    let t = g.max_t;
    let max_in = g.n.max(g.value_heads * 128).max(g.heads * g.head_dim);
    [
        ("tok", t, 4),
        ("step", t * 4, 4),
        ("pos", t * (g.heads + g.kv_heads + g.index_heads), 4),
        ("commit", 2 + t, 4),
        ("ple", t * g.n, 4),
        ("emb", t * g.n, 4),
        ("R", t * g.hc * g.n, 4),
        ("mixed", t * g.n, 4),
        ("bo", t * g.n, 4),
        ("inj", t * g.hc, 4),
        ("inj2", t * g.hc, 4),
        ("lo", t * g.lr, 4),
        ("rs", t * g.hc, 4),
        ("xn", t * g.hc * g.n, 4),
        ("xq", t * (max_in / 32) * 36, 1),
    ]
}

fn gdn_rows(g: &OriginalVerifyGeometry) -> [SpanRow; 7] {
    let t = g.max_t;
    [
        ("qkv_L", g.gdn_layers() * t * g.channels, 4),
        ("h_L", g.gdn_layers() * t * g.channels, 4),
        ("gate_L", g.gdn_layers() * t * g.value_heads, 4),
        ("beta_L", g.gdn_layers() * t * g.value_heads, 4),
        ("z", t * g.value_heads * 128, 4),
        ("y", t * g.value_heads * 128, 4),
        ("y_dummy", t * g.value_heads * 128, 4),
    ]
}

fn attention_rows(g: &OriginalVerifyGeometry, d: &Derived) -> [SpanRow; 12] {
    let t = g.max_t;
    [
        ("qfull", t * g.heads * 2 * g.head_dim, 4),
        ("qcur", t * g.heads * g.head_dim, 4),
        ("kcur", t * g.kv_heads * g.head_dim, 4),
        ("vcur", t * g.kv_heads * g.head_dim, 4),
        ("idx_raw_L", g.qsa_layers() * t * g.index_dim, 4),
        ("qidx", t * g.index_heads * g.index_dim, 4),
        ("scores", t * d.max_blocks, 4),
        ("sel", t * g.selection, 4),
        ("attn", t * g.heads * g.head_dim, 4),
        ("attn32", t * g.heads * g.head_dim, 4),
        ("attn_scratch", t * d.scratch_floats, 4),
        ("tail_snap", g.qsa_layers() * (g.index_block - 1) * g.index_dim, 4),
    ]
}

fn moe_rows(g: &OriginalVerifyGeometry, d: &Derived) -> [SpanRow; 15] {
    let t = g.max_t;
    [
        ("logits", t * g.experts, 4),
        ("w", t * g.k, 4),
        ("ids", t * g.k, 4),
        ("shared", t * g.n, 4),
        ("parts", t * g.k * g.n, 4),
        ("hit_out", t * g.k * g.n, 4),
        ("hit_slot", t * g.k, 4),
        ("hit_dst", t * g.k, 4),
        ("hit_count", 4, 4),
        ("plan", 2 * (d.plan_i32 + 16), 4),
        ("staging", g.staging_blobs * g.max_expert_blob, 1),
        ("hit_xq", t * (g.n / 32) * 34, 1),
        ("hit_xs", t * (g.n / 32), 4),
        ("nat_xq", t * (g.n / 32) * 36, 1),
        ("hit_scratch", d.s2.max(d.native), 1),
    ]
}

fn head_rows(g: &OriginalVerifyGeometry) -> [SpanRow; 8] {
    let t = g.max_t;
    [
        ("head_mixed", t * g.n, 4),
        ("head_inj", g.hc, 4),
        ("sh_bf16", t * g.n, 2),
        ("sh_gate", t * g.ff, 4),
        ("sh_up", t * g.ff, 4),
        ("sh_g", t + 4, 4),
        ("head_logits", t * g.vocabulary, 4),
        ("hist_snap", t * 9 * g.hc * g.n, 4),
    ]
}

fn mapped_bytes(g: &OriginalVerifyGeometry, plan_i32: usize) -> [usize; 15] {
    let t = g.max_t;
    [
        t * 4,
        t * 4 * 4,
        t * (g.heads + g.kv_heads + g.index_heads) * 4,
        (2 + t) * 4 + 16,
        t * g.n * 4,
        t * 4 + 16,
        t * g.n * 4,
        t * g.k * 4,
        t * g.k * 4,
        64,
        64,
        64,
        64,
        t * g.k * g.n * 4,
        plan_i32 * 4 * 2 + 64,
    ]
}

#[cfg(test)]
mod staging_tests;
