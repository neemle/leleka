//! Literal Verifier::init count/carve. Spans describe bytes, never completion.
use crate::{Error, Result};
#[derive(Clone, Copy, Debug)]
pub struct OriginalVerifyGeometry {
    pub max_t: usize,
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
impl OriginalVerifyGeometry {
    pub fn validate(self) -> Result<()> {
        if !(2..=8).contains(&self.max_t)
            || self.n != 2560
            || self.hc != 4
            || self.lr != 320
            || self.ff != 640
            || self.experts != 512
            || self.k != 10
            || self.channels != 10240
            || self.value_heads != 48
            || self.key_heads != 16
            || self.heads != 24
            || self.kv_heads != 2
            || self.head_dim != 256
            || self.index_heads != 4
            || self.index_dim != 128
            || self.index_block != 4
            || self.selection != 2051
            || self.max_cells < self.max_t
            || self.max_cells > crate::MAX_CONTEXT_CELLS
            || self.max_cells % 4 != 0
            || self.vocabulary == 0
            || self.vocabulary > i32::MAX as usize
            || self.max_expert_blob == 0
            || self.max_expert_blob > 8 * 1024 * 1024
            || self.max_expert_blob % 16 != 0
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
}
impl OriginalVerifyLayout {
    pub fn new(g: OriginalVerifyGeometry) -> Result<Self> {
        g.validate()?;
        let t = g.max_t;
        let cap = t * g.k;
        let ptr_off = align(4 + (cap + 1) + cap + cap, 2)?;
        let plan_i32 = add(add(ptr_off, 4 * cap)?, cap + 2)?;
        let max_in = g.n.max(g.value_heads * 128).max(g.heads * g.head_dim);
        let scratch_floats = add(mul(g.selection.div_ceil(64), g.heads * (g.head_dim + 2))?, 64)?;
        let max_blocks = g.max_cells / g.index_block + 2;
        let s2 = add(
            add(align(cap * 2 * g.ff * 4, 16)?, align(cap * (g.ff / 32) * 34, 16)?)?,
            add(2 * align(cap * (g.ff / 32) * 4, 16)?, align(g.n / 32 * 4, 16)?)?,
        )?;
        let native = add(3 * align(cap * g.ff * 4, 256)?, align(cap * (g.ff / 32) * 36, 256)?)?;
        let mut spans = Vec::new();
        spans.try_reserve_exact(64).map_err(|_| Error::HostAllocation)?;
        let mut used = 0usize;
        let mut take = |name, count, width| -> Result<()> {
            let bytes = mul(count, width)?;
            let offset = align(used, 256)?;
            used = add(offset, bytes)?;
            spans.push(OriginalVerifySpan { name, offset, bytes });
            Ok(())
        };
        for (name, count, width) in [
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
            ("qkv_L", 36 * t * g.channels, 4),
            ("h_L", 36 * t * g.channels, 4),
            ("gate_L", 36 * t * g.value_heads, 4),
            ("beta_L", 36 * t * g.value_heads, 4),
            ("z", t * g.value_heads * 128, 4),
            ("y", t * g.value_heads * 128, 4),
            ("y_dummy", t * g.value_heads * 128, 4),
            ("qfull", t * g.heads * 2 * g.head_dim, 4),
            ("qcur", t * g.heads * g.head_dim, 4),
            ("kcur", t * g.kv_heads * g.head_dim, 4),
            ("vcur", t * g.kv_heads * g.head_dim, 4),
            ("idx_raw_L", 12 * t * g.index_dim, 4),
            ("qidx", t * g.index_heads * g.index_dim, 4),
            ("scores", t * max_blocks, 4),
            ("sel", t * g.selection, 4),
            ("attn", t * g.heads * g.head_dim, 4),
            ("attn32", t * g.heads * g.head_dim, 4),
            ("attn_scratch", t * scratch_floats, 4),
            ("tail_snap", 12 * (g.index_block - 1) * g.index_dim, 4),
            ("logits", t * g.experts, 4),
            ("w", t * g.k, 4),
            ("ids", t * g.k, 4),
            ("shared", t * g.n, 4),
            ("parts", t * g.k * g.n, 4),
            ("hit_out", t * g.k * g.n, 4),
            ("hit_slot", t * g.k, 4),
            ("hit_dst", t * g.k, 4),
            ("hit_count", 4, 4),
            ("plan", 2 * (plan_i32 + 16), 4),
            ("staging", 16 * g.max_expert_blob, 1),
            ("hit_xq", t * (g.n / 32) * 34, 1),
            ("hit_xs", t * (g.n / 32), 4),
            ("nat_xq", t * (g.n / 32) * 36, 1),
            ("hit_scratch", s2.max(native), 1),
            ("head_mixed", t * g.n, 4),
            ("head_inj", g.hc, 4),
            ("sh_bf16", t * g.n, 2),
            ("sh_gate", t * g.ff, 4),
            ("sh_up", t * g.ff, 4),
            ("sh_g", t + 4, 4),
            ("head_logits", t * g.vocabulary, 4),
            ("hist_snap", t * 9 * g.hc * g.n, 4),
        ] {
            take(name, count, width)?;
        }
        if std::env::var_os("LELEKA_TRACE_LADDER").is_some() {
            take("dbg_ladder", 96 * t * g.hc * g.n, 4)?;
        }
        drop(take);
        let mapped_bytes = [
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
        ];
        Ok(Self { geometry: g, spans, bytes: align(used, 256)?, plan_i32, mapped_bytes })
    }
    pub fn span(&self, name: &str) -> Result<OriginalVerifySpan> {
        self.spans.iter().copied().find(|s| s.name == name).ok_or(Error::InvalidQwenShape)
    }
}
