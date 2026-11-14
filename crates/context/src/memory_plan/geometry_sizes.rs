//! `Geometry` and `Costs` defaults and validation, `KvFormat` names and parsing, the `PlanError` text, and the byte-
//! size arithmetic for state and K/V (`state_bytes`, `kv_bytes_per_token_int8`).
//! Apart from `per_token_plan`, which uses these sizes to build a plan.

use super::{
    BLOCK_Q4_0_BYTES, Costs, Geometry, KV_Q8_GROUP, KvFormat, KvShapes, Plan, PlanError, QK4_0, R, fmt,
    plan_with_per_token,
};

impl Default for Geometry {
    fn default() -> Self {
        Self {
            n_layers: 48,
            n_qsa_layers: 12,
            n_kv_heads: 2,
            head_dim: 256,
            kv_group: 64,
            qsa_block: 4,
            indexer_q_heads: 4,
            indexer_key_heads: 1,
            indexer_key_dim: 128,
            ssm_state_size: 128,
            ssm_v_heads: 48,
            ssm_d_conv: 4,
            ssm_conv_channels: 10240,
        }
    }
}

impl Geometry {
    pub fn n_gdn_layers(&self) -> Result<u64, PlanError> {
        self.n_layers.checked_sub(self.n_qsa_layers).ok_or(PlanError::Geometry("n_qsa_layers exceeds n_layers"))
    }

    /// Rejects values that would divide by zero or underflow in the Original's integer arithmetic.
    pub fn validate(&self) -> Result<(), PlanError> {
        self.n_gdn_layers()?;
        if self.kv_group == 0 || self.qsa_block == 0 || self.ssm_d_conv == 0 {
            return Err(PlanError::Geometry("kv_group, qsa_block and ssm_d_conv must be non-zero"));
        }
        Ok(())
    }
}

impl Default for Costs {
    fn default() -> Self {
        Self { expert_blob: 1_382_400, dense_bytes: 0, embd_bytes: 0, mtp_bytes: 0, workspace_bytes: 0, state_bytes: 0 }
    }
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DoesNotClose(w) => f.write_str(w),
            Self::Overflow => f.write_str("memory-plan arithmetic overflowed u64"),
            Self::Geometry(w) => write!(f, "invalid geometry: {w}"),
        }
    }
}

impl std::error::Error for PlanError {}

pub(super) fn mul(a: u64, b: u64) -> R<u64> {
    a.checked_mul(b).ok_or(PlanError::Overflow)
}
pub(super) fn add(a: u64, b: u64) -> R<u64> {
    a.checked_add(b).ok_or(PlanError::Overflow)
}

/// GDN recurrence + conv history, bytes per sequence (plan.hpp `state_bytes`).
pub fn state_bytes(g: &Geometry) -> R<u64> {
    g.validate()?;
    let recurrence = mul(mul(mul(g.ssm_state_size, g.ssm_v_heads)?, g.ssm_state_size)?, 4)?;
    let conv = mul(mul(g.ssm_d_conv - 1, g.ssm_conv_channels)?, 4)?;
    mul(g.n_gdn_layers()?, add(recurrence, conv)?)
}

/// INT8 KV + indexer keys, bytes per token (plan.hpp `kv_bytes_per_token`), literal.
pub fn kv_bytes_per_token_int8(g: &Geometry) -> R<u64> {
    g.validate()?;
    let kv_elems = mul(mul(2, g.n_kv_heads)?, g.head_dim)?;
    let kv_scales = mul(kv_elems / g.kv_group, 2)?;
    let per_layer = add(kv_elems, kv_scales)?;
    let idx_layer = mul(g.indexer_key_heads, g.indexer_key_dim)? / g.qsa_block;
    mul(g.n_qsa_layers, add(per_layer, idx_layer)?)
}

/// The VRAM budget the KV cache and the expert cache share (plan.hpp `vram_pool_bytes`).
pub const fn vram_pool_bytes() -> u64 {
    5_943_000_000
}

impl KvFormat {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::Q4_0 => "q4_0",
            Self::K8V4 => "k8v4",
            Self::Int8Keyless => "int8-keyless",
        }
    }
    /// `--kv` spellings of `generate.cpp` (`q4` is accepted as `q4_0`). The keyless mode has no `--kv` name.
    pub fn parse_cli(s: &str) -> Option<Self> {
        match s {
            "fp16" => Some(Self::Fp16),
            "int8" => Some(Self::Int8),
            "q4_0" | "q4" => Some(Self::Q4_0),
            "k8v4" => Some(Self::K8V4),
            _ => None,
        }
    }
    pub fn is_experimental(self) -> bool {
        self == Self::Int8Keyless
    }
}

impl KvShapes {
    pub fn real() -> Self {
        Self { n_head_kv: 2, head_dim: 256, page_size: 4 }
    }
    pub fn from_geometry(g: &Geometry) -> Self {
        Self { n_head_kv: g.n_kv_heads, head_dim: g.head_dim, page_size: 4 }
    }
    pub(super) fn validate(&self, fmt: KvFormat) -> R<()> {
        if self.page_size == 0 {
            return Err(PlanError::Geometry("page_size must be non-zero"));
        }
        if fmt != KvFormat::Fp16 && !self.head_dim.is_multiple_of(KV_Q8_GROUP) {
            return Err(PlanError::Geometry("quantised KV needs head_dim to be a multiple of 64"));
        }
        Ok(())
    }
}

pub(super) fn q8_bytes_per_cell(s: &KvShapes) -> R<u64> {
    add(mul(mul(s.n_head_kv, s.head_dim)?, 2)?, mul(mul(s.n_head_kv, s.head_dim / KV_Q8_GROUP)?, 4)?)
}
pub(super) fn q4_bytes_per_head(head_dim: u64) -> R<u64> {
    mul(head_dim / QK4_0, BLOCK_Q4_0_BYTES)
}

fn fp16_bytes_per_cell(s: &KvShapes) -> R<u64> {
    mul(mul(mul(s.n_head_kv, s.head_dim)?, 2)?, 2)
}
fn q4_bytes_per_cell(s: &KvShapes) -> R<u64> {
    mul(mul(s.n_head_kv, q4_bytes_per_head(s.head_dim)?)?, 2)
}
/// `layer.cpp` hybrid branch: INT8 keys, Q4_0 values.
fn k8v4_bytes_per_cell(s: &KvShapes) -> R<u64> {
    let rows = s.n_head_kv;
    add(
        add(mul(rows, s.head_dim)?, mul(mul(rows, s.head_dim / KV_Q8_GROUP)?, 2)?)?,
        mul(rows, q4_bytes_per_head(s.head_dim)?)?,
    )
}

/// Bytes per cell (one token, one QSA layer) of the K/V pool in `fmt`, without the pool's constant `+64`.
/// fp16: `n_head_kv * head_dim * 2 * 2`; INT8: kv_q8.hpp; Q4_0: kv_q4.hpp; K8V4: `layer.cpp` hybrid branch
/// (816 B/cell on the real shapes); keyless: INT8 / 2.
pub fn kv_cell_bytes(s: &KvShapes, fmt: KvFormat) -> R<u64> {
    s.validate(fmt)?;
    match fmt {
        KvFormat::Fp16 => fp16_bytes_per_cell(s),
        KvFormat::Int8 => q8_bytes_per_cell(s),
        KvFormat::Q4_0 => q4_bytes_per_cell(s),
        KvFormat::K8V4 => k8v4_bytes_per_cell(s),
        KvFormat::Int8Keyless => Ok(q8_bytes_per_cell(s)? / 2),
    }
}

/// `layer.cpp::kv_pool_bytes` for one QSA layer: `pages` pages of `page_size` cells, fully resident.
/// Includes the Original's `+64` slack for every format except fp16 (which has none).
pub fn kv_pool_bytes(s: &KvShapes, pages: u64, fmt: KvFormat) -> R<u64> {
    let cells = mul(pages, s.page_size)?;
    let body = mul(cells, kv_cell_bytes(s, fmt)?)?;
    match fmt {
        KvFormat::Fp16 => Ok(body),
        _ => add(body, 64),
    }
}

/// KV + indexer-key bytes per token over all QSA layers for `fmt`, with plan.hpp's indexer term.
/// For [`KvFormat::Int8`] this equals [`kv_bytes_per_token_int8`] (tested).
pub fn kv_bytes_per_token(g: &Geometry, fmt: KvFormat) -> R<u64> {
    g.validate()?;
    let cell = kv_cell_bytes(&KvShapes::from_geometry(g), fmt)?;
    let idx_layer = mul(g.indexer_key_heads, g.indexer_key_dim)? / g.qsa_block;
    mul(g.n_qsa_layers, add(cell, idx_layer)?)
}

pub(super) fn does_not_close<T>(msg: String) -> R<T> {
    Err(PlanError::DoesNotClose(msg))
}

/// plan.hpp `make_plan` with INT8 KV, literal. Identical to the `strata-plan` CLI for the same inputs.
pub fn make_plan(max_context: u64, g: &Geometry, c: &Costs, pool: u64) -> R<Plan> {
    plan_with_per_token(max_context, kv_bytes_per_token_int8(g)?, c, pool)
}

/// EXTENSION: `make_plan` with another KV format's bytes per token. `Int8` reproduces [`make_plan`].
pub fn make_plan_with_format(max_context: u64, g: &Geometry, fmt: KvFormat, c: &Costs, pool: u64) -> R<Plan> {
    plan_with_per_token(max_context, kv_bytes_per_token(g, fmt)?, c, pool)
}
