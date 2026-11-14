//! Building the memory `Plan` for a context length: the per-token and per-slot byte costs, the pool overflow check,
//! `cli_pool` and the engine's resident estimate.
//! A file of its own so the arithmetic of one plan can be read apart from the geometry types.

use super::{
    Costs, EngineResidentEstimate, Geometry, KvFormat, KvShapes, Plan, PlanError, R, add, does_not_close,
    kv_pool_bytes, mul, vram_pool_bytes,
};

/// The refusal when the KV and fixed bytes of `max_context` exceed the VRAM pool.
fn over_pool(max_context: u64, need: u64, pool: u64) -> R<Plan> {
    does_not_close(format!("max-context {max_context} needs {need} B of the {pool} B VRAM pool; reduce --max-context"))
}

pub(super) fn plan_with_per_token(max_context: u64, per_token: u64, c: &Costs, pool: u64) -> R<Plan> {
    if c.expert_blob == 0 {
        return Err(PlanError::Geometry("expert_blob must be non-zero"));
    }
    let kv_bytes = mul(per_token, max_context)?;
    let dram_experts = add(c.dense_bytes, c.embd_bytes)?;
    let fixed = add(add(add(dram_experts, c.mtp_bytes)?, c.workspace_bytes)?, c.state_bytes)?;
    let need = add(kv_bytes, fixed)?;
    if need > pool {
        return over_pool(max_context, need, pool);
    }
    let cache_bytes = pool - need;
    let cache_slots = cache_bytes / c.expert_blob;
    let vram_used = pool - cache_bytes % c.expert_blob;
    if cache_slots == 0 {
        return does_not_close(format!("no room for even one expert cache slot at max-context {max_context}"));
    }
    Ok(Plan {
        max_context,
        kv_bytes,
        state_bytes: c.state_bytes,
        cache_bytes,
        cache_slots,
        vram_budget: pool,
        vram_used,
        dram_experts,
        notes: Vec::new(),
    })
}

/// The pool derivation of `plan_main.cpp`: free VRAM less the resident dense and embedding bytes, and a
/// derived 0 falls back to [`vram_pool_bytes`] (`pool ? pool : strata::plan::vram_pool_bytes()`).
/// `--pool B` in the CLI assigns `free_vram` and so goes through this too.
pub fn cli_pool(free_vram: u64, c: &Costs) -> R<u64> {
    let resident = add(c.dense_bytes, c.embd_bytes)?;
    let pool = free_vram.saturating_sub(resident);
    Ok(if pool != 0 { pool } else { vram_pool_bytes() })
}

impl Plan {
    /// plan.hpp `to_string`, byte for byte (`std::to_string(double)` is `%f`).
    pub fn to_text(&self) -> String {
        let gb = |b: u64| format!("{:.6}", b as f64 / 1e9);
        let mut s = String::new();
        s += &format!("memory plan  --max-context {}\n", self.max_context);
        s += &format!("  KV + indexer keys   {} GB\n", gb(self.kv_bytes));
        s += &format!(
            "  recurrent state     {} GB  (GDN recurrence + conv history, NOT evictable)\n",
            gb(self.state_bytes)
        );
        s += &format!(
            "  expert cache        {} GB  ({} slots of 1,382,400 B)\n",
            gb(self.cache_bytes),
            self.cache_slots
        );
        s += &format!("  VRAM pool           {} GB\n", gb(self.vram_budget));
        s += &format!("  expert arena (DRAM) {} GB\n", gb(self.dram_experts));
        for n in &self.notes {
            s += &format!("  note: {n}\n");
        }
        s
    }
}

/// Bytes of the fp32 indexer key store of one layer of one slot.
fn indexer_layer_bytes(g: &Geometry, ctx_per_slot: u64) -> R<u64> {
    let key = g.indexer_key_dim;
    let pooled_rows = ctx_per_slot / g.qsa_block + 2;
    let head = mul(mul(g.qsa_block - 1, key)?, 4)?;
    let current = mul(key, 4)?;
    let pooled = mul(mul(pooled_rows, key)?, 4)?;
    add(add(head, current)?, pooled)
}

/// Bytes of the rope cos/sin table of one slot (0 when the stock model needs none).
fn rope_slot_bytes(ctx_per_slot: u64, rope_n_rot: Option<u64>) -> R<u64> {
    match rope_n_rot {
        Some(n) => mul(mul(ctx_per_slot, n / 2)?, 8),
        None => Ok(0),
    }
}

/// Per slot: `[KV pools, page tables, indexer stores, rope table]`.
fn per_slot_bytes(g: &Geometry, fmt: KvFormat, ctx_per_slot: u64, rope_n_rot: Option<u64>) -> R<[u64; 4]> {
    let s = KvShapes::from_geometry(g);
    let pages = ctx_per_slot.div_ceil(s.page_size);
    let layers = g.n_qsa_layers;
    let kv_layer = kv_pool_bytes(&s, pages, fmt)?;
    let idx_layer = indexer_layer_bytes(g, ctx_per_slot)?;
    let rope = rope_slot_bytes(ctx_per_slot, rope_n_rot)?;
    Ok([mul(layers, kv_layer)?, mul(layers, mul(pages, 4)?)?, mul(layers, idx_layer)?, rope])
}

/// `slots` independent sequence states of `ctx_per_slot` cells each; one rope table per state when
/// `rope_table_per_slot` is `Some(n_rot)` (the table is shared across layers by `share_rope`).
pub fn engine_resident_estimate(
    g: &Geometry,
    fmt: KvFormat,
    slots: u64,
    ctx_per_slot: u64,
    rope_n_rot: Option<u64>,
) -> R<EngineResidentEstimate> {
    g.validate()?;
    let per_slot = per_slot_bytes(g, fmt, ctx_per_slot, rope_n_rot)?;
    let [kv_pools, page_tables, indexer_stores, rope_tables] =
        [mul(slots, per_slot[0])?, mul(slots, per_slot[1])?, mul(slots, per_slot[2])?, mul(slots, per_slot[3])?];
    let total = add(add(add(kv_pools, page_tables)?, indexer_stores)?, rope_tables)?;
    Ok(EngineResidentEstimate { kv_pools, page_tables, indexer_stores, rope_tables, total })
}
