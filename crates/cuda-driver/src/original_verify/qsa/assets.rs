//! QSA (quantized sparse attention) setup of the verifier window: sealed assets and shared-memory attributes, the
//! mode17 policy and its validation, RoPE constants, and the KV and weight bindings with their admission checks.

use super::{
    ATTENTION, ATTN_CHUNK, AssetSpec, CLUSTER, CLUSTER_ENTRIES, Context, DECODE_POSTOPS, Error, GATE, KV_APPEND,
    OriginalVerifyGeometry, OriginalVerifyQsaBinding, OriginalVerifyQsaKvBinding, OriginalVerifyQsaLayerWeights,
    OriginalVerifyQsaPolicy, QsaRope, QsaWeightAddrs, RESOLVER, Result, RopeCorrectionRange, SELECT, SPLIT, admit,
    handle, proj,
};

/// Every module a QSA producer may launch from; the lead preloads them before capture. The cluster module is not in
/// this list: it is loaded only when the policy asks for the cluster top-k (`cluster_assets`), since a card below sm_90
/// cannot load it.
pub(crate) fn assets() -> Vec<&'static AssetSpec> {
    vec![&proj::BF16, &DECODE_POSTOPS, &SPLIT, &KV_APPEND, &SELECT, &RESOLVER, &ATTENTION, &GATE]
}
/// The modules of the cluster top-k, when the policy uses it.
pub(crate) fn cluster_assets(policy: &OriginalVerifyQsaPolicy) -> Vec<&'static AssetSpec> {
    if policy.cluster_topk { vec![&CLUSTER] } else { Vec::new() }
}
/// The sm_120 decode attention module, when the policy uses it.
pub(crate) fn daily_assets(policy: &OriginalVerifyQsaPolicy) -> Vec<&'static AssetSpec> {
    if policy.attn_daily { vec![&super::super::sm120::ATTN_DAILY] } else { Vec::new() }
}

/// No QSA kernel needs more than the 48 KiB static shared memory (chunk kernel: 15.5 KiB, multi-query
/// scores: 16.5 KiB), so no `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE)` is required; the cluster top-k holds the keys
/// of ceil(max_blocks / 8) blocks in dynamic shared memory next to ~19 KiB of static, past the 48 KiB limit, and opts
/// in once here.
pub(crate) fn shared_attributes(
    policy: &OriginalVerifyQsaPolicy,
    g: &OriginalVerifyGeometry,
) -> Vec<(&'static AssetSpec, &'static str, usize)> {
    if policy.cluster_topk {
        vec![(&CLUSTER, CLUSTER_ENTRIES[0], crate::qsa_cluster::dynamic_smem(max_blocks(g)) as usize)]
    } else {
        Vec::new()
    }
}
impl OriginalVerifyQsaPolicy {
    pub const fn mode17() -> Self {
        Self {
            native_qsa: true,
            native_rope: true,
            kv_int8: true,
            kv_q4: false,
            kv_hybrid: false,
            kv_rot: false,
            without_key: false,
            trace: false,
            kv_streamed: true,
            scores_multi: true,
            cluster_topk: false,
            attn_daily: false,
            fused_prelude: false,
        }
    }
    /// Refuse every variant that has no genuine sealed owner, with its reason.
    pub fn validate(&self) -> Result<()> {
        if !self.native_qsa {
            return Err(refuse!("native QSA is off (rms_norm_weighted / qsa_gate_apply_f32 have no sealed owner)"));
        }
        if !self.native_rope {
            return Err(refuse!(
                "native RoPE is off (rope_neox_apply with the session cos/sin tables has no sealed owner)"
            ));
        }
        if self.kv_q4 || self.kv_hybrid || self.kv_rot {
            return Err(refuse!("q4 / K8V4 / rotated KV has no sealed append, fwht or attention owner"));
        }
        if !self.kv_int8 {
            return Err(refuse!("the FP16 KV pool has no sealed append or attention owner"));
        }
        if self.without_key {
            return Err(refuse!("keyless QSA (keyless_route_query, V-only attention) has no sealed owner"));
        }
        if self.trace {
            return Err(refuse!("the keyless trace copies are not part of the selected window"));
        }
        if !self.kv_streamed {
            return Err(refuse!("only the streamed KV state (resident pool + host copy + resolver) is owned"));
        }
        Ok(())
    }
}
impl QsaRope {
    /// The Original default: identity scaling at `freq_base` 1e7 (`powf(1e7f, -2/64)`).
    pub fn new(
        theta_scale: f32,
        freq_scale: f32,
        correction: RopeCorrectionRange,
        ext_factor: f32,
        mscale: f32,
    ) -> Result<Self> {
        let RopeCorrectionRange { low: corr_low, high: corr_high } = correction;
        for v in [theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale] {
            if !v.is_finite() {
                return Err(Error::InvalidQwenShape);
            }
        }
        if theta_scale <= 0.0 || freq_scale <= 0.0 || ext_factor < 0.0 || mscale <= 0.0 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Self { theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale })
    }
    /// From the journal's resolved Original constants. Table variants have no sealed kernel here.
    pub fn from_rope(rope: &crate::OriginalVerifyRope<'_>) -> Result<Self> {
        if rope.positions.is_some() {
            return Err(refuse!("an M-RoPE position table needs the mtab variant of native_rope (no sealed kernel)"));
        }
        if rope.angles.is_some() {
            return Err(refuse!("STRATA_ROPE_TABLE angles need native_rope apply<true> (no sealed kernel)"));
        }
        let correction = RopeCorrectionRange { low: rope.corr_low, high: rope.corr_high };
        Self::new(rope.theta_scale, rope.freq_scale, correction, rope.ext_factor, rope.magnitude)
    }
    /// The identity constants `(1, 0, 0, 0, 1)` the frozen RoPE PTX bakes.
    pub fn is_identity(&self) -> bool {
        self.freq_scale == 1.0
            && self.corr_low == 0.0
            && self.corr_high == 0.0
            && self.ext_factor == 0.0
            && self.mscale == 1.0
    }
}
impl OriginalVerifyQsaKvBinding {
    /// Read the fixed addresses of QSA layer `layer` from the retained journal (nothing is changed).
    pub(crate) fn from_journal(qsa: &crate::OriginalVerifyQsaJournal<'_>, layer: usize) -> Result<Self> {
        let a = qsa.window_addresses(layer)?;
        Ok(Self {
            resident: a.resident,
            table: a.table,
            host: a.host,
            resolver: a.resolver,
            slots: a.slots,
            pooled: a.pooled,
            pooled_bytes: a.pooled_bytes,
            dead: a.dead,
            dead_bytes: a.dead_bytes,
        })
    }
    /// Byte-exact structural admission against the window geometry.
    pub fn validate(&self, g: &OriginalVerifyGeometry) -> Result<()> {
        let all = self.resident.iter().chain(&self.host).chain(&self.resolver).chain([&self.pooled, &self.dead]);
        if all.clone().any(|&a| a == 0 || a % 16 != 0) {
            return Err(Error::InvalidQwenShape);
        }
        if self.table != self.resolver[0]
            || self.slots < leleka_context::geometry::RESOLVE_BLOCK
            || self.slots > i32::MAX as usize / 4
        {
            return Err(Error::InvalidQwenShape);
        }
        // pairwise distinct owners (the page table is the resolver's first word)
        let mut seen: Vec<u64> = all.copied().collect();
        seen.sort_unstable();
        if seen.windows(2).any(|w| w[0] == w[1]) {
            return Err(Error::OutputAliasesInput);
        }
        // The serving index image holds one pooled key row per completed block plus the partial one
        // (`pooled_rows() = max_cells / index_block + 1`); the scratch arrays use two more rows
        // (`max_blocks`) but they live in the arena, not in the index image.
        let pooled_need = (g.max_cells / g.index_block + 1) * g.index_dim * 4;
        if self.pooled_bytes < pooled_need || self.dead_bytes != g.index_dim * 4 {
            return Err(Error::ShapeMismatch { expected: pooled_need, actual: self.pooled_bytes });
        }
        Ok(())
    }
}
impl<'ctx> OriginalVerifyQsaBinding<'ctx> {
    pub fn new(
        context: &'ctx Context<'ctx>,
        geometry: OriginalVerifyGeometry,
        layers: Vec<OriginalVerifyQsaLayerWeights<'ctx>>,
    ) -> Result<Self> {
        geometry.validate()?;
        if layers.len() != geometry.qsa_layers() {
            return Err(Error::InvalidQwenShape);
        }
        let this = Self { context, geometry, layers };
        this.validate_context(context)?;
        Ok(this)
    }
    pub(super) fn sizes(g: &OriginalVerifyGeometry) -> [usize; 5] {
        [g.head_dim * 4, g.head_dim * 4, g.index_dim * 4, g.index_dim * g.n * 2, g.index_heads * g.index_dim * g.n * 2]
    }
    /// Context equality, exact byte sizes and pairwise disjoint weights for every QSA layer.
    pub fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(context, self.context) {
            return Err(Error::ContextMismatch);
        }
        let sizes = Self::sizes(&self.geometry);
        let mut spans = Vec::with_capacity(5 * self.layers.len());
        for w in &self.layers {
            let bufs = [&w.attn_q_norm, &w.attn_k_norm, &w.index_q_norm, &w.index_k_proj, &w.index_q_proj];
            for (b, bytes) in bufs.into_iter().zip(sizes) {
                admit(context, b, bytes)?;
                spans.push((handle(b)?, bytes));
            }
        }
        for (i, (a, an)) in spans.iter().enumerate() {
            if spans[i + 1..].iter().any(|(b, bn)| a.overlaps(*an, *b, *bn)) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    /// The admitted addresses of QSA layer `q` (`0..qsa_layers`).
    pub fn addrs(&self, q: usize) -> Result<QsaWeightAddrs> {
        let w = self.layers.get(q).ok_or(Error::InvalidQwenShape)?;
        let s = Self::sizes(&self.geometry);
        Ok(QsaWeightAddrs {
            q_norm: admit(self.context, &w.attn_q_norm, s[0])?,
            k_norm: admit(self.context, &w.attn_k_norm, s[1])?,
            index_q_norm: admit(self.context, &w.index_q_norm, s[2])?,
            index_k_proj: admit(self.context, &w.index_k_proj, s[3])?,
            index_q_proj: admit(self.context, &w.index_q_proj, s[4])?,
        })
    }
}

pub(super) fn max_blocks(g: &OriginalVerifyGeometry) -> usize {
    g.max_cells / g.index_block + 2
}
pub(super) fn scratch_floats(g: &OriginalVerifyGeometry) -> usize {
    g.selection.div_ceil(ATTN_CHUNK) * g.heads * (g.head_dim + 2) + 64
}
pub(super) fn declared_i32(v: usize) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::InvalidSize)
}
pub(super) fn grid_u32(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::InvalidSize)
}
