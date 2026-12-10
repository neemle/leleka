//! The pure planning half of the window producers (child of `original_verify`).
//!
//! `Planner` turns one `WindowOps` call into the kernel launches of `Verifier::record_window`
//! (`Vec<Launch>`) from the arena map, the window geometry, the process-wide policy and a
//! `WindowWeights` source. The real `OriginalVerifyWindowOps` submits those launches on the
//! capture stream; the tests run the whole recorder through `PlanOps` (no driver) to pin
//! the complete launch order of a window against verify.cpp.
use super::OriginalVerifyGeometry;
use super::combine_head::{self, CombineHeadKernels, CombineSite};
use super::gr::{self, GrConfig, HcAddrs, HeadAddrs, PleAddrs, PleConfig};
use super::kernels::{ArenaMap, Launch};
use super::moe::{self, MoeKnobs, MoeLayerAddrs, OriginalVerifyExpertFormats};
use super::proj::{self, GdnProjectionAddrs, QsaProjectionAddrs};
use super::qsa::{QsaLayerAddrs, QsaRope, QsaWindow, fused_prelude::IndexImage};
use super::window_plan::{gdn_index, qsa_index};
use super::window_record::{ExpertTier, HcHalf, Projection, QuantSource, Rows, WindowPolicy};
use crate::{Error, Result};

/// Where the planners read model weights and fixed state addresses from. The real source is the
/// window resource aggregate (validated bindings); tests supply synthetic addresses.
pub(crate) trait WindowWeights {
    /// `attn_qkv` / `attn_gate` / `ssm_out` of GDN layer `gdn` (0..36).
    fn gdn_projections(&self, gdn: usize) -> Result<GdnProjectionAddrs>;
    /// `attn_k` / `attn_v` / `attn_q` / `attn_output` of QSA layer `q` (0..12).
    fn qsa_projections(&self, q: usize) -> Result<QsaProjectionAddrs>;
    fn hc(&self, layer: usize, half: HcHalf) -> Result<HcAddrs>;
    fn head(&self) -> Result<HeadAddrs>;
    /// `None` when the model has no PLE block.
    fn ple(&self) -> Result<Option<PleAddrs>>;
    /// Norm / indexer weights plus the fixed KV and index addresses of QSA layer `q`.
    fn qsa(&self, q: usize) -> Result<QsaLayerAddrs>;
    fn rope(&self) -> Result<QsaRope>;
    fn moe(&self, layer: usize) -> Result<MoeLayerAddrs>;
    fn expert_formats(&self) -> Result<&OriginalVerifyExpertFormats>;
}

pub(crate) struct Planner<'p> {
    pub arena: &'p dyn ArenaMap,
    pub geo: OriginalVerifyGeometry,
    pub policy: WindowPolicy,
    pub gr: GrConfig,
    pub weights: &'p dyn WindowWeights,
    /// `LELEKA_SM120_COMBINE_VEC4` / `LELEKA_SM120_HEAD_MIX_MULTI` (off: the literal Original launches).
    pub combine_head: CombineHeadKernels,
}

impl<'p> Planner<'p> {
    pub(crate) fn new(
        arena: &'p dyn ArenaMap,
        geo: OriginalVerifyGeometry,
        policy: WindowPolicy,
        gr: GrConfig,
        weights: &'p dyn WindowWeights,
    ) -> Self {
        Self { arena, geo, policy, gr, weights, combine_head: CombineHeadKernels::default() }
    }
    pub(crate) fn with_combine_head(mut self, combine_head: CombineHeadKernels) -> Self {
        self.combine_head = combine_head;
        self
    }
    pub(crate) fn moe_knobs_of(policy: &WindowPolicy) -> MoeKnobs {
        MoeKnobs {
            native_router: policy.native_router,
            native_combine: policy.native_combine,
            native_experts: policy.native_experts,
            native_bf16: policy.native_bf16,
            native_bf16_extra: policy.native_bf16_extra,
            dispatch: policy.dispatch,
            gu_swiglu: policy.gu_swiglu,
        }
    }
    fn moe_knobs(&self) -> MoeKnobs {
        Self::moe_knobs_of(&self.policy)
    }
    fn ple_config(&self) -> PleConfig {
        PleConfig {
            native_value_bf16: self.policy.native_ple,
            native_postops: self.policy.native_ple,
            dispatch: self.policy.dispatch,
        }
    }
    /// The arena, geometry and GR configuration the GR planners read.
    fn gr_window(&self) -> gr::GrWindow<'_> {
        gr::GrWindow { arena: self.arena, geo: &self.geo, cfg: &self.gr }
    }
    fn qsa_window(&self) -> Result<QsaWindow<'p>> {
        QsaWindow::new(self.arena, self.geo, self.policy.qsa, self.weights.rope()?)
    }

    // ---- GR
    pub(crate) fn hc_read(&self, layer: usize, half: HcHalf, apply: bool, rows: Rows) -> Result<Vec<Launch>> {
        let w = self.weights.hc(layer, half)?;
        gr::plan_hc_read_launches(self.gr_window(), &w, half, apply, rows)
    }
    pub(crate) fn final_write(&self, rows: Rows) -> Result<Vec<Launch>> {
        gr::plan_final_write(self.arena, &self.geo, &self.gr, rows)
    }
    /// The per-token `lm_head_mix` launches writing the head rows' `mixed` buffer at `mixed_out_base`.
    pub(crate) fn head_mix(&self, mixed_out_base: u64, rows: usize) -> Result<Vec<Launch>> {
        let w = self.weights.head()?;
        if self.combine_head.head_mix_multi {
            return gr::plan_head_mix_multi(self.gr_window(), &w, mixed_out_base, rows);
        }
        gr::plan_head_mix(self.gr_window(), &w, mixed_out_base, rows)
    }
    /// One entry per window row: that row's launches, to be followed by the PLE history snapshot copy of the row.
    pub(crate) fn ple_layer1(&self, rows: Rows) -> Result<Vec<(usize, Vec<Launch>)>> {
        let ple = self.weights.ple()?.ok_or(Error::InvalidDriverValue(
            "Original verifier producer unbound: ple_layer1: the model has a PLE block but no PLE weights are attached",
        ))?;
        gr::plan_ple_layer1(self.gr_window(), &self.ple_config(), &ple, rows)
    }

    // ---- projections
    pub(crate) fn quantize_q8_1(&self, source: QuantSource, rows: Rows) -> Result<Vec<Launch>> {
        Ok(vec![proj::plan_window_quantize(self.arena, &self.geo, source, rows)?])
    }
    pub(crate) fn mmvq(&self, layer: usize, projection: Projection, rows: Rows) -> Result<Vec<Launch>> {
        let weight = match projection {
            Projection::GdnQkv | Projection::GdnGate | Projection::GdnOut => {
                let g = gdn_index(layer).ok_or(Error::InvalidQwenShape)?;
                self.weights.gdn_projections(g)?.get(projection)?
            }
            Projection::QsaK | Projection::QsaV | Projection::QsaQ | Projection::QsaOut => {
                let q = qsa_index(layer).ok_or(Error::InvalidQwenShape)?;
                self.weights.qsa_projections(q)?.get(projection)?
            }
        };
        Ok(vec![proj::plan_window_mmvq(
            self.arena,
            &self.geo,
            proj::WindowProjectionSite { layer, projection, rows },
            &weight,
            self.policy.dispatch,
        )?])
    }

    // ---- QSA (all take the QSA layer index)
    pub(crate) fn qsa_index_k(&self, q: usize, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        self.qsa_window()?.index_k(q, &self.weights.qsa(q)?, rows, batched)
    }
    pub(crate) fn qsa_k_norm_rope(&self, q: usize, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        self.qsa_window()?.k_norm_rope(q, &self.weights.qsa(q)?, rows, batched)
    }
    pub(crate) fn qsa_kv_append(&self, q: usize, rows: Rows) -> Result<Vec<Launch>> {
        self.qsa_window()?.kv_append(q, &self.weights.qsa(q)?, rows)
    }
    /// `LELEKA_SM120_FUSED_QSA_PRELUDE`: the layer's tail snapshot and indexer append rows as one launch.
    pub(crate) fn qsa_index_rows(&self, q: usize, rows: Rows, image: &IndexImage) -> Result<Vec<Launch>> {
        Ok(vec![self.qsa_window()?.index_rows(q, image, rows)?])
    }
    pub(crate) fn qsa_q_path(&self, q: usize, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        self.qsa_window()?.q_path(q, &self.weights.qsa(q)?, rows, batched)
    }
    pub(crate) fn qsa_index_q_path(&self, q: usize, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        self.qsa_window()?.index_q_path(q, &self.weights.qsa(q)?, rows, batched)
    }
    pub(crate) fn qsa_block_scores_topk(&self, q: usize, rows: Rows) -> Result<Vec<Launch>> {
        self.qsa_window()?.block_scores_topk(q, &self.weights.qsa(q)?, rows)
    }
    pub(crate) fn qsa_kv_resolve(&self, q: usize, rows: Rows) -> Result<Vec<Launch>> {
        self.qsa_window()?.kv_resolve(q, &self.weights.qsa(q)?, rows)
    }
    pub(crate) fn qsa_decode_attention(&self, q: usize, rows: Rows) -> Result<Vec<Launch>> {
        self.qsa_window()?.decode_attention(q, &self.weights.qsa(q)?, rows)
    }
    pub(crate) fn qsa_gate(&self, q: usize, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        self.qsa_window()?.gate(q, rows, batched)
    }

    // ---- FFN
    pub(crate) fn router(&self, layer: usize, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        let w = self.weights.moe(layer)?;
        moe::plan_router(self.arena, &self.geo, &self.moe_knobs(), w.router, moe::BatchedRows::new(rows, batched))
    }
    pub(crate) fn shared_expert(&self, layer: usize, rows: Rows, dec_batch: bool) -> Result<Vec<Launch>> {
        let w = self.weights.moe(layer)?;
        moe::plan_shared_expert(self.arena, &self.geo, &self.moe_knobs(), &w, moe::BatchedRows::new(rows, dec_batch))
    }
    pub(crate) fn quantize_expert_input(&self, rows: Rows) -> Result<Vec<Launch>> {
        moe::plan_quantize_expert_input(self.arena, &self.geo, &self.moe_knobs(), rows)
    }
    pub(crate) fn expert_groups(&self, layer: usize, rows: Rows, tier: ExpertTier) -> Result<Vec<Launch>> {
        moe::plan_expert_groups(
            self.arena,
            &self.geo,
            &self.moe_knobs(),
            self.weights.expert_formats()?,
            moe::ExpertGroupSite { layer, rows, tier, down_sub16: self.policy.ffn.down_sub16 },
        )
    }
    pub(crate) fn hit_add(&self, rows: Rows) -> Result<Vec<Launch>> {
        moe::plan_hit_add(self.arena, &self.geo, rows)
    }
    pub(crate) fn combine(&self, rows: Rows, batched: bool) -> Result<Vec<Launch>> {
        let knobs = self.moe_knobs();
        if self.policy.resident_only {
            // every routed product is a VRAM hit: the combine reads them where the groups wrote them
            return moe::plan_combine_from(self.arena, &self.geo, &knobs, (rows, batched), "hit_out");
        }
        if self.combine_head.combine_vec4 {
            let site = CombineSite { rows, batched, native_combine: knobs.native_combine };
            if let Some(launches) = combine_head::plan_combine_vec4(self.arena, &self.geo, site)? {
                return Ok(launches);
            }
        }
        moe::plan_combine(self.arena, &self.geo, &knobs, rows, batched)
    }
}

#[cfg(test)]
#[path = "../original_verify_window_planner/tests.rs"]
mod tests;
