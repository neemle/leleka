//! Mode17 values of the Original serve path, derived once from the model binding and the serving
//! context. Everything here is configuration, never a certificate: each value names the line of the
//! Original it mirrors, so a hardware run can diff them against the CLI it is compared with.
use super::contract::{Error, Result};
use crate::model_binding::weight_binding::{ModelBinding, MoeMatrixRole};
use crate::settings::EnvSource;
use leleka_cuda_driver::{
    Dims, DraftKvPolicy, OriginalMtpFullPolicy, OriginalMtpGrVariant, OriginalMtpScalarPolicy,
    OriginalVerifyExpertLayout, OriginalVerifyExtent, OriginalVerifyGeometry, OriginalVerifyRope, PrefillKvStage,
    PrefillLayoutOptions, SamplerParams, SamplerPath,
};

/// `n_rot` of the QSA layers (`QsaShapes::n_rot`).
const N_ROT: f32 = 64.0;
/// `kVerifyMaxT`.
pub(in crate::qwen_forward) const VERIFY_MAX_T: usize = 8;

/// `LELEKA_FOOTPRINT_LEGACY=1` restores the two device allocations the serve path holds without ever reading them
/// (claude/slots-footprint2):
/// the pinned MTP pack's expert bank next to the RT-directory copy (675 MiB, `MoeWeightCache::new_with_mtp_experts`)
/// and the legacy host-canonical
/// QSA index-key mirror (12 x 32 MiB, `QsaIndexKeyCache`). The switch exists as the A/B baseline and as a rollback; the
/// default is OFF (not held).
pub(in crate::qwen_forward) fn legacy_footprint(settings: &crate::settings::Settings) -> bool {
    settings.kv.footprint_legacy
}
#[cfg(test)]
fn legacy_footprint_from(value: Option<&str>) -> bool {
    crate::settings::trimmed_text_is_one_of(value, &crate::settings::FOOTPRINT_LEGACY_ON)
}
/// Whether the MoE cache uploads the pinned MTP pack's expert bank: only when the draft layer is NOT loaded from an RT
/// directory (the pack-driven draft
/// reads it) or the legacy footprint is asked for.
pub(in crate::qwen_forward) fn mtp_pack_experts_needed(
    rt_directory_set: bool,
    settings: &crate::settings::Settings,
) -> bool {
    !rt_directory_set || legacy_footprint(settings)
}

/// Per-layer routed-expert byte sizes (one expert's gate, up and down matrices), the quantities the
/// Original sizes its expert blobs, staging ring and grouped MMQ buffers from
/// (`expert_layout().blob_bytes(l)`, `mmq::matrix_bytes(gt, 2 * n_ff, N)`, `matrix_bytes(dt, N, n_ff)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::qwen_forward) struct ExpertBlobSizes {
    /// The widths of the model these experts belong to.
    model: Dims,
    blob: Vec<usize>,
    /// Gate, up and down bytes of one expert per layer.
    roles: Vec<[usize; 3]>,
    gate_up_max: usize,
    down_max: usize,
    max_blob: usize,
}
impl ExpertBlobSizes {
    /// `roles` is the gate, up and down bytes of one expert of every layer of `model`.
    pub(in crate::qwen_forward) fn from_layer_bytes(model: Dims, roles: Vec<[usize; 3]>) -> Result<Self> {
        if roles.len() != model.layers {
            return Err(Error::InvalidDimension);
        }
        let mut blob = Vec::new();
        blob.try_reserve_exact(roles.len()).map_err(|_| Error::InputAllocation)?;
        let (mut gate_up_max, mut down_max) = (0usize, 0usize);
        for &sizes in &roles {
            let (gate_up, bytes) = expert_bytes(sizes)?;
            blob.push(bytes);
            gate_up_max = gate_up_max.max(gate_up);
            down_max = down_max.max(sizes[2]);
        }
        let max_blob = *blob.iter().max().ok_or(Error::InvalidDimension)?;
        Ok(Self { model, blob, roles, gate_up_max, down_max, max_blob })
    }
    /// From the binding's own expert descriptors (expert 0 of each layer; every expert of a layer has the
    /// same shape and type).
    pub(in crate::qwen_forward) fn from_binding(binding: &ModelBinding) -> Result<Self> {
        let model = model_dims(binding)?;
        let mut roles = vec![[0usize; 3]; model.layers];
        for (layer, sizes) in roles.iter_mut().enumerate() {
            for (slot, role) in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down].into_iter().enumerate() {
                let d = binding.moe_preload_descriptor(layer as u32, 0, role).map_err(|_| Error::IdentityMismatch)?;
                if d.layer != layer as u32 || d.expert != Some(0) {
                    return Err(Error::IdentityMismatch);
                }
                sizes[slot] = d.bytes;
            }
        }
        Self::from_layer_bytes(model, roles)
    }
    pub(in crate::qwen_forward) fn blob_bytes(&self, layer: usize) -> Option<usize> {
        self.blob.get(layer).copied()
    }
    pub(in crate::qwen_forward) fn max_blob(&self) -> usize {
        self.max_blob
    }
    pub(in crate::qwen_forward) fn gate_up_max(&self) -> usize {
        self.gate_up_max
    }
    pub(in crate::qwen_forward) fn down_max(&self) -> usize {
        self.down_max
    }
    /// The window's expert layout. The per-role spans are attached when they tile the blob exactly (16-byte spans):
    /// the PCIe copy kernel needs them; otherwise only the DMA path can stage.
    pub(in crate::qwen_forward) fn layout(&self) -> Result<OriginalVerifyExpertLayout> {
        let layout =
            OriginalVerifyExpertLayout::new(self.blob.clone(), self.max_blob).map_err(|_| Error::InvalidDimension)?;
        if self.spans_tile_blobs() {
            layout.with_role_bytes(self.roles.clone()).map_err(|_| Error::InvalidDimension)
        } else {
            Ok(layout)
        }
    }
    /// Every layer's gate/up/down lengths are whole 16-byte words summing to its blob (the copy kernel's precondition).
    pub(in crate::qwen_forward) fn spans_tile_blobs(&self) -> bool {
        self.roles
            .iter()
            .zip(&self.blob)
            .all(|(roles, &blob)| roles.iter().all(|b| b % 16 == 0) && roles.iter().sum::<usize>() == blob)
    }
}

/// Gate plus up bytes, and the whole 16-byte blob the verifier stages, of one expert of these gate, up and down sizes.
fn expert_bytes([gate, up, down]: [usize; 3]) -> Result<(usize, usize)> {
    let gate_up = gate.checked_add(up).ok_or(Error::Overflow)?;
    let total = gate_up.checked_add(down).ok_or(Error::Overflow)?;
    if gate == 0 || up == 0 || down == 0 {
        return Err(Error::InvalidDimension);
    }
    Ok((gate_up, total.checked_add(15).ok_or(Error::Overflow)? & !15))
}

/// The widths of the bound model, whose layers must be exactly those its kernel set was compiled for.
fn model_dims(binding: &ModelBinding) -> Result<Dims> {
    let dims = binding.serving().kernel_set.geometry.dims();
    if binding.layer_count() as usize != dims.layers {
        return Err(Error::InvalidDimension);
    }
    Ok(dims)
}

/// The routed experts' ggml types per layer (`expert_layout().fmt[l]`), from the binding's own expert
/// descriptors (expert 0 of each layer; every expert of a layer has the same shape and type). Gate and up
/// share one type, as the verifier's grouped expert kernels require.
pub(in crate::qwen_forward) fn expert_formats(
    binding: &ModelBinding,
) -> Result<leleka_cuda_driver::OriginalVerifyExpertFormats> {
    let model = model_dims(binding)?;
    let mut formats = vec![(0u32, 0u32); model.layers];
    for (layer, format) in formats.iter_mut().enumerate() {
        let layer = layer as u32;
        let kind = |role: MoeMatrixRole| -> Result<u32> {
            let d = binding.moe_preload_descriptor(layer, 0, role).map_err(|_| Error::IdentityMismatch)?;
            if d.layer != layer || d.expert != Some(0) {
                return Err(Error::IdentityMismatch);
            }
            Ok(d.raw_kind)
        };
        let (gate, up, down) = (kind(MoeMatrixRole::Gate)?, kind(MoeMatrixRole::Up)?, kind(MoeMatrixRole::Down)?);
        if gate != up {
            return Err(Error::Unsupported(super::contract::Stage::Executor));
        }
        *format = (gate, down);
    }
    leleka_cuda_driver::OriginalVerifyExpertFormats::new(formats, model.n, model.ff)
        .map_err(|_| Error::Unsupported(super::contract::Stage::Executor))
}

/// The RoPE constants of the draft K/V append and the verifier's QSA indexer append: the analytic form
/// the Original uses unless `STRATA_ROPE_TABLE=1` registers a table (not supported here, so the table
/// pointers stay absent). `theta_scale = powf(freq_base, -2 / n_rot)` in f32 as in `native_qsa_indexer.cu`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::qwen_forward) struct RopeConstants {
    pub(in crate::qwen_forward) theta_scale: f32,
    pub(in crate::qwen_forward) freq_scale: f32,
    pub(in crate::qwen_forward) corr_low: f32,
    pub(in crate::qwen_forward) corr_high: f32,
    pub(in crate::qwen_forward) ext_factor: f32,
    /// `RopeKernelArgs::attn_factor` (the Original passes it as `mscale`/`magnitude`).
    pub(in crate::qwen_forward) magnitude: f32,
}
impl RopeConstants {
    /// From the serving context the model is bound under.
    pub(in crate::qwen_forward) fn from_serving_context(serving: &leleka_cuda_driver::ServingContext) -> Self {
        Self::from_parts(serving.rope.freq_base, serving.rope_args)
    }
    pub(in crate::qwen_forward) fn from_parts(
        freq_base: f64,
        args: leleka_context::rope_scaling::RopeKernelArgs,
    ) -> Self {
        Self {
            theta_scale: (freq_base as f32).powf(-2.0f32 / N_ROT),
            freq_scale: args.freq_scale,
            corr_low: args.corr_low,
            corr_high: args.corr_high,
            ext_factor: args.ext_factor,
            magnitude: args.attn_factor,
        }
    }
    pub(in crate::qwen_forward) fn verify_rope<'ctx>(&self) -> OriginalVerifyRope<'ctx> {
        OriginalVerifyRope {
            theta_scale: self.theta_scale,
            freq_scale: self.freq_scale,
            corr_low: self.corr_low,
            corr_high: self.corr_high,
            ext_factor: self.ext_factor,
            magnitude: self.magnitude,
            positions: None,
            angles: None,
        }
    }
    /// The draft K/V policy: INT8, no hybrid/Q4/rotation/table/multimodal positions (the closed profile
    /// the retained owners refuse to leave), with these RoPE constants.
    pub(in crate::qwen_forward) fn draft_kv(&self) -> DraftKvPolicy {
        let mut kv = DraftKvPolicy::original_int8(self.theta_scale);
        kv.freq_scale = self.freq_scale;
        kv.corr_low = self.corr_low;
        kv.corr_high = self.corr_high;
        kv.ext_factor = self.ext_factor;
        kv.mscale = self.magnitude;
        kv
    }
}

/// The `--native` preset of generate.cpp (native router, combine, shared scalar, final GR) with the
/// default (plain) GR variant and FP16 final GR; INT8 draft K/V.
/// The draft's hyper-connection read: plain (this port's historic choice), or the staged variant the Original runs on
/// this card when
/// `LELEKA_CHAIN` selects the `mtp` group (the variants are bit-identical: `fused_gr_check`).
fn mtp_gr_variant() -> OriginalMtpGrVariant {
    if leleka_cuda_driver::chain_selects_mtp() { OriginalMtpGrVariant::Staged } else { OriginalMtpGrVariant::Plain }
}
pub(in crate::qwen_forward) fn mtp_full_policy(
    rope: &RopeConstants,
    serve: &crate::settings::ServeSettings,
) -> OriginalMtpFullPolicy {
    OriginalMtpFullPolicy {
        native_router: true,
        legacy_router_mode: 0,
        native_shared_scalar: true,
        native_combine: true,
        old_grouped_s2: false,
        native_final_gr: true,
        fp32_final_gr: false,
        gr: mtp_gr_variant(),
        kv: rope.draft_kv(),
        coupled_j: None,
        chain_pipeline: serve.draft_chain_pipeline,
        check_merge: serve.draft_check_merge,
    }
}
pub(in crate::qwen_forward) fn mtp_scalar_policy(rope: &RopeConstants) -> OriginalMtpScalarPolicy {
    OriginalMtpScalarPolicy {
        gr: mtp_gr_variant(),
        // `STRATA_MTP_PREFILL_SYNC` unset
        per_group_sync: false,
        kv: rope.draft_kv(),
    }
}

/// `sampled_path()` of sampler.cu, read once: `STRATA_OLD_SAMPLER` selects the old kernel,
/// `STRATA_SAMPLER_ONE_BLOCK` the one-block kernel, otherwise the split top-k. A flag is set when it is
/// non-empty and not "0". `lookup` is injected so the choice is testable.
pub(in crate::qwen_forward) fn sampler_path(lookup: impl Fn(&str) -> Option<String>) -> SamplerPath {
    let flag = |name: &str| lookup(name).is_some_and(|v| !v.is_empty() && v != "0");
    if flag("STRATA_OLD_SAMPLER") {
        SamplerPath::Old
    } else if flag("STRATA_SAMPLER_ONE_BLOCK") {
        SamplerPath::OneBlock
    } else {
        SamplerPath::Split
    }
}
pub(crate) fn sampler_path_in(settings: &crate::settings::Settings) -> SamplerPath {
    sampler_path(|name| settings.env().get(name))
}

/// The CPU reference `SamplerParams` of a request as the driver sampler takes them (field for field;
/// the driver record keeps private padding, so it starts from its default).
pub(in crate::qwen_forward) fn driver_sampler_params(p: &leleka_sampler_ref::chain::SamplerParams) -> SamplerParams {
    let mut out = SamplerParams::default();
    out.top_k = p.top_k;
    out.top_p = p.top_p;
    out.min_p = p.min_p;
    out.temperature = p.temperature;
    out.min_keep = p.min_keep;
    out.penalty_last_n = p.penalty_last_n;
    out.penalty_repeat = p.penalty_repeat;
    out.penalty_freq = p.penalty_freq;
    out.penalty_present = p.penalty_present;
    out.seed = p.seed;
    out.counter = p.counter;
    out.greedy = p.greedy;
    out
}
/// A greedy request: the Original's `req_sp` for `temperature <= 0` (`greedy = true`, seed 0 -> clock).
pub(in crate::qwen_forward) fn greedy_params(seed: u64) -> SamplerParams {
    let mut out = SamplerParams::default();
    out.greedy = true;
    out.temperature = 0.0;
    out.seed = seed;
    out
}

/// Verifier bank geometry (`Verifier::init`): the model's widths from its profile,
/// the window width, the serving cell count, the staging blob bound of the expert layout and the experts a window
/// layer may stage (`OriginalVerifyExtent::staging_blobs_of`).
pub(in crate::qwen_forward) fn verify_geometry(
    (max_t, max_cells): (usize, usize),
    blobs: &ExpertBlobSizes,
    staging_blobs: usize,
) -> Result<OriginalVerifyGeometry> {
    let extent = OriginalVerifyExtent { max_t, max_cells, max_expert_blob: blobs.max_blob(), staging_blobs };
    let geometry = OriginalVerifyGeometry::of_model(blobs.model, extent);
    geometry.validate().map_err(|_| Error::InvalidDimension)?;
    Ok(geometry)
}

/// Prefill arena carve (`Prefill::init`): `pinned_share` 1.0 (the mapped bank is the pinned source),
/// streaming from `STRATA_PREFILL_STREAM_MIN` 1024, the literal high-only BF16 policy (no `bf16x2`),
/// fused GR (no separate `xn`), MMQ on without the dequantized fallback, and the INT8 KV staging pool of
/// the mapped positional K/V (`take_stage`: every cell of both kv heads).
pub(in crate::qwen_forward) fn prefill_layout_options(
    capacity: usize,
    max_cells: usize,
    blobs: &ExpertBlobSizes,
) -> PrefillLayoutOptions {
    let model = blobs.model;
    let (rows, head_dim) = (max_cells * model.kv_heads, model.head_dim);
    PrefillLayoutOptions {
        model,
        capacity,
        n_expert: model.experts,
        qsa_heads: model.heads,
        qsa_selection: model.selection(),
        // `max_cells / idx_block + 2`
        qsa_max_blocks: max_cells / model.index_block + 2,
        mmq_any: true,
        mmq_fallback: false,
        mmq_gu_max: blobs.gate_up_max(),
        mmq_down_max: blobs.down_max(),
        max_expert_blob: blobs.max_blob(),
        pinned_share: 1.0,
        stream_all_min: 1024,
        ring_override: None,
        gr_unfused: false,
        bf16x2: false,
        bf16x2_hc: false,
        kv_stage: PrefillKvStage::Int8 { rows, head_dim, without_key: false },
        kv_stage_own: false,
    }
}

#[cfg(test)]
mod tests;
