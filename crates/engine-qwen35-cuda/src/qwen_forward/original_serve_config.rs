//! Mode17 values of the Original serve path, derived once from the model binding and the process serving
//! context. Everything here is configuration, never a certificate: each value names the line of the
//! Original it mirrors, so a hardware run can diff them against the CLI it is compared with.
use super::contract::{Error, Result};
use crate::model_binding::qwen4exp_input::{ModelBinding, MoeMatrixRole};
use crate::settings::EnvSource;
use leleka_cuda_driver::{
    DraftKvPolicy, OriginalMtpFullPolicy, OriginalMtpGrVariant, OriginalMtpScalarPolicy, OriginalVerifyExpertLayout,
    OriginalVerifyGeometry, OriginalVerifyRope, PrefillKvStage, PrefillLayoutOptions, SamplerParams, SamplerPath,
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
pub(in crate::qwen_forward) fn legacy_footprint() -> bool {
    crate::settings::process().kv.footprint_legacy
}
#[cfg(test)]
fn legacy_footprint_from(value: Option<&str>) -> bool {
    crate::settings::trimmed_text_is_one_of(value, &crate::settings::FOOTPRINT_LEGACY_ON)
}
/// Whether the MoE cache uploads the pinned MTP pack's expert bank: only when the draft layer is NOT loaded from an RT
/// directory (the pack-driven draft
/// reads it) or the legacy footprint is asked for.
pub(in crate::qwen_forward) fn mtp_pack_experts_needed(rt_directory_set: bool) -> bool {
    !rt_directory_set || legacy_footprint()
}
const VOCABULARY: usize = 248_320;

/// Per-layer routed-expert byte sizes (one expert's gate, up and down matrices), the quantities the
/// Original sizes its expert blobs, staging ring and grouped MMQ buffers from
/// (`expert_layout().blob_bytes(l)`, `mmq::matrix_bytes(gt, 1280, N)`, `matrix_bytes(dt, N, 640)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::qwen_forward) struct ExpertBlobSizes {
    blob: [usize; 48],
    /// Gate, up and down bytes of one expert per layer.
    roles: [[usize; 3]; 48],
    gate_up_max: usize,
    down_max: usize,
    max_blob: usize,
}
impl ExpertBlobSizes {
    pub(in crate::qwen_forward) fn from_layer_bytes(
        gate: [usize; 48],
        up: [usize; 48],
        down: [usize; 48],
    ) -> Result<Self> {
        let mut blob = [0usize; 48];
        let roles = std::array::from_fn(|layer| [gate[layer], up[layer], down[layer]]);
        let (mut gate_up_max, mut down_max) = (0usize, 0usize);
        for layer in 0..48 {
            let gate_up = gate[layer].checked_add(up[layer]).ok_or(Error::Overflow)?;
            let total = gate_up.checked_add(down[layer]).ok_or(Error::Overflow)?;
            if gate[layer] == 0 || up[layer] == 0 || down[layer] == 0 {
                return Err(Error::InvalidDimension);
            }
            // the verifier stages whole 16-byte blobs
            blob[layer] = total.checked_add(15).ok_or(Error::Overflow)? & !15;
            gate_up_max = gate_up_max.max(gate_up);
            down_max = down_max.max(down[layer]);
        }
        let max_blob = *blob.iter().max().ok_or(Error::InvalidDimension)?;
        Ok(Self { blob, roles, gate_up_max, down_max, max_blob })
    }
    /// From the binding's own expert descriptors (expert 0 of each layer; every expert of a layer has the
    /// same shape and type).
    pub(in crate::qwen_forward) fn from_binding(binding: &ModelBinding) -> Result<Self> {
        if binding.layer_count() != 48 {
            return Err(Error::InvalidDimension);
        }
        let mut sizes = [[0usize; 48]; 3];
        for layer in 0..48u32 {
            for (slot, role) in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down].into_iter().enumerate() {
                let d = binding.moe_preload_descriptor(layer, 0, role).map_err(|_| Error::IdentityMismatch)?;
                if d.layer != layer || d.expert != Some(0) {
                    return Err(Error::IdentityMismatch);
                }
                sizes[slot][layer as usize] = d.bytes;
            }
        }
        Self::from_layer_bytes(sizes[0], sizes[1], sizes[2])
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
        let layout = OriginalVerifyExpertLayout::new(self.blob, self.max_blob).map_err(|_| Error::InvalidDimension)?;
        if self.spans_tile_blobs() {
            layout.with_role_bytes(self.roles).map_err(|_| Error::InvalidDimension)
        } else {
            Ok(layout)
        }
    }
    /// Every layer's gate/up/down lengths are whole 16-byte words summing to its blob (the copy kernel's precondition).
    pub(in crate::qwen_forward) fn spans_tile_blobs(&self) -> bool {
        (0..48)
            .all(|l| self.roles[l].iter().all(|b| b % 16 == 0) && self.roles[l].iter().sum::<usize>() == self.blob[l])
    }
}

/// The routed experts' ggml types per layer (`expert_layout().fmt[l]`), from the binding's own expert
/// descriptors (expert 0 of each layer; every expert of a layer has the same shape and type). Gate and up
/// share one type, as the verifier's grouped expert kernels require.
pub(in crate::qwen_forward) fn expert_formats(
    binding: &ModelBinding,
) -> Result<leleka_cuda_driver::OriginalVerifyExpertFormats> {
    if binding.layer_count() != 48 {
        return Err(Error::InvalidDimension);
    }
    let mut formats = [(0u32, 0u32); 48];
    for layer in 0..48u32 {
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
        formats[layer as usize] = (gate, down);
    }
    leleka_cuda_driver::OriginalVerifyExpertFormats::new(formats, 2560, 640)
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
    /// From the process-wide serving context (`configure_serving_context`, fixed before any CUDA user).
    pub(in crate::qwen_forward) fn from_serving_context() -> Self {
        let serving = leleka_cuda_driver::serving_context();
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
    pub(in crate::qwen_forward) fn verify_rope<'a, 'ctx>(&self) -> OriginalVerifyRope<'a, 'ctx> {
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
pub(in crate::qwen_forward) fn mtp_full_policy(rope: &RopeConstants) -> OriginalMtpFullPolicy {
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
        chain_pipeline: crate::settings::process().serve.draft_chain_pipeline,
        check_merge: crate::settings::process().serve.draft_check_merge,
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
pub(in crate::qwen_forward) fn sampler_path_from_environment() -> SamplerPath {
    sampler_path(|name| crate::settings::process().env().get(name))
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

/// Verifier bank geometry (`Verifier::init`): the model-fixed shape constants of `OriginalVerifyLayout`,
/// the window width, the serving cell count and the staging blob bound of the expert layout.
pub(in crate::qwen_forward) fn verify_geometry(
    max_t: usize,
    max_cells: usize,
    blobs: &ExpertBlobSizes,
) -> Result<OriginalVerifyGeometry> {
    let geometry = OriginalVerifyGeometry {
        max_t,
        n: 2560,
        hc: 4,
        lr: 320,
        ff: 640,
        experts: 512,
        k: 10,
        channels: 10240,
        value_heads: 48,
        key_heads: 16,
        heads: 24,
        kv_heads: 2,
        head_dim: 256,
        index_heads: 4,
        index_dim: 128,
        index_block: 4,
        selection: 2051,
        max_cells,
        vocabulary: VOCABULARY,
        max_expert_blob: blobs.max_blob(),
    };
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
    PrefillLayoutOptions {
        capacity,
        n_expert: 512,
        qsa_heads: 24,
        qsa_selection: 2051,
        // `max_cells / idx_block + 2`
        qsa_max_blocks: max_cells / 4 + 2,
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
        kv_stage: PrefillKvStage::Int8 { rows: max_cells * 2, head_dim: 256, without_key: false },
        kv_stage_own: false,
    }
}

#[cfg(test)]
mod tests;
