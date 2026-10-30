//! Mode17 values of the Original serve path, derived once from the model binding and the process serving
//! context. Everything here is configuration, never a certificate: each value names the line of the
//! Original it mirrors, so a hardware run can diff them against the CLI it is compared with.
use super::contract::{Error, Result};
use crate::model_binding::qwen4exp_input::{ModelBinding, MoeMatrixRole};
use leleka_cuda_driver::{
    DraftKvPolicy, OriginalMtpFullPolicy, OriginalMtpGrVariant, OriginalMtpScalarPolicy, OriginalVerifyExpertLayout,
    OriginalVerifyGeometry, OriginalVerifyRope, PrefillKvStage, PrefillLayoutOptions, SamplerParams, SamplerPath,
};

/// `n_rot` of the QSA layers (`QsaShapes::n_rot`).
const N_ROT: f32 = 64.0;
/// `kVerifyMaxT`.
pub(in crate::qwen_forward) const VERIFY_MAX_T: usize = 8;

/// `LELEKA_FOOTPRINT_LEGACY=1` restores the two device allocations the serve path holds without ever reading them (claude/slots-footprint2):
/// the pinned MTP pack's expert bank next to the RT-directory copy (675 MiB, `MoeWeightCache::new_with_mtp_experts`) and the legacy host-canonical
/// QSA index-key mirror (12 x 32 MiB, `QsaIndexKeyCache`). The switch exists as the A/B baseline and as a rollback; the default is OFF (not held).
pub(in crate::qwen_forward) fn legacy_footprint() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| legacy_footprint_from(std::env::var("LELEKA_FOOTPRINT_LEGACY").ok().as_deref()))
}
fn legacy_footprint_from(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on" | "yes" | "true"))
}
/// Whether the MoE cache uploads the pinned MTP pack's expert bank: only when the draft layer is NOT loaded from an RT directory (the pack-driven draft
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
    pub(in crate::qwen_forward) fn from_layer_bytes(gate: [usize; 48], up: [usize; 48], down: [usize; 48]) -> Result<Self> {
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
        (0..48).all(|l| self.roles[l].iter().all(|b| b % 16 == 0) && self.roles[l].iter().sum::<usize>() == self.blob[l])
    }
}

/// The routed experts' ggml types per layer (`expert_layout().fmt[l]`), from the binding's own expert
/// descriptors (expert 0 of each layer; every expert of a layer has the same shape and type). Gate and up
/// share one type, as the verifier's grouped expert kernels require.
pub(in crate::qwen_forward) fn expert_formats(binding: &ModelBinding) -> Result<leleka_cuda_driver::OriginalVerifyExpertFormats> {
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
    leleka_cuda_driver::OriginalVerifyExpertFormats::new(formats, 2560, 640).map_err(|_| Error::Unsupported(super::contract::Stage::Executor))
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
    pub(in crate::qwen_forward) fn from_parts(freq_base: f64, args: leleka_context::rope_scaling::RopeKernelArgs) -> Self {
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
/// The draft's hyper-connection read: plain (this port's historic choice), or the staged variant the Original runs on this card when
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
    sampler_path(|name| std::env::var(name).ok())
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
pub(in crate::qwen_forward) fn verify_geometry(max_t: usize, max_cells: usize, blobs: &ExpertBlobSizes) -> Result<OriginalVerifyGeometry> {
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
mod tests {
    use super::*;
    #[test]
    fn the_pack_expert_bank_is_needed_only_without_an_rt_directory() {
        // pack-driven draft (no RT directory): the pack's experts are the draft layer's experts
        assert!(mtp_pack_experts_needed(false));
        // RT-directory draft (the product): it streams its own experts; the default environment holds no second copy
        if !legacy_footprint() {
            assert!(!mtp_pack_experts_needed(true));
        }
    }
    #[test]
    fn the_legacy_footprint_switch_is_off_unless_asked_for() {
        assert!(!legacy_footprint_from(None));
        assert!(!legacy_footprint_from(Some("")));
        assert!(!legacy_footprint_from(Some("0")));
        assert!(!legacy_footprint_from(Some("off")));
        assert!(legacy_footprint_from(Some("1")));
        assert!(legacy_footprint_from(Some(" on ")));
    }

    use leleka_context::rope_scaling::RopeKernelArgs;

    fn blobs() -> ExpertBlobSizes {
        ExpertBlobSizes::from_layer_bytes(std::array::from_fn(|l| 700_000 + 4096 * l), [700_000; 48], [900_000; 48]).unwrap()
    }

    #[test]
    fn blob_sizes_are_whole_sixteen_byte_units_and_track_the_maxima() {
        let sizes = blobs();
        assert_eq!(sizes.blob_bytes(0), Some(2_300_000));
        assert_eq!(sizes.blob_bytes(47), Some((700_000 + 4096 * 47 + 700_000 + 900_000 + 15) & !15));
        assert_eq!(sizes.blob_bytes(48), None);
        assert_eq!(sizes.max_blob(), sizes.blob_bytes(47).unwrap());
        assert_eq!(sizes.gate_up_max(), 700_000 + 4096 * 47 + 700_000);
        assert_eq!(sizes.down_max(), 900_000);
        assert!((0..48).all(|l| sizes.blob_bytes(l).unwrap() % 16 == 0));
        assert!(sizes.layout().is_ok());
        let mut zero = [1usize; 48];
        zero[3] = 0;
        assert_eq!(ExpertBlobSizes::from_layer_bytes(zero, [1; 48], [1; 48]).err(), Some(Error::InvalidDimension));
        assert_eq!(ExpertBlobSizes::from_layer_bytes([usize::MAX; 48], [1; 48], [1; 48]).err(), Some(Error::Overflow));
    }

    #[test]
    fn theta_scale_is_powf_of_the_frequency_base_over_the_rotation_width() {
        let identity = RopeConstants::from_parts(1e7, RopeKernelArgs::default());
        assert_eq!(identity.theta_scale, 1e7f32.powf(-2.0 / 64.0));
        assert_eq!((identity.freq_scale, identity.corr_low, identity.corr_high), (1.0, 0.0, 0.0));
        assert_eq!((identity.ext_factor, identity.magnitude), (0.0, 1.0));
        let scaled = RopeConstants::from_parts(
            1e7,
            RopeKernelArgs { freq_scale: 0.5, corr_low: 3.0, corr_high: 40.0, ext_factor: 1.0, attn_factor: 1.07 },
        );
        let kv = scaled.draft_kv();
        assert_eq!(kv.theta_scale, scaled.theta_scale);
        assert_eq!((kv.freq_scale, kv.corr_low, kv.corr_high, kv.ext_factor, kv.mscale), (0.5, 3.0, 40.0, 1.0, 1.07));
        assert!(!kv.disabled && !kv.hybrid && !kv.q4 && !kv.rotated && !kv.alternate_f16);
        assert!(!kv.rope_table_enabled && !kv.multimodal_positions && kv.mode == 0);
        let rope = scaled.verify_rope();
        assert_eq!((rope.theta_scale, rope.magnitude), (scaled.theta_scale, 1.07));
        assert!(rope.positions.is_none() && rope.angles.is_none());
    }

    #[test]
    fn mtp_policies_stay_inside_the_closed_profile_and_share_one_kv_policy() {
        let rope = RopeConstants::from_parts(1e7, RopeKernelArgs::default());
        let full = mtp_full_policy(&rope);
        let scalar = mtp_scalar_policy(&rope);
        assert!(full.native_router && full.native_combine && full.native_shared_scalar && full.native_final_gr);
        assert!(!full.old_grouped_s2 && !full.fp32_final_gr && full.coupled_j.is_none() && full.legacy_router_mode == 0);
        assert!(full.gr == OriginalMtpGrVariant::Plain && scalar.gr == OriginalMtpGrVariant::Plain);
        assert!(!scalar.per_group_sync);
        assert_eq!(full.kv.theta_scale, scalar.kv.theta_scale);
    }

    #[test]
    fn sampler_path_follows_the_two_environment_flags_with_old_taking_precedence() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_owned())
        };
        assert_eq!(sampler_path(env(&[])), SamplerPath::Split);
        assert_eq!(sampler_path(env(&[("STRATA_SAMPLER_ONE_BLOCK", "1")])), SamplerPath::OneBlock);
        assert_eq!(sampler_path(env(&[("STRATA_OLD_SAMPLER", "1"), ("STRATA_SAMPLER_ONE_BLOCK", "1")])), SamplerPath::Old);
        assert_eq!(sampler_path(env(&[("STRATA_OLD_SAMPLER", "0")])), SamplerPath::Split);
        assert_eq!(sampler_path(env(&[("STRATA_OLD_SAMPLER", "")])), SamplerPath::Split);
    }

    #[test]
    fn request_params_map_field_for_field() {
        let reference = leleka_sampler_ref::chain::SamplerParams {
            top_k: 33,
            top_p: 0.8,
            min_p: 0.05,
            temperature: 0.7,
            min_keep: 2,
            penalty_last_n: 64,
            penalty_repeat: 1.1,
            penalty_freq: 0.2,
            penalty_present: -0.3,
            seed: 99,
            counter: 7,
            greedy: false,
        };
        let driver = driver_sampler_params(&reference);
        assert_eq!((driver.top_k, driver.top_p, driver.min_p, driver.temperature), (33, 0.8, 0.05, 0.7));
        assert_eq!((driver.min_keep, driver.penalty_last_n, driver.penalty_repeat), (2, 64, 1.1));
        assert_eq!((driver.penalty_freq, driver.penalty_present, driver.seed, driver.counter), (0.2, -0.3, 99, 7));
        assert!(!driver.greedy);
        assert!(driver.validate().is_ok());
        let greedy = greedy_params(5);
        assert!(greedy.greedy && greedy.temperature == 0.0 && greedy.seed == 5);
        assert!(greedy.validate().is_ok());
    }

    #[test]
    fn geometry_and_prefill_carve_close_for_the_selected_capacities_and_contexts() {
        for max_t in [2usize, 6, 8] {
            for cells in [262_144usize, 524_288] {
                let g = verify_geometry(max_t, cells, &blobs()).unwrap();
                assert_eq!((g.max_t, g.max_cells, g.vocabulary), (max_t, cells, 248_320));
                assert!(g.max_expert_blob >= 2_000_000);
            }
        }
        assert!(verify_geometry(1, 262_144, &blobs()).is_err(), "Verifier::init refuses a one-row window");
        assert!(verify_geometry(9, 262_144, &blobs()).is_err());
        for capacity in [256usize, 1024, 8192] {
            let options = prefill_layout_options(capacity, 262_144, &blobs());
            let layout = options.carve().expect("carve");
            assert_eq!(layout.capacity, capacity);
            // the four INT8 staging runs the resident QSA transport requires, byte for byte
            let runs = leleka_cuda_driver::serving_context().geometry.stage_runs().unwrap();
            let want = [("kv_k_q", runs[0]), ("kv_v_q", runs[1]), ("kv_k_scale", runs[2]), ("kv_v_scale", runs[3])];
            for (name, bytes) in want {
                let span = layout.span(leleka_cuda_driver::PrefillPhase::Common, name).expect(name);
                assert_eq!(span.bytes, bytes, "{name}");
            }
            assert!(layout.separately_owned_bytes == 0);
        }
    }
}
