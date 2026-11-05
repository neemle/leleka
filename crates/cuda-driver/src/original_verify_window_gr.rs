//! Hyper-connection family of the Verifier window (child of `original_verify`): the fused
//! GR read (`fused_gr_read_multi`), the final residual write, the head mix
//! (`lm_head_mix`) and the layer-1 PLE block of `Verifier::record_window`.
//!
//! Everything here is a pure planner (addresses in, `Launch`es out) over sealed assets:
//!
//! * `mtp_original_full_fused_gr.ptx` holds the literal Original `fused_gr.cu` kernels as the
//!   six `mtp_scalar_gr_*` wrappers, each taking the Original `GrMulti` by value
//!   (114 u64 words: eight 14-word `FusedGrArgs`, then `xn` at word 112 and `T` at word 113):
//!   `norm` (plain norm, one block per token), `split` (norm per token and stream),
//!   `staged` (cp.async down projection), `up`, `down1280` / `down2560`
//!   (`gr_down_multi_kernel<TILEV>`).
//! * `mtp_original_full_gr_norm.ptx` / `mtp_original_full_gr_post.ptx` hold the native
//!   (`gr_set_native_mmvf(true)`, the mode17 setting) `gr_read` / `gr_write` pieces:
//!   `native_gr_rms_norm_weighted`, `native_gr_down_silu`, `native_gr_pre_gated<false>`,
//!   `native_gr_post`.
//! * `ple_native_batch.ptx` holds the Original `native_ple_postops_batch` kernels; with `T = 1`
//!   their launch geometry and per-element arithmetic are the single-token `native_ple_postops`
//!   kernels `ple_block` runs in the decode path (see `plan_ple_row`).
//! * the projections are the shared `proj` primitives (`bf16_gemv_fp32_mmvf`, q8_1 + MMVQ).
//!
//! The Original selects the hc read variant per card (`fused_gr_check`, `STRATA_HC_SPLIT`) and
//! the down kernel's tile and token chunking from the device attributes (`down_chunk`);
//! `GrConfig` carries exactly those decisions and `GrConfig::from_device` replicates `down_chunk`.
use super::kernels::{A, ArenaMap, AssetSpec, Launch};
use super::layout::OriginalVerifyGeometry;
use super::proj::{self, NativeWeight, plan_bf16_gemv, plan_mmvq, plan_quantize_q8_1, q8_1_row_bytes};
use super::window_record::{HcHalf, Rows};
use super::{OriginalVerifyGdnJournal, admit, handle};
use crate::native_head::native_head_row_bytes;
use crate::{Context, DeviceBuffer, Error, NativeHeadDispatch, Result};

// ------------------------------------------------------------------------------------------------
// Geometry of the artifact (`fused_gr.cu` is compiled for exactly these)
// ------------------------------------------------------------------------------------------------
const N: usize = 2560;
const HC: usize = 4;
const LR: usize = 320;
const D: usize = N * HC;
const MAX_T: usize = 8;
const LAYERS: usize = 48;
const DOWN_BLOCKS: u32 = (LR / 8) as u32 + 1;
const UP_BLOCKS: u32 = (N / 16) as u32;
const THREADS: u32 = 256;
const EPS: f32 = 1e-6;
/// `1.0f / float(hc)`: the scale of `native_gr_down_silu`, `native_gr_pre_gated`, `native_gr_post`.
const QUARTER: f32 = 0.25;
const STAGED_TILE: u32 = 1280;

/// Words of `FusedGrArgs` (112 bytes) and of `GrMulti` (912 bytes).
const ARGS_WORDS: usize = 14;
const MULTI_WORDS: usize = ARGS_WORDS * MAX_T + 2;
const XN_WORD: usize = ARGS_WORDS * MAX_T;
const T_WORD: usize = XN_WORD + 1;

/// Bytes of the hc weights of one half (`hc_attn_*` / `hc_ffn_*`) and of the final mixer.
pub const HC_NORM_BYTES: usize = D * 4;
pub const HC_DOWN_BYTES: usize = LR * D * 2;
pub const HC_UP_BYTES: usize = D * LR * 2;
pub const HC_INJECT_BYTES: usize = HC * D * 2;

// ------------------------------------------------------------------------------------------------
// Sealed assets
// ------------------------------------------------------------------------------------------------
const E_NORM: &str = "mtp_scalar_gr_norm";
const E_SPLIT: &str = "mtp_scalar_gr_split";
const E_STAGED: &str = "mtp_scalar_gr_staged";
const E_UP: &str = "mtp_scalar_gr_up";
const E_DOWN1280: &str = "mtp_scalar_gr_down1280";
const E_DOWN2560: &str = "mtp_scalar_gr_down2560";

pub(crate) static GR_FUSED: AssetSpec = AssetSpec {
    name: "mtp_original_full_fused_gr.ptx",
    ptx: include_bytes!("mtp_original_full_fused_gr.ptx"),
    sha: [
        172, 84, 0, 167, 151, 43, 63, 36, 38, 72, 194, 222, 113, 239, 79, 23, 132, 102, 211, 139, 19, 146, 168, 58, 149,
        145, 179, 178, 78, 146, 197, 155,
    ],
    entries: &[E_NORM, E_SPLIT, E_STAGED, E_UP, E_DOWN1280, E_DOWN2560],
    unsealed: "Original verifier asset unsealed: mtp_original_full_fused_gr.ptx (fused hc read)",
};
pub(crate) static GR_NORM: AssetSpec = AssetSpec {
    name: "mtp_original_full_gr_norm.ptx",
    ptx: include_bytes!("mtp_original_full_gr_norm.ptx"),
    sha: [
        6, 214, 23, 123, 72, 44, 182, 116, 19, 198, 89, 106, 2, 145, 180, 218, 177, 133, 3, 50, 22,
        74, 146, 18, 175, 246, 123, 158, 253, 242, 17, 32,
    ],
    entries: &["mtp_full_gr_norm"],
    unsealed: "Original verifier asset unsealed: mtp_original_full_gr_norm.ptx (native weighted RMS norm)",
};
pub(crate) static GR_POST: AssetSpec = AssetSpec {
    name: "mtp_original_full_gr_post.ptx",
    ptx: include_bytes!("mtp_original_full_gr_post.ptx"),
    sha: [
        155, 71, 156, 15, 65, 42, 224, 7, 115, 129, 92, 154, 109, 137, 215, 244, 195, 247, 169, 240,
        246, 145, 135, 109, 232, 5, 235, 56, 23, 141, 151, 144,
    ],
    entries: &["mtp_full_down_silu", "mtp_full_pre_final", "mtp_full_native_write"],
    unsealed: "Original verifier asset unsealed: mtp_original_full_gr_post.ptx (native hc silu / gate / write)",
};
pub(crate) static PLE_BATCH: AssetSpec = AssetSpec {
    name: "ple_native_batch.ptx",
    ptx: concat!(include_str!("ple_native_batch.ptx"), "\0").as_bytes(),
    sha: [
        95, 165, 201, 48, 244, 12, 180, 157, 158, 121, 163, 94, 25, 17, 198, 133, 129, 249, 44, 9,
        119, 80, 239, 242, 140, 36, 94, 40, 112, 150, 74, 64,
    ],
    entries: &["ple_gate", "ple_rms", "ple_broadcast", "ple_conv", "ple_history"],
    unsealed: "Original verifier asset unsealed: ple_native_batch.ptx (native PLE post-ops)",
};

/// Every module this family may launch from (the lead preloads them BEFORE capture).
pub(crate) fn assets() -> Vec<&'static AssetSpec> {
    vec![
        &GR_FUSED,
        &GR_NORM,
        &GR_POST,
        &PLE_BATCH,
        &proj::BF16,
        &proj::HEAD_NATIVE,
        &proj::HEAD_IQ,
    ]
}

// ------------------------------------------------------------------------------------------------
// Process-wide / per-card decisions of the Original
// ------------------------------------------------------------------------------------------------

/// `fused_gr_variant()`: which bitwise-equal arrangement of the multi read runs on the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GrVariant {
    /// `kHcPlain`: norm one block per token, plain down projection.
    Plain,
    /// `kHcSplit`: norm one block per token and stream, plain down projection.
    Split,
    /// `kHcStaged`: split norm, cp.async staged down projection.
    Staged,
}
impl GrVariant {
    /// `env_variant()`: `STRATA_HC_SPLIT` unset / empty / other = staged, `0` plain, `1` split.
    /// `fused_gr_check` may still lower the choice for a card where the check disagrees; the
    /// runtime passes the variant that check settled on.
    pub(crate) fn from_env_value(value: Option<&str>) -> Self {
        match value.and_then(|v| v.bytes().next()) {
            None => GrVariant::Staged,
            Some(b'0') => GrVariant::Plain,
            Some(b'1') => GrVariant::Split,
            Some(_) => GrVariant::Staged,
        }
    }
}

/// `cuDeviceGetAttribute` ids `down_chunk` reads.
pub(crate) const ATTR_MAX_SHARED_PER_BLOCK: i32 = 8;
pub(crate) const ATTR_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
pub(crate) const ATTR_COMPUTE_CAPABILITY_MINOR: i32 = 76;
pub(crate) const ATTR_MAX_SHARED_PER_BLOCK_OPTIN: i32 = 97;

/// The hc-read decisions: `fused_gr_variant()` plus the result of `down_chunk` on this card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GrConfig {
    pub variant: GrVariant,
    /// `gr_set_native_mmvf` (`--native`, the mode17 setting). The final write and the head mix
    /// follow it; a non-native Original is refused (fail closed).
    pub native_mmvf: bool,
    /// The plain down kernel's TILEV: 1280 on sm_75, 2560 elsewhere.
    pub tile: u32,
    /// Tokens one plain down launch may carry (`down_chunk(false)`).
    pub chunk_plain: usize,
    /// Tokens one staged down launch may carry (`down_chunk(true)`).
    pub chunk_staged: usize,
    /// The shared memory a launch can actually have (`usable` of `down_chunk`).
    pub usable_shared: u32,
    /// `cudaFuncSetAttribute(gr_down_multi_kernel<tile>, MaxDynamicSharedMemorySize, bytes)`.
    pub attr_down: Option<u32>,
    /// The same for `gr_down_staged_kernel`.
    pub attr_staged: Option<u32>,
}
impl GrConfig {
    /// Replicates the one-time per-device block of `down_chunk` from the four device attributes
    /// (`ATTR_*`). An attribute call is only emitted when the card reports an opt-in (Original
    /// issues it unconditionally but ignores its failure and drops the error).
    pub(crate) fn from_device(
        variant: GrVariant,
        native_mmvf: bool,
        cc_major: i32,
        cc_minor: i32,
        optin: i32,
        per_block: i32,
    ) -> Self {
        let optin = optin.max(0) as u32;
        let per_block = per_block.max(0) as u32;
        let small_tile = cc_major * 10 + cc_minor == 75;
        let tile: u32 = if small_tile { 1280 } else { 2560 };
        let mut want = MAX_T as u32 * tile * 4;
        if optin > 0 && want > optin {
            want = optin;
        }
        let mut want_staged = 2 * MAX_T as u32 * STAGED_TILE * 4;
        if optin > 0 && want_staged > optin {
            want_staged = optin;
        }
        // Below sm_70 the opt-in is a promise the card does not keep: the per-block limit counts.
        let usable = if cc_major >= 7 && optin > 0 { optin } else { per_block };
        let clamp = |capacity: u32| (capacity.max(1) as usize).min(MAX_T);
        Self {
            variant,
            native_mmvf,
            tile,
            chunk_plain: clamp(usable / (tile * 4)),
            chunk_staged: clamp(usable / (2 * STAGED_TILE * 4)),
            usable_shared: usable,
            // below sm_70 the attribute cannot raise the limit (and a card that rejects it is ignored
            // by the Original), so no attribute is emitted there
            attr_down: (cc_major >= 7 && optin > 0).then_some(want),
            attr_staged: (cc_major >= 7 && optin > 0).then_some(want_staged),
        }
    }

    /// `from_device` with the attributes read from the verifier's device.
    pub(crate) fn query(
        journal: &OriginalVerifyGdnJournal<'_, '_>,
        variant: GrVariant,
        native_mmvf: bool,
    ) -> Result<Self> {
        Ok(Self::from_device(
            variant,
            native_mmvf,
            journal.window_device_attribute(ATTR_COMPUTE_CAPABILITY_MAJOR)?,
            journal.window_device_attribute(ATTR_COMPUTE_CAPABILITY_MINOR)?,
            journal.window_device_attribute(ATTR_MAX_SHARED_PER_BLOCK_OPTIN)?,
            journal.window_device_attribute(ATTR_MAX_SHARED_PER_BLOCK)?,
        ))
    }

    fn down_entry(&self) -> &'static str {
        if self.variant == GrVariant::Staged {
            E_STAGED
        } else if self.tile == 1280 {
            E_DOWN1280
        } else {
            E_DOWN2560
        }
    }
}

/// The `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE)` calls `down_chunk` makes once per device
/// (`gr_down_multi_kernel<tile>` and `gr_down_staged_kernel`), to apply before capture.
pub(crate) fn shared_attributes(cfg: &GrConfig) -> Vec<(&'static AssetSpec, &'static str, usize)> {
    let mut out = Vec::new();
    if let Some(bytes) = cfg.attr_down {
        let entry = if cfg.tile == 1280 { E_DOWN1280 } else { E_DOWN2560 };
        out.push((&GR_FUSED, entry, bytes as usize));
    }
    if let Some(bytes) = cfg.attr_staged {
        out.push((&GR_FUSED, E_STAGED, bytes as usize));
    }
    if super::chain::flags().gr {
        // the chain down kernels stage up to 3 x 6 tokens (92,160 B) or 2 x 8 tokens (81,920 B) of activations
        let bytes = cfg.usable_shared.min(3 * 6 * (STAGED_TILE * 4)) as usize;
        out.push((&super::chain::CHAIN, super::chain::E_GR_DOWN_NB3, bytes));
        out.push((&super::chain::CHAIN, super::chain::E_GR_DOWN_NB2, cfg.usable_shared.min(2 * 8 * (STAGED_TILE * 4)) as usize));
    }
    out
}

/// Grid and dynamic shared bytes of `chain_gr_down_t2w8_nb4` for a launch of `tokens` rows: 41 blocks of 8 rows per pair of tokens (grid.y = ceil(tokens / 2)),
/// four tile buffers of two tokens (`tools/chain-probe/chain_probe.cpp` launches it with the same formulas).
pub(crate) fn tiled_down_geometry(tokens: usize) -> ([u32; 3], u32) {
    ([DOWN_BLOCKS, tokens.div_ceil(2) as u32, 1], 4 * tokens.min(2) as u32 * (STAGED_TILE * 4))
}

/// PLE settings of the Original (`--native`: `ple_set_native_bf16` + `ple_set_native_postops`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PleConfig {
    /// `ple_set_native_bf16`: the value projection is the pinned BF16 MMVF.
    pub native_value_bf16: bool,
    /// `ple_set_native_postops`: pinned norms, gate, conv and residual.
    pub native_postops: bool,
    /// The dispatch of the native key MMVQ (`PleKey::Native`).
    pub dispatch: NativeHeadDispatch,
}
impl PleConfig {
    pub(crate) fn mode17() -> Self {
        Self { native_value_bf16: true, native_postops: true, dispatch: NativeHeadDispatch::default() }
    }
}

// ------------------------------------------------------------------------------------------------
// Weight addresses
// ------------------------------------------------------------------------------------------------

/// The four weights of one hc half (`hc_attn_*` / `hc_ffn_*` of one layer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HcAddrs {
    pub norm: u64,
    pub down: u64,
    pub up: u64,
    pub inject: u64,
}
/// `output_hc_{norm,down,up}` (the final mixer has no injection).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeadAddrs {
    pub norm: u64,
    pub down: u64,
    pub up: u64,
}
/// The PLE key projection of the Original's `PleWeights`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PleKey {
    /// `key_bf16`: `[n_embd, hc_dim]` BF16 (IQ model files).
    Bf16(u64),
    /// `key_native_data` of ggml type `ty` (42, 18, 23 or 8) with the q8_1 scratch in the arena.
    Native { ty: u32, data: u64 },
}
/// The `PleWeights` / `ss.ple` state of the layer-1 PLE block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PleAddrs {
    pub key: PleKey,
    pub value: u64,
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
    pub conv1d: u64,
    /// `ss.ple.scratch`: the `ple_block` workspace (first `PLE_SCRATCH_BYTES` are used).
    pub scratch: u64,
    /// `ss.ple.hist`: 9 rows x 10240 floats, row-fastest.
    pub history: u64,
}

/// `5 * hc_dim + n_embd + hc` floats of `ple_block`'s workspace; the Q8 / bf16 images behind it
/// are not used by the native path.
pub const PLE_SCRATCH_BYTES: usize = (5 * D + N + HC) * 4;
pub const PLE_HISTORY_BYTES: usize = 9 * D * 4;
pub const PLE_VALUE_BYTES: usize = N * N * 2;
pub const PLE_KEY_BF16_BYTES: usize = D * N * 2;
pub const PLE_NORM_BYTES: usize = D * 4;
pub const PLE_CONV_BYTES: usize = 4 * D * 2;
const SCRATCH_KEY: u64 = 0;
const SCRATCH_QUERY: u64 = (D * 4) as u64;
const SCRATCH_NORM: u64 = 2 * (D * 4) as u64;
const SCRATCH_GATED: u64 = 3 * (D * 4) as u64;
const SCRATCH_CONV: u64 = 4 * (D * 4) as u64;
const SCRATCH_VALUE: u64 = 5 * (D * 4) as u64;
const SCRATCH_GATE: u64 = SCRATCH_VALUE + (N * 4) as u64;

// ------------------------------------------------------------------------------------------------
// Shared helpers
// ------------------------------------------------------------------------------------------------
fn check_geometry(geo: &OriginalVerifyGeometry) -> Result<()> {
    if geo.n != N || geo.hc != HC || geo.lr != LR || !(1..=MAX_T).contains(&geo.max_t) {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}
fn check_rows(geo: &OriginalVerifyGeometry, rows: Rows) -> Result<()> {
    check_geometry(geo)?;
    if rows.begin >= rows.end || rows.end > geo.max_t || rows.len() > MAX_T {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}
fn row_span(arena: &dyn ArenaMap, name: &str, row: usize, row_bytes: usize) -> Result<u64> {
    arena.span(name, row * row_bytes, row_bytes)
}
fn refuse(producer: &'static str) -> Error {
    // The precise reasons are in the module docs; the error text is a `&'static str`.
    match producer {
        "head" => Error::InvalidDriverValue(
            "Original verifier producer unavailable: head: only the native (gr_set_native_mmvf) head mix is sealed",
        ),
        "final_write" => Error::InvalidDriverValue(
            "Original verifier producer unavailable: final_write: only the native gr_write (native_gr_post) is sealed",
        ),
        "ple_layer1" => Error::InvalidDriverValue(
            "Original verifier producer unavailable: ple_layer1: only native PLE (native bf16 value + native post-ops) is sealed",
        ),
        _ => Error::UnsupportedQwenOperation,
    }
}

// ------------------------------------------------------------------------------------------------
// hc_read: fused_gr_read_multi
// ------------------------------------------------------------------------------------------------

/// One window row's `FusedGrArgs` addresses.
#[derive(Clone, Copy)]
struct RowArgs {
    r: u64,
    bo_prev: u64,
    inj_prev: u64,
    lo: u64,
    rs: u64,
    inject_out: u64,
    mixed: u64,
}

/// `GrMulti` as the 114 words the wrapper kernels take by value.
fn multi_words(rows: &[RowArgs], w: &HcAddrs, apply: bool, xn: u64) -> Vec<u64> {
    let mut words = vec![0u64; MULTI_WORDS];
    for (k, row) in rows.iter().enumerate() {
        let a = &mut words[k * ARGS_WORDS..(k + 1) * ARGS_WORDS];
        a[0] = row.r; // R
        a[1] = row.r; // R_out (in place)
        a[2] = u64::from(apply); // bool apply (+ padding)
        a[3] = row.bo_prev;
        a[4] = row.inj_prev;
        a[5] = w.norm;
        a[6] = w.down;
        a[7] = w.up;
        a[8] = w.inject;
        a[9] = u64::from(EPS.to_bits()); // float eps (+ padding)
        a[10] = row.lo;
        a[11] = row.rs;
        a[12] = row.inject_out;
        a[13] = row.mixed;
    }
    words[XN_WORD] = xn;
    words[T_WORD] = rows.len() as u64;
    words
}

/// The down projection's launch for tokens `[c0, c0 + ct)` of the call: the whole `GrMulti` when it
/// is one chunk, else `GrMulti c{}` with `xn + c0 * D`, `T = ct` and `a[k] = m.a[c0 + k]`.
fn chunk_words(full: &[u64], n: usize, c0: usize, ct: usize) -> Vec<u64> {
    if ct == n {
        return full.to_vec();
    }
    let mut words = vec![0u64; MULTI_WORDS];
    words[..ct * ARGS_WORDS].copy_from_slice(&full[c0 * ARGS_WORDS..(c0 + ct) * ARGS_WORDS]);
    words[XN_WORD] = full[XN_WORD] + (c0 * D * 4) as u64;
    words[T_WORD] = ct as u64;
    words
}

/// The kernels of one `fused_gr_read_multi` call in their order (`launch_multi`). The profile stamps
/// the Original puts after the norm and after the down launches (group 0 only, profile mode) are
/// the caller's: `norm`, then `down`, then `up`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HcReadPlan {
    pub norm: Launch,
    pub down: Vec<Launch>,
    pub up: Launch,
}
impl HcReadPlan {
    pub(crate) fn launches(self) -> Vec<Launch> {
        let mut out = Vec::with_capacity(self.down.len() + 2);
        out.push(self.norm);
        out.extend(self.down);
        out.push(self.up);
        out
    }
}

/// `gr_read_group(half, apply, inj_prev, inj_out)` of `pre(l, group)` for the window rows
/// `[tb, te)`: `fused_gr_read_multi(fa, n, xn_ + tb * HC * N, ...)`.
///
/// Per row `t`: `R = R_out = R_ + t*HC*N` (in place), `bo_prev = bo_ + t*N`, `lo = lo_ + t*hc_lr`,
/// `rs = rs_ + t*HC`, `mixed = mixed_ + t*N`; the attention half reads `inj2_` and writes `inj_`, the
/// FFN half the reverse.
pub(crate) fn plan_hc_read(
    arena: &dyn ArenaMap,
    geo: &OriginalVerifyGeometry,
    w: &HcAddrs,
    cfg: &GrConfig,
    half: HcHalf,
    apply: bool,
    rows: Rows,
) -> Result<HcReadPlan> {
    check_rows(geo, rows)?;
    let (inj_prev_name, inj_out_name) = match half {
        HcHalf::Attention => ("inj2", "inj"),
        HcHalf::Ffn => ("inj", "inj2"),
    };
    let n = rows.len();
    let mut per_row = Vec::with_capacity(n);
    for t in rows.begin..rows.end {
        per_row.push(RowArgs {
            r: row_span(arena, "R", t, D * 4)?,
            bo_prev: row_span(arena, "bo", t, N * 4)?,
            inj_prev: row_span(arena, inj_prev_name, t, HC * 4)?,
            lo: row_span(arena, "lo", t, LR * 4)?,
            rs: row_span(arena, "rs", t, HC * 4)?,
            inject_out: row_span(arena, inj_out_name, t, HC * 4)?,
            mixed: row_span(arena, "mixed", t, N * 4)?,
        });
    }
    let xn = arena.span("xn", rows.begin * D * 4, n * D * 4)?;
    let full = multi_words(&per_row, w, apply, xn);

    // norm: variant >= split is [n, 4] blocks, the plain read [n] blocks
    let chain_gr = super::chain::flags().gr && cfg.variant == GrVariant::Staged;
    let norm = if chain_gr {
        Launch::new(&super::chain::CHAIN, super::chain::E_GR_SPLIT, [n as u32, HC as u32, 1], [THREADS, 1, 1], 0, vec![A::Words(full.clone())])?
    } else if cfg.variant == GrVariant::Plain {
        Launch::new(&GR_FUSED, E_NORM, [n as u32, 1, 1], [THREADS, 1, 1], 0, vec![A::Words(full.clone())])?
    } else {
        Launch::new(&GR_FUSED, E_SPLIT, [n as u32, HC as u32, 1], [THREADS, 1, 1], 0, vec![A::Words(full.clone())])?
    };

    // down: launches of as many tokens as the shared memory allows
    let staged = cfg.variant == GrVariant::Staged;
    let per_token = if staged { 2 * STAGED_TILE * 4 } else { cfg.tile * 4 };
    let chunk_tok = if staged { cfg.chunk_staged } else { cfg.chunk_plain };
    if chunk_tok == 0 {
        return Err(Error::InvalidQwenShape);
    }
    let mut down = Vec::new();
    let mut c0 = 0;
    while c0 < n {
        let ct = (n - c0).min(chunk_tok);
        let shared = ct as u32 * per_token;
        if shared > cfg.usable_shared {
            // the card cannot launch it (Original would fail the launch)
            return Err(Error::InvalidProjectionShape);
        }
        if chain_gr && staged && super::chain::down_tiled() {
            // same arithmetic as the staged kernel; blocks of 8 rows x 2 tokens (grid.y = ceil(ct / 2)) spread the work over the SMs, the whole weight row
            // in registers, four tile buffers of two tokens in flight
            let (grid, shared) = tiled_down_geometry(ct);
            if shared > cfg.usable_shared {
                return Err(Error::InvalidProjectionShape);
            }
            down.push(Launch::new(
                &super::chain::CHAIN,
                super::chain::E_GR_DOWN_T2W8,
                grid,
                [THREADS, 1, 1],
                shared,
                vec![A::Words(chunk_words(&full, n, c0, ct))],
            )?);
            c0 += ct;
            continue;
        }
        if chain_gr && staged {
            // same arithmetic as the staged kernel; the whole weight row in registers and three (two above six tokens) tile buffers in flight
            let (entry, buffers) = if ct <= 6 { (super::chain::E_GR_DOWN_NB3, 3) } else { (super::chain::E_GR_DOWN_NB2, 2) };
            let shared = buffers * ct as u32 * (STAGED_TILE * 4);
            if shared > cfg.usable_shared {
                return Err(Error::InvalidProjectionShape);
            }
            down.push(Launch::new(
                &super::chain::CHAIN,
                entry,
                [DOWN_BLOCKS, 1, 1],
                [THREADS, 1, 1],
                shared,
                vec![A::Words(chunk_words(&full, n, c0, ct))],
            )?);
            c0 += ct;
            continue;
        }
        down.push(Launch::new(
            &GR_FUSED,
            cfg.down_entry(),
            [DOWN_BLOCKS, 1, 1],
            [THREADS, 1, 1],
            shared,
            vec![A::Words(chunk_words(&full, n, c0, ct))],
        )?);
        c0 += ct;
    }

    let up = if chain_gr {
        // 16 columns per block (160 blocks) with every load of the block's rows hoisted; chain_gr_up8 (320 blocks) is the alternative shape
        let (entry, blocks) = if super::chain::up8() { (super::chain::E_GR_UP8, UP_BLOCKS * 2) } else { (super::chain::E_GR_UP16, UP_BLOCKS) };
        Launch::new(&super::chain::CHAIN, entry, [blocks, 1, 1], [THREADS, 1, 1], 0, vec![A::Words(full)])?
    } else {
        Launch::new(&GR_FUSED, E_UP, [UP_BLOCKS, 1, 1], [THREADS, 1, 1], 0, vec![A::Words(full)])?
    };
    Ok(HcReadPlan { norm, down, up })
}

// ------------------------------------------------------------------------------------------------
// gr_write: the last layer's final residual write, and the PLE pending write
// ------------------------------------------------------------------------------------------------

/// `gr_write(Rt(t), bo_ + t*N, inj2_ + t*HC, gs, Rt(t), cs)` for one window row: `native_gr_post`.
fn write_row(arena: &dyn ArenaMap, cfg: &GrConfig, row: usize, producer: &'static str) -> Result<Launch> {
    if !cfg.native_mmvf {
        return Err(refuse(producer));
    }
    let r = row_span(arena, "R", row, D * 4)?;
    let bo = row_span(arena, "bo", row, N * 4)?;
    let inject = row_span(arena, "inj2", row, HC * 4)?;
    Launch::new(
        &GR_POST,
        "mtp_full_native_write",
        [(D as u32).div_ceil(THREADS), 1, 1],
        [THREADS, 1, 1],
        0,
        vec![A::P(r), A::P(bo), A::P(inject), A::P(r), A::I32(N as i32), A::I32(HC as i32), A::F32(QUARTER)],
    )
}

/// `for t in [tb, te): gr_write(Rt(t), bo_+t*N, inj2_+t*HC, gs, Rt(t), cs)` of the last layer.
pub(crate) fn plan_final_write(
    arena: &dyn ArenaMap,
    geo: &OriginalVerifyGeometry,
    cfg: &GrConfig,
    rows: Rows,
) -> Result<Vec<Launch>> {
    check_rows(geo, rows)?;
    (rows.begin..rows.end).map(|t| write_row(arena, cfg, t, "final_write")).collect()
}

// ------------------------------------------------------------------------------------------------
// head: lm_head_mix per token
// ------------------------------------------------------------------------------------------------

/// The per-token `lm_head_mix(wt, g, bb, cs, err)` of the head section: the native
/// `gr_read(R, output_hc_norm, output_hc_down, output_hc_up, nullptr, ...)` writing the mixed row
/// `t` at `mixed_out_base + t*N*4` (the head rows' `mixed`, which the `head_->loaded()` path
/// quantizes and projects next).
///
/// Per row, in order: `native_gr_rms_norm_weighted(R_t -> xn)`, `bf16_gemv_fp32_mmvf(xn, down -> lo)`,
/// `native_gr_down_silu(lo)`, `bf16_gemv_fp32_mmvf(lo, up -> gated)`, `native_gr_pre_gated<false>(xn,
/// gated -> mixed)` (no injection: the final mixer). The Original's per-session `bb.gr` workspace
/// (xn, gated, lo) is carved from arena spans that are dead after the layers: `xn` slot `t`, `lo`
/// slot `t` and the first `HC*N` floats of `parts` slot `t`.
pub(crate) fn plan_head_mix(
    arena: &dyn ArenaMap,
    geo: &OriginalVerifyGeometry,
    w: &HeadAddrs,
    cfg: &GrConfig,
    mixed_out_base: u64,
    rows: usize,
) -> Result<Vec<Launch>> {
    check_geometry(geo)?;
    if !(1..=geo.max_t).contains(&rows) {
        return Err(Error::InvalidQwenShape);
    }
    if !cfg.native_mmvf {
        return Err(refuse("head"));
    }
    let mut out = Vec::with_capacity(rows * 5);
    for t in 0..rows {
        let r = row_span(arena, "R", t, D * 4)?;
        let xn = row_span(arena, "xn", t, D * 4)?;
        let lo = row_span(arena, "lo", t, LR * 4)?;
        let gated = arena.span("parts", t * geo.k * N * 4, D * 4)?;
        let mixed = mixed_out_base + (t * N * 4) as u64;
        // native_gr_rms_norm_weighted(R, w_norm, xn, n_embd, hc, eps): n_cols >= 1024 -> <1024>, hc blocks
        out.push(Launch::new(
            &GR_NORM,
            "mtp_full_gr_norm",
            [HC as u32, 1, 1],
            [1024, 1, 1],
            0,
            vec![A::P(r), A::P(w.norm), A::P(xn), A::I32(N as i32), A::F32(EPS)],
        )?);
        out.push(plan_bf16_gemv(xn, D, w.down, lo, LR, D, LR, 1)?);
        out.push(Launch::new(
            &GR_POST,
            "mtp_full_down_silu",
            [(LR as u32).div_ceil(THREADS), 1, 1],
            [THREADS, 1, 1],
            0,
            vec![A::P(lo), A::I32(LR as i32), A::F32(QUARTER)],
        )?);
        out.push(plan_bf16_gemv(lo, LR, w.up, gated, D, LR, D, 1)?);
        out.push(Launch::new(
            &GR_POST,
            "mtp_full_pre_final",
            [(N as u32).div_ceil(THREADS), 1, 1],
            [THREADS, 1, 1],
            0,
            vec![A::P(xn), A::P(gated), A::P(mixed), A::I32(N as i32), A::I32(HC as i32), A::F32(QUARTER)],
        )?);
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------
// ple_layer1
// ------------------------------------------------------------------------------------------------

/// One window row of the layer-1 PLE block (`for t in [tb, te)` of `pre(1, group)`), WITHOUT the
/// trailing `copy_from_mapped(hist_snap_ + t*HS, ss.ple.hist, HS)`: the caller records that with
/// `OriginalVerifyGdnJournal::capture_ple_snapshot(t)` after submitting this row, so each row's
/// snapshot sees that row's history.
///
/// Order: `gr_write(Rt, bo, inj2 -> Rt)` (the pending layer-0 write), then `ple_block(ple_+t*N, Rt,
/// hist, w, po{normalized, result=Rt})`: key projection (BF16 MMVF, or q8_1 + MMVQ for a native
/// Q2_0 / IQ3_XXS / IQ4_XS / Q8_0 key), value projection (BF16 MMVF), `native_ple_postops`
/// (rms of the key, rms of the hidden, gate, broadcast, rms of the gated, conv + residual into
/// `Rt`), then `ple_history_advance(hist, normalized)`.
///
/// The Original copies `normalized` out of the workspace (a device-to-device memcpy node) and then
/// shifts the history with `history_advance_kernel`; here `ple_history(T = 1)` reads `normalized`
/// from the workspace and performs the identical shift-and-append (pure data movement, same
/// 40x256 launch), so the memcpy node is not recorded. `native_ple_postops_batch`'s kernels at
/// `T = 1` have the single-token kernels' launch geometry and per-element arithmetic.
pub(crate) fn plan_ple_row(
    arena: &dyn ArenaMap,
    geo: &OriginalVerifyGeometry,
    cfg: &GrConfig,
    ple: &PleConfig,
    a: &PleAddrs,
    row: usize,
) -> Result<Vec<Launch>> {
    check_geometry(geo)?;
    if row >= geo.max_t {
        return Err(Error::InvalidQwenShape);
    }
    if !(ple.native_value_bf16 && ple.native_postops) {
        return Err(refuse("ple_layer1"));
    }
    let mut out = Vec::with_capacity(14);
    out.push(write_row(arena, cfg, row, "ple_layer1")?);

    let r = row_span(arena, "R", row, D * 4)?;
    let emb = row_span(arena, "ple", row, N * 4)?;
    let key = a.scratch + SCRATCH_KEY;
    let query = a.scratch + SCRATCH_QUERY;
    let norm = a.scratch + SCRATCH_NORM;
    let gated = a.scratch + SCRATCH_GATED;
    let conv = a.scratch + SCRATCH_CONV;
    let value = a.scratch + SCRATCH_VALUE;
    let gate = a.scratch + SCRATCH_GATE;

    // key = ple_key @ emb
    match a.key {
        PleKey::Bf16(w) => out.push(plan_bf16_gemv(emb, N, w, key, D, N, D, 1)?),
        PleKey::Native { ty, data } => {
            if !matches!(ty, 42 | 18 | 23 | 8) {
                return Err(Error::UnsupportedQwenOperation);
            }
            let q8 = arena.span("xq", 0, q8_1_row_bytes(N))?;
            out.push(plan_quantize_q8_1(emb, q8, N, 1)?);
            out.push(plan_mmvq(&NativeWeight { ty, data }, q8, key, N, D, 1, ple.dispatch)?);
        }
    }
    // value = ple_value @ emb
    out.push(plan_bf16_gemv(emb, N, a.value, value, N, N, N, 1)?);

    // native_ple_postops(d_key, hidden, d_value, hist, w, {key=d_query, query=d_norm, gate=d_gate,
    //                    gated=d_gated, normalized=d_norm, conv=d_conv, result=hidden})
    let rms = |input: u64, gamma: u64, output: u64| {
        Launch::new(&PLE_BATCH, "ple_rms", [HC as u32, 1, 1], [1024, 1, 1], 0, vec![A::P(input), A::P(gamma), A::P(output)])
    };
    out.push(rms(key, a.norm_key, query)?);
    out.push(rms(r, a.norm_query, norm)?);
    out.push(Launch::new(
        &PLE_BATCH,
        "ple_gate",
        [HC as u32, 1, 1],
        [512, 1, 1],
        0,
        vec![A::P(query), A::P(norm), A::P(gate), A::F32(1.0f32 / (N as f32).sqrt())],
    )?);
    let blocks = (D as u32) / THREADS;
    out.push(Launch::new(
        &PLE_BATCH,
        "ple_broadcast",
        [blocks, 1, 1],
        [THREADS, 1, 1],
        0,
        vec![A::P(value), A::P(gate), A::P(gated), A::I32(1)],
    )?);
    out.push(rms(gated, a.norm_conv, norm)?);
    out.push(Launch::new(
        &PLE_BATCH,
        "ple_conv",
        [blocks, 1, 1],
        [THREADS, 1, 1],
        0,
        vec![A::P(a.history), A::P(norm), A::P(a.conv1d), A::P(r), A::P(gated), A::P(conv), A::I32(1)],
    )?);
    // ple_history_advance(hist, normalized)
    out.push(Launch::new(
        &PLE_BATCH,
        "ple_history",
        [blocks, 1, 1],
        [THREADS, 1, 1],
        0,
        vec![A::P(a.history), A::P(norm), A::I32(1)],
    )?);
    Ok(out)
}

/// `pre(1, group)`'s PLE loop for the rows `[tb, te)`: one `(row, launches)` entry per row, to be
/// submitted in order, each followed by `capture_ple_snapshot(row)`.
pub(crate) fn plan_ple_layer1(
    arena: &dyn ArenaMap,
    geo: &OriginalVerifyGeometry,
    cfg: &GrConfig,
    ple: &PleConfig,
    a: &PleAddrs,
    rows: Rows,
) -> Result<Vec<(usize, Vec<Launch>)>> {
    check_rows(geo, rows)?;
    (rows.begin..rows.end).map(|t| Ok((t, plan_ple_row(arena, geo, cfg, ple, a, t)?))).collect()
}

// ------------------------------------------------------------------------------------------------
// Binding: the weights the runtime hands over
// ------------------------------------------------------------------------------------------------

/// The four buffers of one hc half: `norm` F32 `[hc*N]`, `down` BF16 `[hc_lr][hc*N]`, `up` BF16
/// `[hc*N][hc_lr]`, `inject` BF16 `[hc][hc*N]`.
pub struct HcHalfBuffers<'a, 'ctx> {
    pub norm: &'a DeviceBuffer<'ctx>,
    pub down: &'a DeviceBuffer<'ctx>,
    pub up: &'a DeviceBuffer<'ctx>,
    pub inject: &'a DeviceBuffer<'ctx>,
}
pub struct HcLayerBuffers<'a, 'ctx> {
    pub attention: HcHalfBuffers<'a, 'ctx>,
    pub ffn: HcHalfBuffers<'a, 'ctx>,
}
/// `output_hc_norm.weight` / `output_hc_down.weight` / `output_hc_up.weight` (no injection).
pub struct HcOutputBuffers<'a, 'ctx> {
    pub norm: &'a DeviceBuffer<'ctx>,
    pub down: &'a DeviceBuffer<'ctx>,
    pub up: &'a DeviceBuffer<'ctx>,
}
pub enum PleKeyBuffer<'a, 'ctx> {
    /// BF16 `[hc_dim][n_embd]` (`PLE_KEY_BF16_BYTES`).
    Bf16(&'a DeviceBuffer<'ctx>),
    /// A native GGUF key of ggml type `ty` (42, 18, 23, 8): `hc_dim` rows of `n_embd`.
    Native { ty: u32, data: &'a DeviceBuffer<'ctx> },
}
/// The PLE weights and state of the layer-1 block. `history` must be the SAME buffer the verify
/// journal snapshots (`ss.ple.hist`).
pub struct PleBuffers<'a, 'ctx> {
    pub key: PleKeyBuffer<'a, 'ctx>,
    pub value: &'a DeviceBuffer<'ctx>,
    pub norm_key: &'a DeviceBuffer<'ctx>,
    pub norm_query: &'a DeviceBuffer<'ctx>,
    pub norm_conv: &'a DeviceBuffer<'ctx>,
    pub conv1d: &'a DeviceBuffer<'ctx>,
    /// At least `PLE_SCRATCH_BYTES` (`ss.ple.scratch`).
    pub scratch: &'a DeviceBuffer<'ctx>,
    pub history: &'a DeviceBuffer<'ctx>,
}

/// The weights of the GR family for the 48 layers, the final mixer and (optionally) the PLE block,
/// validated for context and exact byte sizes.
pub struct OriginalVerifyGrBinding<'a, 'ctx> {
    context: &'ctx Context<'ctx>,
    layers: Vec<HcLayerBuffers<'a, 'ctx>>,
    output: HcOutputBuffers<'a, 'ctx>,
    ple: Option<PleBuffers<'a, 'ctx>>,
}
impl<'a, 'ctx> OriginalVerifyGrBinding<'a, 'ctx> {
    pub fn new(
        context: &'ctx Context<'ctx>,
        layers: Vec<HcLayerBuffers<'a, 'ctx>>,
        output: HcOutputBuffers<'a, 'ctx>,
        ple: Option<PleBuffers<'a, 'ctx>>,
    ) -> Result<Self> {
        if layers.len() != LAYERS {
            return Err(Error::InvalidQwenShape);
        }
        let binding = Self { context, layers, output, ple };
        // fail early: every address is validated once here and again when it is used
        for layer in 0..LAYERS {
            binding.half_addrs(layer, HcHalf::Attention)?;
            binding.half_addrs(layer, HcHalf::Ffn)?;
        }
        binding.head_addrs()?;
        if binding.ple.is_some() {
            binding.ple_addrs()?;
        }
        Ok(binding)
    }
    fn half(&self, layer: usize, half: HcHalf) -> Result<&HcHalfBuffers<'a, 'ctx>> {
        let l = self.layers.get(layer).ok_or(Error::InvalidQwenShape)?;
        Ok(match half {
            HcHalf::Attention => &l.attention,
            HcHalf::Ffn => &l.ffn,
        })
    }
    /// `hc_attn_*` / `hc_ffn_*` of `layer`.
    pub(crate) fn half_addrs(&self, layer: usize, half: HcHalf) -> Result<HcAddrs> {
        let h = self.half(layer, half)?;
        let c = self.context;
        Ok(HcAddrs {
            norm: admit(c, h.norm, HC_NORM_BYTES)?,
            down: admit(c, h.down, HC_DOWN_BYTES)?,
            up: admit(c, h.up, HC_UP_BYTES)?,
            inject: admit(c, h.inject, HC_INJECT_BYTES)?,
        })
    }
    pub(crate) fn head_addrs(&self) -> Result<HeadAddrs> {
        let c = self.context;
        Ok(HeadAddrs {
            norm: admit(c, self.output.norm, HC_NORM_BYTES)?,
            down: admit(c, self.output.down, HC_DOWN_BYTES)?,
            up: admit(c, self.output.up, HC_UP_BYTES)?,
        })
    }
    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }
    pub(crate) fn ple_addrs(&self) -> Result<PleAddrs> {
        let p = self.ple.as_ref().ok_or(Error::InvalidQwenShape)?;
        let c = self.context;
        let key = match &p.key {
            PleKeyBuffer::Bf16(b) => PleKey::Bf16(admit(c, b, PLE_KEY_BF16_BYTES)?),
            PleKeyBuffer::Native { ty, data } => {
                if !matches!(ty, 42 | 18 | 23 | 8) {
                    return Err(Error::UnsupportedQwenOperation);
                }
                let bytes = native_head_row_bytes(*ty, N)?.checked_mul(D).ok_or(Error::InvalidSize)?;
                PleKey::Native { ty: *ty, data: admit(c, data, bytes)? }
            }
        };
        let scratch = p.scratch;
        if !std::ptr::eq(c, scratch.context) {
            return Err(Error::ContextMismatch);
        }
        if scratch.len() < PLE_SCRATCH_BYTES {
            return Err(Error::ShapeMismatch { expected: PLE_SCRATCH_BYTES, actual: scratch.len() });
        }
        let scratch_handle = handle(scratch)?;
        scratch_handle.validate_projection_extent(PLE_SCRATCH_BYTES, 4)?;
        Ok(PleAddrs {
            key,
            value: admit(c, p.value, PLE_VALUE_BYTES)?,
            norm_key: admit(c, p.norm_key, PLE_NORM_BYTES)?,
            norm_query: admit(c, p.norm_query, PLE_NORM_BYTES)?,
            norm_conv: admit(c, p.norm_conv, PLE_NORM_BYTES)?,
            conv1d: admit(c, p.conv1d, PLE_CONV_BYTES)?,
            scratch: scratch_handle.qwen_address(),
            history: admit(c, p.history, PLE_HISTORY_BYTES)?,
        })
    }
}

#[cfg(test)]
#[path = "original_verify_window_gr/tests.rs"]
mod tests;
