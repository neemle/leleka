//! Assets and per-device configuration of the GR (hyper-connection read/write) kernel family: variant choice from the
//! environment, shared-memory attributes, tiled down geometry, row checks and the argument-word helpers.

use super::{
    ARGS_WORDS, ATTR_COMPUTE_CAPABILITY_MAJOR, ATTR_COMPUTE_CAPABILITY_MINOR, ATTR_MAX_SHARED_PER_BLOCK,
    ATTR_MAX_SHARED_PER_BLOCK_OPTIN, ArenaMap, AssetSpec, D, DOWN_BLOCKS, E_DOWN1280, E_DOWN2560, E_STAGED, EPS, Error,
    GR_FUSED, GR_NORM, GR_POST, GrConfig, GrDeviceAttributes, GrVariant, HC, HcAddrs, HcReadPlan, LR, Launch, MAX_T,
    MULTI_WORDS, N, NativeHeadDispatch, OriginalVerifyGdnJournal, OriginalVerifyGeometry, PLE_BATCH, PleConfig, Result,
    RowArgs, Rows, STAGED_TILE, T_WORD, XN_WORD, proj,
};

/// Every module this family may launch from (the lead preloads them BEFORE capture).
pub(crate) fn assets() -> Vec<&'static AssetSpec> {
    vec![&GR_FUSED, &GR_NORM, &GR_POST, &PLE_BATCH, &proj::BF16, &proj::HEAD_NATIVE, &proj::HEAD_IQ]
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
/// `want` lowered to the card's opt-in limit when the card reports one.
fn cap_to_optin(want: u32, optin: u32) -> u32 {
    if optin > 0 && want > optin { optin } else { want }
}
impl GrConfig {
    /// Replicates the one-time per-device block of `down_chunk` from the four device attributes
    /// (`ATTR_*`). An attribute call is only emitted when the card reports an opt-in (Original
    /// issues it unconditionally but ignores its failure and drops the error).
    pub(crate) fn from_device(variant: GrVariant, native_mmvf: bool, attributes: GrDeviceAttributes) -> Self {
        let GrDeviceAttributes { cc_major, cc_minor, optin, per_block } = attributes;
        let optin = optin.max(0) as u32;
        let per_block = per_block.max(0) as u32;
        let tile: u32 = if cc_major * 10 + cc_minor == 75 { 1280 } else { 2560 };
        let want = cap_to_optin(MAX_T as u32 * tile * 4, optin);
        let want_staged = cap_to_optin(2 * MAX_T as u32 * STAGED_TILE * 4, optin);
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
            down_fused: false,
            head_chain_batch: false,
        }
    }

    /// `from_device` with the attributes read from the verifier's device.
    pub(crate) fn query(journal: &OriginalVerifyGdnJournal<'_>, variant: GrVariant, native_mmvf: bool) -> Result<Self> {
        Ok(Self::from_device(
            variant,
            native_mmvf,
            GrDeviceAttributes {
                cc_major: journal.window_device_attribute(ATTR_COMPUTE_CAPABILITY_MAJOR)?,
                cc_minor: journal.window_device_attribute(ATTR_COMPUTE_CAPABILITY_MINOR)?,
                optin: journal.window_device_attribute(ATTR_MAX_SHARED_PER_BLOCK_OPTIN)?,
                per_block: journal.window_device_attribute(ATTR_MAX_SHARED_PER_BLOCK)?,
            },
        ))
    }

    pub(super) fn down_entry(&self) -> &'static str {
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
    if super::super::chain::flags().gr {
        // the chain down kernels stage up to 3 x 6 tokens (92,160 B) or 2 x 8 tokens (81,920 B) of activations
        let bytes = cfg.usable_shared.min(3 * 6 * (STAGED_TILE * 4)) as usize;
        out.push((&super::super::chain::CHAIN, super::super::chain::E_GR_DOWN_NB3, bytes));
        out.push((
            &super::super::chain::CHAIN,
            super::super::chain::E_GR_DOWN_NB2,
            cfg.usable_shared.min(2 * 8 * (STAGED_TILE * 4)) as usize,
        ));
    }
    out
}

/// Grid and dynamic shared bytes of `chain_gr_down_t2w8_nb4` for a launch of `tokens` rows: 41 blocks of 8 rows per
/// pair of tokens (grid.y = ceil(tokens / 2)), four tile buffers of two tokens (`tools/chain-probe/chain_probe.cpp`
/// launches it with the same formulas).
pub(crate) fn tiled_down_geometry(tokens: usize) -> ([u32; 3], u32) {
    ([DOWN_BLOCKS, tokens.div_ceil(2) as u32, 1], 4 * tokens.min(2) as u32 * (STAGED_TILE * 4))
}
impl PleConfig {
    pub(crate) fn mode17() -> Self {
        Self { native_value_bf16: true, native_postops: true, dispatch: NativeHeadDispatch::default() }
    }
}

// ------------------------------------------------------------------------------------------------
// Shared helpers
// ------------------------------------------------------------------------------------------------
pub(super) fn check_geometry(geo: &OriginalVerifyGeometry) -> Result<()> {
    if geo.n != N || geo.hc != HC || geo.lr != LR || !(1..=MAX_T).contains(&geo.max_t) {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}
pub(super) fn check_rows(geo: &OriginalVerifyGeometry, rows: Rows) -> Result<()> {
    check_geometry(geo)?;
    if rows.begin >= rows.end || rows.end > geo.max_t || rows.len() > MAX_T {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}
pub(super) fn row_span(arena: &(impl ArenaMap + ?Sized), name: &str, row: usize, row_bytes: usize) -> Result<u64> {
    arena.span(name, row * row_bytes, row_bytes)
}
pub(super) fn refuse(producer: &'static str) -> Error {
    // The precise reasons are in the module docs; the error text is a `&'static str`.
    match producer {
        "head" => Error::InvalidDriverValue(
            "Original verifier producer unavailable: head: only the native (gr_set_native_mmvf) head mix is \
             sealed",
        ),
        "final_write" => Error::InvalidDriverValue(
            "Original verifier producer unavailable: final_write: only the native gr_write (native_gr_post) is sealed",
        ),
        "ple_layer1" => Error::InvalidDriverValue(
            "Original verifier producer unavailable: ple_layer1: only native PLE (native bf16 value + native \
             post-ops) is sealed",
        ),
        _ => Error::UnsupportedQwenOperation,
    }
}

/// `GrMulti` as the 114 words the wrapper kernels take by value.
pub(super) fn multi_words(rows: &[RowArgs], w: &HcAddrs, apply: bool, xn: u64) -> Vec<u64> {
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
pub(super) fn chunk_words(full: &[u64], n: usize, c0: usize, ct: usize) -> Vec<u64> {
    if ct == n {
        return full.to_vec();
    }
    let mut words = vec![0u64; MULTI_WORDS];
    words[..ct * ARGS_WORDS].copy_from_slice(&full[c0 * ARGS_WORDS..(c0 + ct) * ARGS_WORDS]);
    words[XN_WORD] = full[XN_WORD] + (c0 * D * 4) as u64;
    words[T_WORD] = ct as u64;
    words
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
