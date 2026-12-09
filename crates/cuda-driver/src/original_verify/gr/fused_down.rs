//! claude/u5a-gr-down-fused (step-ledger row U5a): `LELEKA_SM120_GR_DOWN_FUSED`, the hyper-connection split and the
//! tiled chain down projection of a staged read as ONE launch (`sm120_gr_down_fused.cu`).
//!
//! The chain read of a layer half is `chain_gr_split` (grid `[T, 4]`: R', sum of squares, `rs`, `xn`), then
//! `chain_gr_down_t2w8_nb4` (grid `[41, ceil(T / 2)]`: the dots on `xn`), then `chain_gr_up8`. With the switch the
//! first two are `leleka_gr_down_fused_t2w8` (the grid of the down kernel): the block stages the rows itself, adds up
//! the sum of squares of its two tokens and runs the dots, like upstream's `gr_down_v3_kernel` (mask 133). Every output
//! word is computed by the operations of the two kernels in their order (bitwise, unlike upstream's v3, which sums in
//! another order); `rs` is written by the blocks of column 0, `xn` is no longer written. 96 launches fewer in a
//! verify graph (48 layers x 2 halves).
//!
//! The switch is a no-op, and says so once, where there is no chain pair to replace: the read is not the staged
//! variant, `LELEKA_CHAIN` has no `gr` group, `LELEKA_CHAIN_DOWN=w8` is set, or the card's dynamic shared memory limit
//! is below the 81,920 bytes of two tokens. The asset is sm_120 only (`Sm120Switches`: a card below 12.x never takes
//! it) and is loaded before capture only when the switch resolved on; a requested switch whose asset is not sealed
//! fails the recording by name.
use super::super::chain;
use super::super::sm120::Sm120Switches;
use super::plan_hc_read::{hc_read_rows, hc_read_up};
use super::{
    A, ATTR_COMPUTE_CAPABILITY_MAJOR, ATTR_COMPUTE_CAPABILITY_MINOR, AssetSpec, GrConfig, GrVariant, OriginalHcShape,
    GrWindow, HcAddrs, HcHalf, Launch, LaunchExtent, OriginalVerifyGdnJournal, Result, Rows, THREADS, check_rows,
    multi_words, plan_hc_read,
};

pub(crate) const E_GR_DOWN_FUSED: &str = "leleka_gr_down_fused_t2w8";

/// `sm120_gr_down_fused.cu` (nvcc 13.2.86, `--fmad=true --ftz=false`), sealed by `scripts/gpu-bringup/seal_pins.py`
/// (extra-seal-plan.json, group sm120-decode).
pub(crate) static GR_DOWN_FUSED: AssetSpec = AssetSpec {
    name: "sm120_gr_down_fused.ptx",
    ptx: concat!(include_str!("../../sm120_gr_down_fused.ptx"), "\0").as_bytes(),
    sha: [
        199, 142, 148, 149, 154, 181, 122, 105, 95, 156, 68, 210, 189, 80, 52, 231, 101, 198, 246, 184, 110, 221, 185,
        78, 195, 163, 231, 255, 127, 207, 23, 127,
    ],
    entries: &[E_GR_DOWN_FUSED],
    unsealed: "Original verifier asset unsealed: sm120_gr_down_fused.ptx (fused hc split + down projection)",
};

/// Bytes of one token's activations (`hc * n_embd` floats), all of which the fused kernel keeps in shared memory.
const fn token_bytes(shape: OriginalHcShape) -> u32 {
    (shape.d() * 4) as u32
}
/// Two tokens a block: the dynamic shared memory the kernel is launched with, and the limit it asks the driver for.
pub(crate) const fn fused_down_max_shared(shape: OriginalHcShape) -> u32 {
    2 * token_bytes(shape)
}

/// Grid and dynamic shared bytes of `leleka_gr_down_fused_t2w8` for `tokens` rows: the grid of the tiled down kernel
/// (`lr / 8 + 1` blocks of 8 rows, grid.y = ceil(tokens / 2)), `min(tokens, 2)` tokens of activations in shared memory.
pub(crate) fn fused_down_geometry(shape: OriginalHcShape, tokens: usize) -> ([u32; 3], u32) {
    ([shape.down_blocks(), tokens.div_ceil(2) as u32, 1], tokens.min(2) as u32 * token_bytes(shape))
}

/// The chain pair this kernel replaces is in use: `LELEKA_CHAIN` has the `gr` group, the down kernel is the tiled one.
fn chain_pair_in_use() -> bool {
    chain::flags().gr && chain::down_tiled()
}

/// What the switch comes to on this card and configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FusedDownDecision {
    Off,
    On,
    /// Wanted, but there is nothing to replace or no room for it: the default launches run.
    Refused(&'static str),
}

/// The decision for a wanted switch, from the card's GR configuration and whether the chain pair is in use.
pub(crate) fn decide(wanted: bool, cfg: &GrConfig, chain_pair: bool) -> FusedDownDecision {
    if !wanted {
        return FusedDownDecision::Off;
    }
    if cfg.variant != GrVariant::Staged {
        return FusedDownDecision::Refused("the hc read is not the staged variant (STRATA_HC_SPLIT)");
    }
    if !chain_pair {
        return FusedDownDecision::Refused("no chain split + tiled down pair (LELEKA_CHAIN gr, LELEKA_CHAIN_DOWN=w8)");
    }
    if cfg.usable_shared < fused_down_max_shared(cfg.shape) {
        return FusedDownDecision::Refused("the card's dynamic shared memory is below 81920 bytes");
    }
    FusedDownDecision::On
}

/// Resolves the switch for the card and the environment, before the assets are loaded. Said once per process.
pub(crate) fn resolve(journal: &OriginalVerifyGdnJournal<'_>, cfg: &GrConfig) -> Result<bool> {
    let major = journal.window_device_attribute(ATTR_COMPUTE_CAPABILITY_MAJOR)?;
    let minor = journal.window_device_attribute(ATTR_COMPUTE_CAPABILITY_MINOR)?;
    let wanted = Sm120Switches::from_env(major, minor).gr_down_fused;
    let decision = decide(wanted, cfg, chain_pair_in_use());
    if decision != FusedDownDecision::Off {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| eprintln!("leleka-serve gr down fused: {decision:?} (compute capability {major}.{minor})"));
    }
    Ok(decision == FusedDownDecision::On)
}

/// The asset the window preloads before capture (none when the switch is off or refused).
pub(crate) fn assets(on: bool) -> Vec<&'static AssetSpec> {
    if on { vec![&GR_DOWN_FUSED] } else { Vec::new() }
}

/// The `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE)` call the kernel needs once per device, to apply before capture.
pub(crate) fn shared_attributes(cfg: &GrConfig) -> Vec<(&'static AssetSpec, &'static str, usize)> {
    let bytes = fused_down_max_shared(cfg.shape) as usize;
    if cfg.down_fused { vec![(&GR_DOWN_FUSED, E_GR_DOWN_FUSED, bytes)] } else { Vec::new() }
}
impl GrConfig {
    /// This configuration with the switch resolved by `resolve`.
    pub(crate) fn with_fused_down(self, on: bool) -> Self {
        Self { down_fused: on, ..self }
    }
}

/// The fused launch replaces the split and the down launches of a read of `n` rows.
fn uses_fused_down(cfg: &GrConfig, n: usize) -> bool {
    cfg.down_fused
        && cfg.variant == GrVariant::Staged
        && chain_pair_in_use()
        && fused_down_geometry(cfg.shape, n).1 <= cfg.usable_shared
}

/// The launches of one hc read, in graph order: `[fused down, up]` when the switch is on and applies, else the launches
/// of `plan_hc_read` (`[norm, down..., up]`). The by-value argument is the same `GrMulti` either way.
pub(crate) fn plan_hc_read_launches(
    window: GrWindow<'_>,
    w: &HcAddrs,
    half: HcHalf,
    apply: bool,
    rows: Rows,
) -> Result<Vec<Launch>> {
    check_rows(window.geo, rows)?;
    if !uses_fused_down(window.cfg, rows.len()) {
        return Ok(plan_hc_read(window, w, half, apply, rows)?.launches());
    }
    let n = rows.len();
    let shape = window.cfg.shape;
    let per_row = hc_read_rows(window.arena, shape, half, rows)?;
    let xn = window.arena.span("xn", rows.begin * shape.d() * 4, n * shape.d() * 4)?;
    let full = multi_words(&per_row, w, apply, xn);
    let (grid, shared) = fused_down_geometry(shape, n);
    let extent = LaunchExtent::new(grid, [THREADS, 1, 1], shared);
    let fused = Launch::new(&GR_DOWN_FUSED, E_GR_DOWN_FUSED, extent, vec![A::Words(full.clone())])?;
    Ok(vec![fused, hc_read_up(shape, true, full)?])
}
