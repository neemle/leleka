//! The only place of this crate that reads the process environment (`env-read` ratchet of `architecture.json`), and
//! the catalogue of the operator settings: each is a named cell (`EnvSwitch`, `EnvSetting`, `LazySetting`,
//! `MarkerFiles`) that reads its variable on the first use and keeps the value for the process life. A call site asks
//! the catalogue; it never reads a variable or caches a parse of its own.

use crate::marker_files::MarkerFiles;
use leleka_cuda_model::env_switch::{EnvSetting, EnvSwitch, LazySetting, rules};
use std::env::{self, VarError};
use std::ffi::{OsStr, OsString};

/// `std::env::var`: the text of an environment variable.
#[inline]
pub(crate) fn var<K: AsRef<OsStr>>(key: K) -> Result<String, VarError> {
    env::var(key)
}

/// `std::env::var_os`: an environment variable that may not be valid text.
#[inline]
pub(crate) fn var_os<K: AsRef<OsStr>>(key: K) -> Option<OsString> {
    env::var_os(key)
}

// The operator's on/off switches: each is read from its variable on first use and cached
// (`leleka_cuda_model::env_switch`).
pub(crate) static CHAIN_UP8: EnvSwitch = EnvSwitch::new("LELEKA_CHAIN_UP8", rules::is_unset_or_not_zero);
pub(crate) static CHUNK_DRAIN: EnvSwitch = EnvSwitch::new("LELEKA_CHUNK_DRAIN", rules::is_set_and_not_zero);
pub(crate) static MMQ_NO_STREAMK: EnvSwitch = EnvSwitch::new("LELEKA_MMQ_NO_STREAMK", rules::is_set_and_not_zero);
pub(crate) static MTP_SNAPSHOT_MEMO: EnvSwitch = EnvSwitch::new("LELEKA_MTP_SNAPSHOT_MEMO", rules::is_unset_or_not_off);
pub(crate) static PREFILL_ALIGNED_COPY: EnvSwitch =
    EnvSwitch::new("LELEKA_PREFILL_ALIGNED_COPY", rules::is_unset_or_not_zero);
pub(crate) static PREFILL_ALLOC_TRACE: EnvSwitch = EnvSwitch::new("LELEKA_PREFILL_ALLOC_TRACE", rules::is_one);
pub(crate) static PREFILL_DEFER_GUARDS: EnvSwitch =
    EnvSwitch::new("LELEKA_PREFILL_DEFER_GUARDS", rules::is_unset_or_not_zero);
pub(crate) static PREFILL_DIAG_SKIP_EXPERT_DMA: EnvSwitch =
    EnvSwitch::new("LELEKA_PREFILL_DIAG_SKIP_EXPERT_DMA", rules::is_one);
pub(crate) static PREFILL_FAST_REC: EnvSwitch = EnvSwitch::new("LELEKA_PREFILL_FAST_REC", rules::is_one);
pub(crate) static PREFILL_STALL_TRACE: EnvSwitch = EnvSwitch::new("LELEKA_PREFILL_STALL_TRACE", rules::is_one);
pub(crate) static PREFILL_ZERO_MEMSET: EnvSwitch =
    EnvSwitch::new("LELEKA_PREFILL_ZERO_MEMSET", rules::is_unset_or_not_zero);
pub(crate) static QSA_LATE: EnvSwitch = EnvSwitch::new("LELEKA_QSA_LATE", rules::is_unset_or_not_zero);
pub(crate) static RING_SERIALIZE: EnvSwitch = EnvSwitch::new("LELEKA_RING_SERIALIZE", rules::is_set_and_not_zero);
pub(crate) static SM120_ATTN_DAILY_MTP: EnvSwitch = EnvSwitch::new("LELEKA_SM120_ATTN_DAILY_MTP", rules::is_one);
pub(crate) static LELEKA_COMMIT_SYNC: EnvSwitch = EnvSwitch::new("LELEKA_COMMIT_SYNC", rules::is_set);
pub(crate) static VRAM_LEDGER: EnvSwitch = EnvSwitch::new("LELEKA_VRAM_LEDGER", rules::is_one);
pub(crate) static WINDOW_MODULE_CACHE: EnvSwitch =
    EnvSwitch::new("LELEKA_WINDOW_MODULE_CACHE", rules::is_unset_or_not_off);

// Switches whose rule is not one of the plain ones: the default is a named constant of the module that uses the switch.
pub(crate) static PREFILL_FUSED_SCANS: EnvSwitch =
    EnvSwitch::new("LELEKA_PREFILL_FUSED_SCANS", rules::is_unset_or_not_zero);
pub(crate) static PREFILL_FAST_DEQUANT: EnvSwitch =
    EnvSwitch::new("LELEKA_PREFILL_FAST_DEQUANT", rules::is_unset_or_not_zero);
pub(crate) static STAGE_VERIFY: EnvSwitch = EnvSwitch::new("LELEKA_STAGE_VERIFY", rules::is_set);
pub(crate) static CHAIN_DOWN: EnvSwitch = EnvSwitch::new("LELEKA_CHAIN_DOWN", chain_down);
pub(crate) static DRAFT_FUSED_COMMIT: EnvSwitch = EnvSwitch::new("LELEKA_DRAFT_FUSED_COMMIT", draft_fused_commit);
pub(crate) static SINK_SCAN_LEGACY: EnvSwitch = EnvSwitch::new("LELEKA_SINK_SCAN", is_legacy);
pub(crate) static PREFILL_GDN_NOSTORE: EnvSwitch = EnvSwitch::new("LELEKA_PREFILL_GDN_NOSTORE", gdn_nostore);
pub(crate) static PREFILL_GDN_KH: EnvSwitch = EnvSwitch::new("LELEKA_PREFILL_GDN_KH", gdn_kh);
pub(crate) static QSA_TOPK_WIDE: EnvSwitch = EnvSwitch::new("LELEKA_QSA_TOPK", qsa_topk_wide);

fn text(value: Option<&OsStr>) -> Option<&str> {
    value.and_then(OsStr::to_str)
}

fn draft_fused_commit(value: Option<&OsStr>) -> bool {
    crate::original_verify::draft::fused_commit_from(text(value))
}

fn chain_down(value: Option<&OsStr>) -> bool {
    text(value).is_none_or(|v| v != "w8")
}

fn is_legacy(value: Option<&OsStr>) -> bool {
    text(value) == Some("legacy")
}

fn gdn_nostore(value: Option<&OsStr>) -> bool {
    text(value).map_or(crate::prefill_stage::GDN_NOSTORE_DEFAULT, |v| v != "0")
}

fn gdn_kh(value: Option<&OsStr>) -> bool {
    text(value).map_or(crate::prefill_stage::GDN_KH_DEFAULT, |v| v == "1")
}

fn qsa_topk_wide(value: Option<&OsStr>) -> bool {
    text(value).map_or(crate::qsa_late::TOPK_DEFAULT_WIDE, |v| v == "wide")
}

// Settings with a value of their own: the variable, the rule for its text and the default, read on first use.
pub(crate) static PREFILL_DEFER_FREE_LIMIT: EnvSetting<usize> =
    EnvSetting::new("LELEKA_PREFILL_DEFER_FREE_MIB", defer_free_limit_bytes);
pub(crate) static PREFILL_GUARD_GRID: EnvSetting<Option<u32>> =
    EnvSetting::new("LELEKA_PREFILL_GUARD_GRID", guard_grid_blocks);
pub(crate) static TEST_WINDOW_INSTANTIATE_OOM_AT: EnvSetting<usize> =
    EnvSetting::new("LELEKA_TEST_WINDOW_INSTANTIATE_OOM_AT", oom_at_instantiation);
pub(crate) static PREFILL_QSA_PREFETCH: EnvSwitch =
    EnvSwitch::new("LELEKA_PREFILL_QSA_PREFETCH", crate::qsa_prompt_kv::prefetch_from);
#[cfg(target_os = "linux")]
pub(crate) static CALLBACK_WARMUP: EnvSwitch = EnvSwitch::new("LELEKA_CB_WARMUP", callback_warmup);
/// `None`: off; `Some(None)`: on with 90 % of the available RAM; `Some(Some(bytes))`: on with a fixed budget.
#[cfg(windows)]
pub(crate) static STAGE_PRIORITY: EnvSetting<Option<Option<u64>>> =
    EnvSetting::new("LELEKA_STAGE_PRIORITY", stage_priority_budget);

// Settings parsed from several variables (or from the host) by one function of the module that owns them.
pub(crate) static CHAIN_FLAGS: LazySetting<crate::original_verify::chain::ChainFlags> =
    LazySetting::new(crate::original_verify::chain::flags_from_environment);
pub(crate) static CHAIN_GR_LEFT_TO_MODEL: LazySetting<bool> =
    LazySetting::new(crate::original_verify::chain::gr_left_to_model_from_environment);
pub(crate) static DMA_OPTIONS: LazySetting<(bool, bool, bool)> =
    LazySetting::new(crate::original_verify::dma_options_from_host);
pub(crate) static PCIE_FAST_KERNEL: LazySetting<Option<crate::original_verify::moe::PcieFastKernel>> =
    LazySetting::new(crate::original_verify::moe::pcie_fast_kernel_from_environment);

// Marker files of the A/B controls: the path variables are read once, the files are looked at every 250 ms.
pub(crate) static STREAM_K_MARKERS: MarkerFiles<2> =
    MarkerFiles::new(["LELEKA_MMQ_NO_STREAMK_FILE", "LELEKA_MMQ_STREAMK_FILE"]);
pub(crate) static CHUNK_DRAIN_MARKER: MarkerFiles<1> = MarkerFiles::new(["LELEKA_CHUNK_DRAIN_FILE"]);
pub(crate) static RING_SERIALIZE_MARKERS: MarkerFiles<3> = MarkerFiles::new([
    "LELEKA_RING_SERIALIZE_FILE",
    "LELEKA_RING_SERIALIZE_COPY_FILE",
    "LELEKA_RING_SERIALIZE_CMD_FILE",
]);

/// `LELEKA_PREFILL_DEFER_FREE_MIB`: MiB of deferred frees a prefill may hold before one device synchronization (512).
fn defer_free_limit_bytes(value: Option<&OsStr>) -> usize {
    text(value).and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(512) << 20
}

/// `LELEKA_PREFILL_GUARD_GRID`: a fixed block count for the prompt attention's guards.
fn guard_grid_blocks(value: Option<&OsStr>) -> Option<u32> {
    text(value).and_then(|v| v.parse().ok())
}

/// `LELEKA_TEST_WINDOW_INSTANTIATE_OOM_AT`: the 1-based graph instantiation that fails once (0: none).
fn oom_at_instantiation(value: Option<&OsStr>) -> usize {
    text(value).and_then(|v| v.trim().parse().ok()).unwrap_or(0)
}

/// `LELEKA_CB_WARMUP=off|0|no` skips the callback-thread warm-up.
#[cfg(target_os = "linux")]
fn callback_warmup(value: Option<&OsStr>) -> bool {
    !matches!(text(value), Some("off" | "0" | "no"))
}

/// `LELEKA_STAGE_PRIORITY=on|auto|1|<GiB>`.
#[cfg(windows)]
fn stage_priority_budget(value: Option<&OsStr>) -> Option<Option<u64>> {
    match text(value) {
        Some("on") | Some("auto") | Some("1") => Some(None),
        Some(other) => other.parse::<f64>().ok().filter(|g| *g > 0.0).map(|g| Some((g * (1u64 << 30) as f64) as u64)),
        None => None,
    }
}
