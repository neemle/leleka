//! The only place of this crate that reads the process environment (`env-read` ratchet of `architecture.json`).
//! The reads keep their call sites and their parsing; a later step replaces these functions by a parsed settings value.

use leleka_cuda_model::env_switch::{EnvSwitch, rules};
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
pub(crate) static STRATA_COMMIT_SYNC: EnvSwitch = EnvSwitch::new("STRATA_COMMIT_SYNC", rules::is_set);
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
