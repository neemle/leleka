//! Settings of the prompt path and the caches around it: prefill streaming, the weight and K/V footprint switches, the
//! PLE read-ahead and the cross-session prefix cache.
use super::parse::{
    equals, on_unless_zero, one_of, text_is_one_of, trimmed_number, trimmed_text_is_one_of,
};
use super::source::EnvSource;

/// The spellings that turn `LELEKA_PROMPT_EMBED_ALIAS` on.
pub(crate) const PROMPT_EMBED_ALIAS_ON: [&str; 3] = ["1", "on", "yes"];
/// The spellings (after trimming) that turn `LELEKA_FOOTPRINT_LEGACY` on.
pub(crate) const FOOTPRINT_LEGACY_ON: [&str; 4] = ["1", "on", "yes", "true"];

/// What the operator chose for prefill, the weight caches and the prefix cache.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct KvSettings {
    /// `LELEKA_PREFILL_STREAM`: on unless exactly `0` (the per-layer copy ring is the alternative).
    pub(crate) prefill_stream: bool,
    /// `STRATA_PREFILL_STREAM_MIN`: the smallest chunk that streams, a trimmed `usize`, 4096 otherwise.
    pub(crate) prefill_stream_min: usize,
    /// `LELEKA_PREFILL_MOE_SPAN_CACHE`: on unless exactly `0`.
    pub(crate) prefill_moe_span_cache: bool,
    /// `LELEKA_PREFILL_GDN_POOL`: on unless exactly `0`.
    pub(crate) prefill_gdn_pool: bool,
    /// `LELEKA_PREFILL_GDN_MIRROR`: on unless exactly `0`.
    pub(crate) prefill_gdn_mirror: bool,
    /// `LELEKA_PREFILL_STAGED_INPUT`: on unless exactly `0`.
    pub(crate) prefill_staged_input: bool,
    /// `LELEKA_DENSE_SLAB`: the dense weights are packed into slabs unless the value is exactly `0` or `off`.
    pub(crate) dense_slab: bool,
    /// `LELEKA_PROMPT_EMBED_ALIAS` is `1`, `on` or `yes`.
    pub(crate) prompt_embed_alias: bool,
    /// `LELEKA_FOOTPRINT_LEGACY` is `1`, `on`, `yes` or `true` (trimmed).
    pub(crate) footprint_legacy: bool,
    /// `LELEKA_PLE_AHEAD`: `on|1|yes` and `off|0|no` decide, anything else follows the platform default (Windows on).
    pub(crate) ple_ahead: bool,
    /// `LELEKA_PLE_AHEAD_VERIFY=1`.
    pub(crate) ple_ahead_verify: bool,
    /// `LELEKA_PREFIX_RETENTION_S`: session retention in seconds, a trimmed `u64`.
    pub(crate) prefix_retention_s: Option<u64>,
    /// `STRATA_CKPT_REREAD` is set (to anything).
    pub(crate) ckpt_reread: bool,
}

impl KvSettings {
    pub(super) fn from_source(env: &impl EnvSource) -> Self {
        Self {
            prefill_stream: on_unless_zero(env, "LELEKA_PREFILL_STREAM"),
            prefill_stream_min: trimmed_number::<usize>(env, "STRATA_PREFILL_STREAM_MIN")
                .unwrap_or(4096),
            prefill_moe_span_cache: on_unless_zero(env, "LELEKA_PREFILL_MOE_SPAN_CACHE"),
            prefill_gdn_pool: on_unless_zero(env, "LELEKA_PREFILL_GDN_POOL"),
            prefill_gdn_mirror: on_unless_zero(env, "LELEKA_PREFILL_GDN_MIRROR"),
            prefill_staged_input: on_unless_zero(env, "LELEKA_PREFILL_STAGED_INPUT"),
            dense_slab: !one_of(env, "LELEKA_DENSE_SLAB", &["0", "off"]),
            prompt_embed_alias: text_is_one_of(
                env.get("LELEKA_PROMPT_EMBED_ALIAS").as_deref(),
                &PROMPT_EMBED_ALIAS_ON,
            ),
            footprint_legacy: trimmed_text_is_one_of(
                env.get("LELEKA_FOOTPRINT_LEGACY").as_deref(),
                &FOOTPRINT_LEGACY_ON,
            ),
            ple_ahead: ple_ahead(env.get("LELEKA_PLE_AHEAD").as_deref()),
            ple_ahead_verify: equals(env, "LELEKA_PLE_AHEAD_VERIFY", "1"),
            prefix_retention_s: trimmed_number::<u64>(env, "LELEKA_PREFIX_RETENTION_S"),
            ckpt_reread: env.is_set("STRATA_CKPT_REREAD"),
        }
    }
}

/// The read-ahead switch: an explicit word wins, otherwise the platform default (the archive is a file on Windows).
fn ple_ahead(value: Option<&str>) -> bool {
    match value {
        Some("on" | "1" | "yes") => true,
        Some("off" | "0" | "no") => false,
        _ => cfg!(windows),
    }
}
