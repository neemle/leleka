//! Settings of the memory and expert-tier path: the VRAM expert tier's adaptive knobs, the CPU expert pool and the
//! per-layer cache sizing.
use super::parse::{equals, number, on_unless_off, on_unless_zero, one_of, trimmed_number};
use super::source::EnvSource;
use std::ffi::OsString;

/// What the operator chose for the expert tiers.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MemorySettings {
    /// `LELEKA_ROUTE_TAIL_SKIP`: a trimmed `u32`; the caller keeps it only inside `1..TOP_K`.
    pub(crate) route_tail_skip: Option<u32>,
    /// `LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED`: a trimmed `f64` (no finiteness check), 90.0 when unset or malformed.
    pub(crate) route_tail_skip_max_cached: f64,
    /// `LELEKA_SPAN_CACHE`: on unless `off` or `0`.
    pub(crate) span_cache: bool,
    /// `LELEKA_REFILL_DEFER` is `on` or `1` (EXPERIMENTAL, off by default).
    pub(crate) refill_defer: bool,
    /// `LELEKA_REFILL_BATCH` is `on` or `1` (EXPERIMENTAL, off by default): the lent-slot refill hands its copies to
    /// `cuMemcpyBatchAsync_v2` in calls of a few hundred instead of one `cuMemcpyHtoDAsync_v2` each.
    pub(crate) refill_batch: bool,
    /// `LELEKA_SERVE_SWAP_WAIT`: on unless `off` or `0`.
    pub(crate) swap_wait: bool,
    /// `LELEKA_PCIE_LOCKED_ONLY` is `on` or `1`.
    pub(crate) pcie_locked_only: bool,
    /// `LELEKA_PCIE_AUTO=lag`.
    pub(crate) pcie_auto_lag: bool,
    /// `LELEKA_PCIE_AUTO=on`.
    pub(crate) pcie_auto_on: bool,
    /// `LELEKA_ADAPT_MIN_COUNT`: finite `f32`, 2.0 otherwise.
    pub(crate) adapt_min_count: f32,
    /// `LELEKA_ADAPT_MARGIN`: finite `f32`, 1.5 otherwise.
    pub(crate) adapt_margin: f32,
    /// `LELEKA_ADAPT_TIE_SPREAD` is `on` or `1` (EXPERIMENTAL, off by default): equal-gain adaptive swaps share the
    /// per-round cap across the layers instead of going to the lowest layer first.
    pub(crate) adapt_tie_spread: bool,
    /// `LELEKA_ADAPT_DECAY`, as set: the range check and its log line stay with the tier that logs them.
    pub(crate) adapt_decay: Option<String>,
    /// `LELEKA_ORIGINAL_SERVE_DUMP_ROUTING`: the file the routing is dumped to.
    pub(crate) dump_routing: Option<OsString>,
    /// `LELEKA_ORIGINAL_SERVE_PER_LAYER_SIZED`: on unless exactly `0`.
    pub(crate) per_layer_sized: bool,
    /// `LELEKA_TEST_CACHE_FAIL`: how many expert cache opens fail on purpose (an `i32`, 0 otherwise).
    pub(crate) test_cache_fail: i32,
    /// The CPU expert pool.
    pub(crate) pool: CpuPoolSettings,
}

/// What the operator chose for the CPU expert pool.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CpuPoolSettings {
    /// `LELEKA_CPU_POOL`, as set (`legacy`, `crosscheck`, anything else is the direct pool).
    pub(crate) path: Option<String>,
    /// `LELEKA_CPU_POOL_FENCE`: one fence per group unless the value is exactly `job`.
    pub(crate) group_fence: bool,
    /// `LELEKA_CPU_POOL_LOOKAHEAD=on`.
    pub(crate) lookahead: bool,
    /// `LELEKA_OPEN_CACHE=on`.
    pub(crate) open_cache: bool,
    /// `LELEKA_CPU_PREFETCH`, as set (parsed by the prefetch policy).
    pub(crate) prefetch: Option<String>,
    /// `LELEKA_CPU_ADMIT_EAGER`: on unless `off` or `0`.
    pub(crate) admit_eager: bool,
    /// `LELEKA_CPU_PREFETCH_OFF_FILE`: while this file exists the page-touch pass is skipped.
    pub(crate) prefetch_off_file: Option<OsString>,
}

impl MemorySettings {
    pub(crate) fn from_source(env: &impl EnvSource) -> Self {
        let tuning = |key: &str, default: f32| number::<f32>(env, key).filter(|v| v.is_finite()).unwrap_or(default);
        Self {
            route_tail_skip: trimmed_number::<u32>(env, "LELEKA_ROUTE_TAIL_SKIP"),
            route_tail_skip_max_cached: trimmed_number::<f64>(env, "LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED").unwrap_or(90.0),
            span_cache: on_unless_off(env, "LELEKA_SPAN_CACHE"),
            refill_defer: one_of(env, "LELEKA_REFILL_DEFER", &["on", "1"]),
            refill_batch: one_of(env, "LELEKA_REFILL_BATCH", &["on", "1"]),
            swap_wait: on_unless_off(env, "LELEKA_SERVE_SWAP_WAIT"),
            pcie_locked_only: one_of(env, "LELEKA_PCIE_LOCKED_ONLY", &["on", "1"]),
            pcie_auto_lag: equals(env, "LELEKA_PCIE_AUTO", "lag"),
            pcie_auto_on: equals(env, "LELEKA_PCIE_AUTO", "on"),
            adapt_min_count: tuning("LELEKA_ADAPT_MIN_COUNT", 2.0),
            adapt_margin: tuning("LELEKA_ADAPT_MARGIN", 1.5),
            adapt_tie_spread: one_of(env, "LELEKA_ADAPT_TIE_SPREAD", &["on", "1"]),
            adapt_decay: env.get("LELEKA_ADAPT_DECAY"),
            dump_routing: env.get_os("LELEKA_ORIGINAL_SERVE_DUMP_ROUTING"),
            per_layer_sized: on_unless_zero(env, "LELEKA_ORIGINAL_SERVE_PER_LAYER_SIZED"),
            test_cache_fail: number::<i32>(env, "LELEKA_TEST_CACHE_FAIL").unwrap_or(0),
            pool: CpuPoolSettings::from_source(env),
        }
    }
}

impl CpuPoolSettings {
    fn from_source(env: &impl EnvSource) -> Self {
        Self {
            path: env.get("LELEKA_CPU_POOL"),
            group_fence: !equals(env, "LELEKA_CPU_POOL_FENCE", "job"),
            lookahead: equals(env, "LELEKA_CPU_POOL_LOOKAHEAD", "on"),
            open_cache: equals(env, "LELEKA_OPEN_CACHE", "on"),
            prefetch: env.get("LELEKA_CPU_PREFETCH"),
            admit_eager: on_unless_off(env, "LELEKA_CPU_ADMIT_EAGER"),
            prefetch_off_file: env.get_os("LELEKA_CPU_PREFETCH_OFF_FILE"),
        }
    }
}
