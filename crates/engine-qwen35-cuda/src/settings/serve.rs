//! Settings of the load and admission path: which profile is served, how the host memory is planned, and the
//! experimental switches the Original serve load honours.
use super::parse::{equals, number, one_of, positive_gib};
use super::source::EnvSource;
use leleka_cuda_driver::ring_prefetch::RingPrefetchPolicy;
use std::ffi::OsString;

/// What the operator chose for one serve process.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ServeSettings {
    /// `LELEKA_ORIGINAL_SERVE_GGUF_PLE=1` (EXPERIMENTAL): the native-PLE MTP load needs no KAR archive.
    pub(crate) gguf_ple: bool,
    /// `LELEKA_PUBLIC_EVALUATION=yes`: the public evaluation spawn is allowed.
    pub(crate) public_evaluation: bool,
    /// `LELEKA_PROFILE`, as set.
    pub(crate) profile: Option<String>,
    /// `LELEKA_PROFILE_SHA256`, as set.
    pub(crate) profile_sha256: Option<String>,
    /// `LELEKA_CAPTURE_DIR`: the directory request captures are written to.
    pub(crate) capture_dir: Option<OsString>,
    /// `LELEKA_MAPPED_WORKING_SET_GIB`: finite and above zero, or unset.
    pub(crate) mapped_working_set_gib: Option<f64>,
    /// `LELEKA_ORIGINAL_SERVE_RESIDENT_BUDGET_GIB`: finite and above zero, or unset.
    pub(crate) resident_budget_gib: Option<f64>,
    /// `LELEKA_ORIGINAL_SERVE_CPU_WORKERS`: an `i32` in `1..=64`, or unset.
    pub(crate) cpu_workers: Option<i32>,
    /// `LELEKA_CPU_POOL_PLAN=on`: the CPU pool size comes from the host plan when the worker count is not set.
    pub(crate) cpu_pool_plan: bool,
    /// `LELEKA_PREFILL_LOAN_TIERS` is `1` or `on`: the prefill loan ladder (off in the engine; the shipped
    /// profiles set it: identity PASS and the paired A/B n=10).
    pub(crate) prefill_loan_tiers: bool,
    /// `LELEKA_DRAFT_CHAIN_PIPELINE` is `1` or `on`: the MTP chain steps of a greedy draft run back to back, one
    /// stream drain for the run (identity and paired A/B).
    pub(crate) draft_chain_pipeline: bool,
    /// `LELEKA_PREFIX_PARK_FAST` is `1` or `on`: the prefix-cache export of the K/V cells and index rows drains the
    /// context once per park and writes into unzeroed buffers (the same bytes; identity and paired A/B).
    pub(crate) prefix_park_fast: bool,
    /// `LELEKA_PREFIX_PARK_ASYNC` is `1` or `on`: the checkpoint at the end of a decode (`--prefix-cache-tail reply`)
    /// is taken after the response was published, not before (row B3).
    pub(crate) prefix_park_async: bool,
    /// `LELEKA_DECODE_GRAPH_REUSE`: `1` / `on` keeps the assembled decode graphs for the next request when nothing they
    /// bake in changed, `0` / `off` records every request. Unset (`None`): the stack keeps them when the expert cache
    /// holds every routed expert (the computed complete placement) and records every request otherwise.
    pub(crate) decode_graph_reuse: Option<bool>,
    /// `LELEKA_DRAFT_CHECK_MERGE` is `1` or `on`: the adjacent finite and Q8_1 scale guards of the MTP draft step are
    /// launched as one batched guard (the same checks of the same buffers, fewer launches; the ledger row O8).
    pub(crate) draft_check_merge: bool,
    /// `LELEKA_PREFILL_GDN_TC` is `1` or `on` (EXPERIMENTAL, LOSSY, off by default): the prompt GDN recurrence runs
    /// as a chunked scan on the tensor cores (f16x3 products; not bitwise equal to the sequential kernel). Decided
    /// by the first-token KL / logprob gates, never by an identity probe.
    pub(crate) prefill_gdn_tc: bool,
    /// `LELEKA_PREFILL_RING_PREFETCH` (EXPERIMENTAL, off by default): `1` or `on`
    /// copies the most often recently missed experts of the next layer (top 150) into its copy ring's stage slots
    /// before its router runs; a number `2..=512` sets that top K. `LELEKA_PREFILL_RING_PREFETCH_WINDOW`
    /// (`1..=64`, default 8) is the number of recent chunks whose misses are counted. Bitwise neutral by
    /// construction; the R-hash identity probe and the paired A/B are still owed. `LELEKA_PREFILL_RING_PREFETCH_DETACH`
    /// (`1` / `on`, EXPERIMENTAL, off) also detaches the mixer's drains from the pending copies (the chunk stream's
    /// background-stream mode); off, the drains stay context-wide and wait for them.
    pub(crate) prefill_ring_prefetch: Option<RingPrefetchPolicy>,
}

impl ServeSettings {
    pub(super) fn from_source(env: &impl EnvSource) -> Self {
        Self {
            gguf_ple: equals(env, "LELEKA_ORIGINAL_SERVE_GGUF_PLE", "1"),
            public_evaluation: equals(env, "LELEKA_PUBLIC_EVALUATION", "yes"),
            profile: env.get("LELEKA_PROFILE"),
            profile_sha256: env.get("LELEKA_PROFILE_SHA256"),
            capture_dir: env.get_os("LELEKA_CAPTURE_DIR"),
            mapped_working_set_gib: positive_gib(env, "LELEKA_MAPPED_WORKING_SET_GIB"),
            resident_budget_gib: positive_gib(env, "LELEKA_ORIGINAL_SERVE_RESIDENT_BUDGET_GIB"),
            cpu_workers: number::<i32>(env, "LELEKA_ORIGINAL_SERVE_CPU_WORKERS").filter(|n| (1..=64).contains(n)),
            cpu_pool_plan: equals(env, "LELEKA_CPU_POOL_PLAN", "on"),
            prefill_loan_tiers: one_of(env, "LELEKA_PREFILL_LOAN_TIERS", &["1", "on"]),
            draft_chain_pipeline: one_of(env, "LELEKA_DRAFT_CHAIN_PIPELINE", &["1", "on"]),
            prefix_park_fast: one_of(env, "LELEKA_PREFIX_PARK_FAST", &["1", "on"]),
            prefix_park_async: one_of(env, "LELEKA_PREFIX_PARK_ASYNC", &["1", "on"]),
            decode_graph_reuse: on_off(env, "LELEKA_DECODE_GRAPH_REUSE"),
            draft_check_merge: one_of(env, "LELEKA_DRAFT_CHECK_MERGE", &["1", "on"]),
            prefill_gdn_tc: one_of(env, "LELEKA_PREFILL_GDN_TC", &["1", "on"]),
            prefill_ring_prefetch: ring_prefetch(env),
        }
    }
}

/// `1` / `on` is `Some(true)`, `0` / `off` is `Some(false)`; unset or anything else leaves the choice to the stack.
fn on_off(env: &impl EnvSource, name: &str) -> Option<bool> {
    match env.get(name)?.as_str() {
        "1" | "on" => Some(true),
        "0" | "off" => Some(false),
        _ => None,
    }
}

/// `LELEKA_PREFILL_RING_PREFETCH`: `1` / `on` (the default top K) or a top K in `2..=512`; anything else is off.
pub(super) fn ring_prefetch(env: &impl EnvSource) -> Option<RingPrefetchPolicy> {
    let top_k = match env.get("LELEKA_PREFILL_RING_PREFETCH")?.as_str() {
        "1" | "on" => RingPrefetchPolicy::DEFAULT_TOP_K,
        value => value.parse::<usize>().ok().filter(|k| (2..=512).contains(k))?,
    };
    let window = number::<usize>(env, "LELEKA_PREFILL_RING_PREFETCH_WINDOW")
        .filter(|n| (1..=RingPrefetchPolicy::MAX_WINDOW).contains(n))
        .unwrap_or(RingPrefetchPolicy::DEFAULT_WINDOW);
    let detach = one_of(env, "LELEKA_PREFILL_RING_PREFETCH_DETACH", &["1", "on"]);
    Some(RingPrefetchPolicy::new(top_k, window).with_detached_drains(detach))
}
