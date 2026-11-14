//! Settings of the prompt expert stream and span cache: whether a prefill chunk copies every expert of every layer
//! through an issuer thread or uses the per-layer copy ring, and the per-arm overrides the replay harness sets.
//! Also maps a descriptor's raw kind to its native format.

use super::{Error, GdnNativeFormat, MoeWeightDescriptor, PREFILL_STREAM_OVERRIDE, Result, SPAN_CACHE_OVERRIDE};

/// prefill.cpp `stream_all` order (`begin_prompt_stream`): for chunks of at least `STRATA_PREFILL_STREAM_MIN` rows
/// (default 4096: it copies every expert of every layer, while the per-layer ring copies only the routed ones, about
/// 60% of them at 2048 rows, so a 2048-row chunk is DMA-bound and 20% slower with the stream; ~100% at 8192) over a
/// registered bank every layer's experts are copied by an issuer thread with a bounded copy queue, overlapped with the
/// mixers; the compute path's drains are stream-scoped meanwhile. `LELEKA_PREFILL_STREAM=0` keeps the per-layer copy
/// ring. Measured (docs/prefill-throughput.md, jobs 956-965): 16,000 tokens at chunk 8192 +13..27% prefill tok/s over
/// the per-layer ring, identical greedy ids.
pub(super) fn prompt_stream_settings() -> Option<(usize, f64)> {
    use std::sync::atomic::Ordering;
    let on = match PREFILL_STREAM_OVERRIDE.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => crate::settings::process().kv.prefill_stream,
    };
    if !on {
        return None;
    }
    Some((crate::settings::process().kv.prefill_stream_min, 45e9))
}

pub(super) fn native_format(key: MoeWeightDescriptor) -> Result<GdnNativeFormat> {
    match key.raw_kind {
        8 => Ok(GdnNativeFormat::Q8_0),
        12 => Ok(GdnNativeFormat::Q4K),
        13 => Ok(GdnNativeFormat::Q5K),
        14 => Ok(GdnNativeFormat::Q6K),
        20 => Ok(GdnNativeFormat::Iq4Nl),
        23 => Ok(GdnNativeFormat::Iq4Xs),
        _ => Err(Error::InvalidDimension),
    }
}

/// `LELEKA_PREFILL_MOE_SPAN_CACHE` (on by default; `0` restores the walk): see `MoeWeightCache::original_span_cache`.
pub(crate) fn span_cache_enabled() -> bool {
    match SPAN_CACHE_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    crate::settings::process().kv.prefill_moe_span_cache
}
/// Per-arm override for the replay harness: 1 on, 0 off, -1 follow the environment.
pub(crate) fn set_span_cache_override(value: i8) {
    SPAN_CACHE_OVERRIDE.store(value, std::sync::atomic::Ordering::Relaxed);
}
