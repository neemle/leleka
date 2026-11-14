//! The only place of this crate that reads the process environment: the operator's tokenizer switches, as typed values.

/// `LELEKA_TOKENIZER_REFERENCE=1`: run the original implementation only (a kill switch for the fast path).
pub(crate) fn reference_only() -> bool {
    std::env::var_os("LELEKA_TOKENIZER_REFERENCE").is_some_and(|v| v == "1")
}

/// `LELEKA_TOKENIZER_SEGMENT_CACHE_MIB=n`: the size of the segment cache in MiB (0 turns it off); `None` when unset or
/// not a number.
pub(crate) fn segment_cache_mib() -> Option<usize> {
    std::env::var("LELEKA_TOKENIZER_SEGMENT_CACHE_MIB").ok().and_then(|value| value.parse::<usize>().ok())
}
