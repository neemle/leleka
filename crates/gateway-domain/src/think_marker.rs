//! The `</think>` marker that ends a reasoning block, as the readers and the reasoning budget look for it.

pub(crate) const THINK_END: &str = "</think>";

/// The offset of the first marker in `bytes`.
pub(crate) fn find_end(bytes: &[u8]) -> Option<usize> {
    bytes
        .windows(THINK_END.len())
        .position(|part| part == THINK_END.as_bytes())
}

/// How many bytes at the end of `bytes` may be the start of a marker still arriving: the longest proper prefix of
/// the marker that `bytes` ends with.
pub(crate) fn held_prefix_len(bytes: &[u8]) -> usize {
    (1..THINK_END.len())
        .rev()
        .find(|length| bytes.ends_with(&THINK_END.as_bytes()[..*length]))
        .unwrap_or(0)
}
