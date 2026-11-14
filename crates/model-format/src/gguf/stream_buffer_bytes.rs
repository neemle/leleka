//! Functions: `stream_buffer_bytes`, `stream_buffer_bytes`, `with_test_stream_buffer`.
//! Split out of `gguf` to keep its files under the line limit.

use super::{
    BTreeMap, BufRead, BufReader, Digest, Error, File, HashSet, Path, Read, STREAM_BUFFER_BYTES, Seek, SeekFrom, Sha256,
};
#[cfg(test)]
use super::STREAM_BUFFER_TEST_OVERRIDE;

// Production always uses `STREAM_BUFFER_BYTES`. Tests may shrink the span
// stream buffer on their own thread to exercise multi-chunk behaviour with
// small fixtures (see `with_test_stream_buffer`).
#[cfg(test)]
pub(super) fn stream_buffer_bytes() -> usize {
    STREAM_BUFFER_TEST_OVERRIDE.with(|cell| cell.get().unwrap_or(STREAM_BUFFER_BYTES))
}

#[cfg(not(test))]
pub(super) const fn stream_buffer_bytes() -> usize {
    STREAM_BUFFER_BYTES
}

/// Test seam: run `body` with `stream_tensor` buffering spans in `bytes`-sized
/// chunks (1..=16 MiB) on this thread only; restored even on panic.
#[cfg(test)]
pub(crate) fn with_test_stream_buffer<T>(bytes: usize, body: impl FnOnce() -> T) -> T {
    assert!(bytes > 0 && bytes <= STREAM_BUFFER_BYTES);
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            STREAM_BUFFER_TEST_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(STREAM_BUFFER_TEST_OVERRIDE.with(|cell| cell.replace(Some(bytes))));
    body()
}
