//! Snapshot-owned segmented host storage, port of `conversation_buffer.hpp`.
//!
//! Appending never relocates existing payloads; only the small segment
//! directory can move. Byte accounting (`bytes`, `allocation_peak`) follows the
//! original exactly because the cache admits snapshots by those numbers.
//! Segment capacities are requested with `try_reserve_exact`, so
//! `Vec::capacity` equals the requested size like the original's
//! `std::vector::reserve` on an empty vector.

use super::checked::add;
use std::collections::TryReserveError;

/// Maximum size of one payload segment.
pub const SEGMENT_BYTES: usize = 16 * 1024 * 1024;
const SEGMENT_STRUCT_BYTES: usize = std::mem::size_of::<Vec<u8>>();

#[derive(Clone, Debug, Default)]
pub struct ConversationBuffer {
    segments: Vec<Vec<u8>>,
    size: usize,
}

/// Capacity policy for a newly started segment: a fresh capture allocates
/// exactly its payload; later appends reserve geometrically growing segments
/// bounded by `SEGMENT_BYTES`, so small chat turns extend the final
/// allocation instead of adding one transfer per turn.
fn segment_capacity(count: usize, previous: usize, growing: bool) -> usize {
    if !growing {
        return count;
    }
    let doubled = previous.min(SEGMENT_BYTES / 2) * 2;
    count.max(SEGMENT_BYTES.min(doubled.max(65536)))
}

impl ConversationBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    /// The `initializer_list` constructor: resize, then copy.
    pub fn from_slice(values: &[u8]) -> Result<Self, TryReserveError> {
        let mut buffer = Self::new();
        buffer.resize(values.len(), 0)?;
        let copied = buffer.visit_mut(0, values.len(), |chunk, at| {
            chunk.copy_from_slice(&values[at..at + chunk.len()]);
            true
        });
        debug_assert!(copied);
        Ok(buffer)
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Allocated bytes: directory capacity plus every segment's capacity.
    pub fn bytes(&self) -> usize {
        self.segments.capacity() * SEGMENT_STRUCT_BYTES
            + self.segments.iter().map(Vec::capacity).sum::<usize>()
    }

    /// Peak allocation while growing to `n` bytes, including the old directory
    /// while the replacement is allocated. Saturates at `usize::MAX` so an
    /// overflowing estimate fails admission before `resize`.
    pub fn allocation_peak(&self, n: usize) -> usize {
        let mut total = self.bytes();
        if n <= self.size {
            return total;
        }
        let spare = self
            .segments
            .last()
            .map_or(0, |segment| segment.capacity() - segment.len());
        let extra = n - self.size - (n - self.size).min(spare);
        let full = extra / SEGMENT_BYTES;
        let tail = extra % SEGMENT_BYTES;
        if !add(&mut total, full * SEGMENT_BYTES) {
            return usize::MAX;
        }
        if tail != 0 {
            let previous = if full != 0 {
                SEGMENT_BYTES
            } else {
                self.segments.last().map_or(0, Vec::capacity)
            };
            if !add(&mut total, segment_capacity(tail, previous, self.size != 0)) {
                return usize::MAX;
            }
        }
        let mut count = self.segments.len();
        if !add(&mut count, full + usize::from(tail != 0)) {
            return usize::MAX;
        }
        if count > self.segments.capacity()
            && (count > usize::MAX / SEGMENT_STRUCT_BYTES
                || !add(&mut total, count * SEGMENT_STRUCT_BYTES))
        {
            return usize::MAX;
        }
        total
    }

    /// Resize to `n` bytes; new bytes take `value`. Allocation failure leaves
    /// the buffer valid (possibly partially grown), never panics.
    pub fn resize(&mut self, n: usize, value: u8) -> Result<(), TryReserveError> {
        if n > self.size {
            let growing = self.size != 0;
            let spare = self
                .segments
                .last()
                .map_or(0, |segment| segment.capacity() - segment.len());
            let extend = (n - self.size).min(spare);
            let extra = n - self.size - extend;
            let directory =
                extra / SEGMENT_BYTES + usize::from(!extra.is_multiple_of(SEGMENT_BYTES));
            self.segments.try_reserve_exact(directory)?;
            if extend != 0 {
                let back = self.segments.last_mut().expect("spare implies a segment");
                let to = back.len() + extend;
                back.resize(to, value);
                self.size += extend;
            }
            while self.size < n {
                let count = SEGMENT_BYTES.min(n - self.size);
                let previous = self.segments.last().map_or(0, Vec::capacity);
                let mut segment = Vec::new();
                segment.try_reserve_exact(segment_capacity(count, previous, growing))?;
                segment.resize(count, value);
                self.segments.push(segment);
                self.size += count;
            }
        } else {
            while let Some(back) = self.segments.last() {
                if self.size - back.len() < n {
                    break;
                }
                self.size -= back.len();
                self.segments.pop();
            }
            if self.size > n {
                let back = self.segments.last_mut().expect("excess implies a segment");
                let to = back.len() - (self.size - n);
                back.truncate(to);
            }
            self.size = n;
        }
        Ok(())
    }

    pub fn pop_back(&mut self) -> Result<(), TryReserveError> {
        match self.size.checked_sub(1) {
            Some(n) => self.resize(n, 0),
            None => Ok(()),
        }
    }

    /// `f(chunk, absolute_offset)` over `[offset, offset + count)`; `false`
    /// aborts a transfer immediately. Out-of-range requests return `false`
    /// without calling `f`.
    pub fn visit(
        &self,
        offset: usize,
        count: usize,
        mut f: impl FnMut(&[u8], usize) -> bool,
    ) -> bool {
        if offset > self.size || count > self.size - offset {
            return false;
        }
        let (mut offset, mut count, mut begin) = (offset, count, 0usize);
        for segment in &self.segments {
            if count == 0 {
                break;
            }
            let end = begin + segment.len();
            if offset < end {
                let n = count.min(end - offset);
                if !f(&segment[offset - begin..offset - begin + n], offset) {
                    return false;
                }
                offset += n;
                count -= n;
            }
            begin = end;
        }
        count == 0
    }

    /// Mutable twin of [`visit`](Self::visit).
    pub fn visit_mut(
        &mut self,
        offset: usize,
        count: usize,
        mut f: impl FnMut(&mut [u8], usize) -> bool,
    ) -> bool {
        if offset > self.size || count > self.size - offset {
            return false;
        }
        let (mut offset, mut count, mut begin) = (offset, count, 0usize);
        for segment in &mut self.segments {
            if count == 0 {
                break;
            }
            let end = begin + segment.len();
            if offset < end {
                let n = count.min(end - offset);
                if !f(&mut segment[offset - begin..offset - begin + n], offset) {
                    return false;
                }
                offset += n;
                count -= n;
            }
            begin = end;
        }
        count == 0
    }

    /// Copy `target.len()` bytes starting at `offset`; `false` when out of range.
    pub fn read(&self, target: &mut [u8], offset: usize) -> bool {
        let count = target.len();
        self.visit(offset, count, |chunk, at| {
            target[at - offset..at - offset + chunk.len()].copy_from_slice(chunk);
            true
        })
    }

    /// Address of the first byte of the first segment (tests only).
    #[cfg(test)]
    pub(crate) fn first_address(&self) -> Option<*const u8> {
        self.segments.first().map(|segment| segment.as_ptr())
    }

    /// Number of payload segments, i.e. restore transfers.
    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }
}

/// Content equality: independent of how the bytes are segmented.
impl PartialEq for ConversationBuffer {
    fn eq(&self, other: &Self) -> bool {
        if self.size != other.size {
            return false;
        }
        let (mut a, mut b, mut x, mut y) = (0usize, 0usize, 0usize, 0usize);
        while a < self.segments.len() && b < other.segments.len() {
            let (left, right) = (&self.segments[a], &other.segments[b]);
            let n = (left.len() - x).min(right.len() - y);
            if left[x..x + n] != right[y..y + n] {
                return false;
            }
            x += n;
            y += n;
            if x == left.len() {
                a += 1;
                x = 0;
            }
            if y == right.len() {
                b += 1;
                y = 0;
            }
        }
        true
    }
}
impl Eq for ConversationBuffer {}

#[cfg(test)]
mod tests {
    use super::*;

    // Ported one-for-one from conversation_cache_test.cpp blocks 1 and 2.
    #[test]
    fn segmented_payload_growth_matches_the_original_accounting() {
        let mut bytes = ConversationBuffer::new();
        let first = SEGMENT_BYTES + 17;
        let peak = bytes.allocation_peak(first);
        bytes.resize(first, 7).unwrap();
        assert!(
            bytes.bytes() <= peak,
            "segmented payload and directory fit admitted bytes"
        );
        let original = bytes.first_address();
        let grown_peak = bytes.allocation_peak(first + 99);
        bytes.resize(first + 99, 9).unwrap();
        assert_eq!(
            bytes.first_address(),
            original,
            "appending preserves existing payload addresses"
        );
        assert!(
            bytes.bytes() <= grown_peak,
            "growth including transient directory fits admission"
        );
        let mut tail = vec![0u8; 116];
        assert!(
            bytes.read(&mut tail, SEGMENT_BYTES),
            "read spans segment boundaries"
        );
        assert!(tail[..17].iter().all(|&v| v == 7) && tail[17..].iter().all(|&v| v == 9));
        let copy = bytes.clone();
        bytes.resize(SEGMENT_BYTES + 10, 0).unwrap();
        bytes.resize(first, 7).unwrap();
        bytes.resize(first + 99, 9).unwrap();
        assert_eq!(
            bytes, copy,
            "equality ignores differing segmentation after rewind and regrowth"
        );
        let mut two = [0u8; 2];
        assert!(
            !bytes.read(&mut two, bytes.size() - 1),
            "range check rejects a truncated payload"
        );
        assert_eq!(
            bytes.allocation_peak(usize::MAX),
            usize::MAX,
            "allocation estimate rejects overflow"
        );
    }

    #[test]
    fn thousands_of_small_turns_stay_within_peak_and_few_segments() {
        let mut bytes = ConversationBuffer::new();
        for n in 1..=4096usize {
            let peak = bytes.allocation_peak(n * 17);
            bytes.resize(n * 17, 7).unwrap();
            assert!(
                bytes.bytes() <= peak,
                "small append stays within the predicted allocation peak"
            );
        }
        let mut segments = 0;
        bytes.visit(0, bytes.size(), |_, _| {
            segments += 1;
            true
        });
        assert!(
            segments <= 4,
            "thousands of small turns do not create thousands of restore transfers"
        );
    }

    #[test]
    fn from_slice_roundtrips_and_shrink_pops_segments() {
        let buffer = ConversationBuffer::from_slice(&[1, 2, 3, 4, 5]).unwrap();
        let mut out = [0u8; 5];
        assert!(buffer.read(&mut out, 0));
        assert_eq!(out, [1, 2, 3, 4, 5]);
        let mut big = ConversationBuffer::new();
        big.resize(SEGMENT_BYTES * 2 + 5, 3).unwrap();
        assert_eq!(big.segment_count(), 3);
        big.resize(SEGMENT_BYTES, 3).unwrap();
        assert_eq!((big.segment_count(), big.size()), (1, SEGMENT_BYTES));
        big.pop_back().unwrap();
        assert_eq!(big.size(), SEGMENT_BYTES - 1);
        big.resize(0, 0).unwrap();
        assert_eq!(
            (big.segment_count(), big.size(), big.bytes()),
            (0, 0, big.segments.capacity() * 24)
        );
        assert!(ConversationBuffer::new().pop_back().is_ok());
    }

    #[test]
    fn visit_aborts_and_rejects_out_of_range() {
        let mut buffer = ConversationBuffer::new();
        buffer.resize(10, 1).unwrap();
        let mut calls = 0;
        assert!(!buffer.visit(0, 10, |_, _| {
            calls += 1;
            false
        }));
        assert_eq!(calls, 1);
        assert!(!buffer.visit(11, 0, |_, _| true));
        assert!(!buffer.visit(5, 6, |_, _| true));
        assert!(buffer.visit(10, 0, |_, _| true));
    }
}
