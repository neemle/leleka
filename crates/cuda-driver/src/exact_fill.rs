//! A byte vector of a size known up front, filled by a copy without first being filled with zeros.
//!
//! The prefix-cache export (`OriginalQsaMappedJournal::export_pages_fast`) writes every byte of a fresh buffer. The
//! usual `resize(n, 0)` then touches the whole buffer once for nothing (a memset and the page faults of a fresh
//! allocation) before the copy touches it again.
use crate::{Error, Result};
use std::mem::MaybeUninit;

/// `out` becomes exactly `total` bytes written by `fill` into its spare capacity, with no zero fill first.
///
/// `fill` gets `total` writable bytes and returns how many leading bytes it initialised. Anything but `total`, or an
/// error, leaves `out` empty: a half-written buffer is never exposed. A reused `out` keeps its capacity.
pub(crate) fn fill_exact(
    out: &mut Vec<u8>,
    total: usize,
    fill: impl FnOnce(&mut [MaybeUninit<u8>]) -> Result<usize>,
) -> Result<()> {
    out.clear();
    out.try_reserve_exact(total).map_err(|_| Error::HostAllocation)?;
    let written = fill(&mut out.spare_capacity_mut()[..total])?;
    if written != total {
        return Err(Error::InvalidSize);
    }
    // SAFETY: `fill` reported that it initialised the first `total` bytes of the spare capacity, `total` bytes were
    // reserved above, and `u8` has no invalid bit pattern.
    unsafe { out.set_len(total) };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A source split in pieces like the K/V page image: the pieces of the pattern in order.
    fn pattern(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i.wrapping_mul(31) ^ (i >> 7)) as u8).collect()
    }

    /// Copies `pieces` consecutive runs of `source` into `dst` the way the export copies its four runs.
    fn copy_runs(source: &[u8], runs: &[usize], dst: &mut [MaybeUninit<u8>]) -> Result<usize> {
        let (mut at, mut rest) = (0, dst);
        for &n in runs {
            let (piece, tail) = rest.split_at_mut(n);
            for (d, s) in piece.iter_mut().zip(&source[at..at + n]) {
                d.write(*s);
            }
            (at, rest) = (at + n, tail);
        }
        Ok(at)
    }

    #[test]
    fn the_unzeroed_fill_gives_the_bytes_of_the_zero_filled_copy() {
        let source = pattern(4 * 1056 * 3);
        let runs = [3 * 2048, 3 * 2048, 3 * 64, 3 * 64];
        let mut zeroed = vec![0u8; source.len()];
        zeroed.copy_from_slice(&source);
        let mut fast = Vec::new();
        fill_exact(&mut fast, source.len(), |dst| copy_runs(&source, &runs, dst)).unwrap();
        assert_eq!(fast, zeroed);
        assert_eq!(fast.len(), 4 * 1056 * 3);
    }

    #[test]
    fn a_reused_buffer_is_replaced_whatever_it_held_and_keeps_its_capacity() {
        let source = pattern(512);
        let mut out = vec![0xAAu8; 4096];
        let capacity = out.capacity();
        fill_exact(&mut out, 512, |dst| copy_runs(&source, &[256, 256], dst)).unwrap();
        assert_eq!(out, source);
        assert_eq!(out.capacity(), capacity, "no new allocation for a smaller export");
    }

    #[test]
    fn a_short_or_failed_fill_leaves_the_buffer_empty() {
        let source = pattern(64);
        let mut out = vec![1u8; 8];
        let short = fill_exact(&mut out, 64, |dst| copy_runs(&source, &[32], dst));
        assert!(matches!(short, Err(Error::InvalidSize)));
        assert!(out.is_empty());
        let failed = fill_exact(&mut out, 64, |_| Err(Error::ContextPoisoned));
        assert!(matches!(failed, Err(Error::ContextPoisoned)));
        assert!(out.is_empty());
    }

    #[test]
    fn a_size_that_cannot_be_reserved_is_a_host_allocation_error() {
        let mut out = Vec::new();
        let refused = fill_exact(&mut out, usize::MAX, |_| Ok(0));
        assert!(matches!(refused, Err(Error::HostAllocation)));
        assert!(out.is_empty());
    }
}
