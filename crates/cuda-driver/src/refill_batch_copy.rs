//! Batched host-to-device copies of the lent-slot refill (`LELEKA_REFILL_BATCH`, EXPERIMENTAL, off by default).
//!
//! The per-copy refill issues one `cuMemcpyHtoDAsync_v2` per piece (three or more per slot). This path hands the same
//! pieces, in the same order, with the same sources, destinations and sizes, to `cuMemcpyBatchAsync_v2` in calls of
//! at most `max_per_call` copies, so only the host's issue cost changes. A call the driver refuses is reported once
//! and the refused call and every later one are issued per copy on the same stream (a copy the refused call may have
//! queued is copied again with the same bytes, so the slot bytes stay identical).
use crate::api::{AsyncApi, Stream};
use crate::{Error, Result};

/// Upper bound of copies in one batch call (the descriptor arrays are built on the host for each call).
pub(crate) const MAX_COPIES_PER_CALL: usize = 4096;

/// One host-to-device piece: a device address and the host bytes copied there.
#[derive(Clone, Copy)]
pub(crate) struct HostCopy<'a> {
    pub(crate) destination: u64,
    pub(crate) source: &'a [u8],
}

/// The descriptor arrays of one `cuMemcpyBatchAsync_v2` call; `range` is the slice of the copy list it covers.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct BatchCall {
    pub(crate) range: std::ops::Range<usize>,
    pub(crate) destinations: Vec<u64>,
    pub(crate) sources: Vec<u64>,
    pub(crate) sizes: Vec<usize>,
}

/// What one batched issue did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RefillBatchReport {
    /// Slots whose copies were queued.
    pub slots: usize,
    /// Copies queued (batched or per copy).
    pub copies: usize,
    /// `cuMemcpyBatchAsync_v2` calls the driver accepted.
    pub batch_calls: usize,
    /// Copies issued one call each (no batch entry, a refused call, or a pageable bank).
    pub per_copy: usize,
}

/// The batch calls of `copies` in order: consecutive runs of at most `max_per_call` non-empty copies. An empty copy
/// moves no byte, so it is left out (`cuMemcpyBatchAsync_v2` refuses a zero size).
pub(crate) fn plan_batch_calls(copies: &[HostCopy<'_>], max_per_call: usize) -> Result<Vec<BatchCall>> {
    if max_per_call == 0 || max_per_call > MAX_COPIES_PER_CALL {
        return Err(Error::InvalidSize);
    }
    let mut calls = Vec::new();
    let mut start = 0;
    while start < copies.len() {
        let end = (start + max_per_call).min(copies.len());
        calls.push(batch_call(copies, start..end));
        start = end;
    }
    Ok(calls)
}

fn batch_call(copies: &[HostCopy<'_>], range: std::ops::Range<usize>) -> BatchCall {
    let kept = || copies[range.clone()].iter().filter(|c| !c.source.is_empty());
    BatchCall {
        destinations: kept().map(|c| c.destination).collect(),
        sources: kept().map(|c| c.source.as_ptr() as u64).collect(),
        sizes: kept().map(|c| c.source.len()).collect(),
        range,
    }
}

/// Issue `copies` on `stream`: batched when the driver has the entry, per copy otherwise or from the first refused
/// call on. Returns the report and the refusal (the caller decides whether to stop batching); an error of a per-copy
/// call is returned as the per-copy path returns it.
pub(crate) fn issue_copies(
    api: &AsyncApi,
    copies: &[HostCopy<'_>],
    stream: Stream,
    max_per_call: usize,
) -> Result<(RefillBatchReport, Option<Error>)> {
    let mut report = RefillBatchReport { copies: copies.len(), ..RefillBatchReport::default() };
    if !api.can_batch() {
        per_copy(api, copies, stream)?;
        report.per_copy = copies.len();
        return Ok((report, None));
    }
    for mut call in plan_batch_calls(copies, max_per_call)? {
        if let Err(refused) = api.copy_batch(&mut call, stream) {
            let rest = &copies[call.range.start..];
            per_copy(api, rest, stream)?;
            report.per_copy = rest.len();
            return Ok((report, Some(refused)));
        }
        report.batch_calls += 1;
    }
    Ok((report, None))
}

/// One `cuMemcpyHtoDAsync_v2` per copy, in order (the per-copy refill).
pub(crate) fn per_copy(api: &AsyncApi, copies: &[HostCopy<'_>], stream: Stream) -> Result<()> {
    copies.iter().try_for_each(|c| api.copy(c.destination, c.source, stream))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copies<'a>(bytes: &'a [u8], lens: &[usize]) -> Vec<HostCopy<'a>> {
        let mut at = 0;
        lens.iter()
            .enumerate()
            .map(|(i, &n)| {
                let c = HostCopy { destination: 0x1000_0000 + 0x1_0000 * i as u64, source: &bytes[at..at + n] };
                at += n;
                c
            })
            .collect()
    }

    #[test]
    fn copies_split_into_ordered_calls_of_at_most_the_cap() {
        let bytes = vec![7u8; 4096];
        let list = copies(&bytes, &[16; 7]);
        let calls = plan_batch_calls(&list, 3).unwrap();
        assert_eq!(calls.iter().map(|c| c.range.clone()).collect::<Vec<_>>(), vec![0..3, 3..6, 6..7]);
        let flat: Vec<u64> = calls.iter().flat_map(|c| c.destinations.clone()).collect();
        assert_eq!(flat, list.iter().map(|c| c.destination).collect::<Vec<_>>(), "same order, same destinations");
        let sources: Vec<u64> = calls.iter().flat_map(|c| c.sources.clone()).collect();
        assert_eq!(sources, list.iter().map(|c| c.source.as_ptr() as u64).collect::<Vec<_>>());
        assert!(calls.iter().all(|c| c.sizes.iter().all(|&n| n == 16)));
    }

    #[test]
    fn a_list_within_the_cap_is_one_call_and_an_empty_list_none() {
        let bytes = vec![1u8; 1 << 20];
        let list = copies(&bytes, &[1000, 300_000, 5, 64]);
        let calls = plan_batch_calls(&list, 512).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].sizes, vec![1000, 300_000, 5, 64]);
        assert!(plan_batch_calls(&[], 512).unwrap().is_empty());
    }

    #[test]
    fn a_refill_of_2226_slots_takes_fourteen_calls_of_512() {
        let bytes = vec![0u8; 3 * 2226];
        let list = copies(&bytes, &vec![1; 3 * 2226]);
        let calls = plan_batch_calls(&list, 512).unwrap();
        assert_eq!(calls.len(), 14);
        assert_eq!(calls.iter().map(|c| c.sizes.len()).sum::<usize>(), 3 * 2226);
        assert_eq!(calls.last().unwrap().range.end, 3 * 2226);
    }

    #[test]
    fn empty_copies_are_left_out_but_keep_their_place_in_the_ranges() {
        let bytes = vec![3u8; 64];
        let list = copies(&bytes, &[8, 0, 8, 0]);
        let calls = plan_batch_calls(&list, 2).unwrap();
        assert_eq!(calls[0].range, 0..2);
        assert_eq!(calls[0].sizes, vec![8]);
        assert_eq!(calls[1].destinations, vec![list[2].destination]);
    }

    #[test]
    fn a_cap_outside_one_to_the_maximum_is_refused() {
        let bytes = vec![0u8; 8];
        let list = copies(&bytes, &[8]);
        assert!(plan_batch_calls(&list, 0).is_err());
        assert!(plan_batch_calls(&list, MAX_COPIES_PER_CALL + 1).is_err());
        assert!(plan_batch_calls(&list, MAX_COPIES_PER_CALL).is_ok());
    }
}
