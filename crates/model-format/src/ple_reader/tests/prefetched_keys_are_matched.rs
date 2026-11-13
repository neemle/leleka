//! Tests of tests by topic (moved out of the test file by STRA-338):
//! prefetched_keys_are_matched_by_row_never_by_position,
//! after_a_failed_read_every_ticket_and_every_later_issue_returns_the_error_and_never_blocks,
//! a_dropped_ticket_and_a_failed_read_together_do_not_wedge_the_reader,
//! a_source_that_panics_is_a_failed_read_not_a_hang.

use super::{Arc, Mem, PleReader, PleReaderConfig, cfg, flaky_reader, oracle, row_on_page, table, within};

struct Case {
    name: &'static str,
    pre: Vec<u32>,
    want: Vec<u32>,
    /// every wanted row is among the prefetched ones: with the cache on, it needs no read of its own
    covered: bool,
}

// rows 2 pages apart (90-byte rows: 45 to a page) so that no two rows share a page and reads count rows
fn row(i: u32) -> u32 {
    i * 90
}

fn window_cases() -> Vec<Case> {
    let seventeen: Vec<u32> = (0..17).map(row).collect();
    vec![
        Case { name: "over the window", pre: vec![row(0), row(1)], want: seventeen.clone(), covered: false },
        Case { name: "window overflow", pre: seventeen, want: vec![row(16)], covered: true },
        Case {
            name: "out of range among them",
            pre: vec![row(1), 9_999_999],
            want: vec![9_999_999, row(1)],
            covered: false,
        },
    ]
}

fn prefetch_cases() -> Vec<Case> {
    let mut cases = vec![
        Case { name: "ordered", pre: vec![row(0), row(1)], want: vec![row(0), row(1)], covered: true },
        Case {
            name: "permutation",
            pre: (0..6).map(row).collect(),
            want: [3, 4, 5, 0, 1, 2].map(row).to_vec(),
            covered: true,
        },
        Case { name: "subset", pre: (0..6).map(row).collect(), want: vec![row(4), row(1)], covered: true },
        Case { name: "duplicates", pre: vec![row(0)], want: vec![row(0), row(0), row(0)], covered: true },
        Case {
            name: "duplicate prefetch",
            pre: vec![row(0), row(0), row(1)],
            want: vec![row(0), row(1)],
            covered: true,
        },
        Case { name: "missing key", pre: vec![row(0), row(1)], want: vec![row(0), row(2)], covered: false },
        Case { name: "extra prefetch", pre: (0..3).map(row).collect(), want: vec![row(1)], covered: true },
        Case { name: "none", pre: vec![row(0)], want: vec![], covered: true },
    ];
    cases.extend(window_cases());
    cases
}

/// One case under one configuration: the source, the configuration and the failure tag.
struct Prefetch<'a> {
    src: &'a Arc<Mem>,
    c: &'a PleReaderConfig,
    case: &'a Case,
    tag: String,
}

impl Prefetch<'_> {
    /// Everything is in flight at once; the wanted ticket is issued last, collected first, the others in reverse
    /// order of issue.
    fn assert_tickets_return_their_own_rows(&self, reader: &PleReader) {
        let (src, c, case, tag) = (self.src, self.c, self.case, &self.tag);
        let tickets: Vec<_> = case.pre.iter().map(|&r| reader.issue(&[r])).collect();
        let wanted = reader.issue(&case.want);
        assert_eq!(reader.collect(wanted).unwrap(), oracle(&src.bytes, c, &case.want), "{tag}: wanted");
        for (ticket, &r) in tickets.into_iter().zip(&case.pre).rev() {
            assert_eq!(reader.collect(ticket).unwrap(), oracle(&src.bytes, c, &[r]), "{tag}: prefetched {r}");
        }
    }

    /// The same keys again, one batch in the reverse order: slot i is row want[i].
    fn assert_reversed_batch_is_served_by_row(&self, reader: &PleReader) {
        let (src, c, case, tag) = (self.src, self.c, self.case, &self.tag);
        let mut rev = case.want.clone();
        rev.reverse();
        let before = reader.snapshot();
        let again = reader.read_rows(&rev).unwrap();
        assert_eq!(again, oracle(&src.bytes, c, &rev), "{tag}: reversed");
        if c.cache_rows > 0 && !case.want.is_empty() {
            // every in-range row was fetched above, so none is read again
            let after = reader.snapshot();
            let in_range = rev.iter().filter(|&&r| u64::from(r) < c.n_rows).count() as u64;
            assert_eq!(after.reads, before.reads, "{tag}: a row already fetched is read again");
            assert_eq!(after.cache_hits - before.cache_hits, in_range, "{tag}: cache hits");
        }
    }

    /// Prefetch collected first, then the wanted rows: a covered batch costs no read when the cache is on.
    fn assert_collected_prefetch_covers_the_batch(&self) {
        let (src, c, case, tag) = (self.src, self.c, self.case, &self.tag);
        let reader = PleReader::open(src.clone(), c.clone()).unwrap();
        for &r in &case.pre {
            reader.read_rows(&[r]).unwrap();
        }
        let before = reader.snapshot();
        let got = reader.read_rows(&case.want).unwrap();
        assert_eq!(got, oracle(&src.bytes, c, &case.want), "{tag}: after prefetch");
        let after = reader.snapshot();
        if c.cache_rows > 0 && case.covered {
            assert_eq!(after.reads, before.reads, "{tag}: a prefetched row is read again");
        }
        // a batch never reads more pages than it has distinct rows
        let distinct: std::collections::HashSet<_> = case.want.iter().collect();
        assert!(after.reads - before.reads <= distinct.len() as u64, "{tag}: reads {}", after.reads - before.reads);
    }
}

fn prefetch_config(cache_rows: u64, io_threads: Option<usize>) -> PleReaderConfig {
    let mut c = cfg(100, 2000 * 90);
    c.cache_rows = cache_rows;
    c.io_threads = io_threads;
    c
}

/// Upstream 41cf05a0 `36381540` (`ngram/ple_reader_test.cpp` `prefetched_keys_are_reused`, issue #2622):
/// `gather_batch` matched the prefetched tokens by position, so a prefetch of A..F gathered as D,E,F,A,B,C (or A
/// gathered as A,A,A) read rows that were already in flight a second time. Here a ticket owns its rows and the row
/// cache is keyed by row, so there is no position to match; this pins that: every output slot holds the bytes of
/// ITS row whatever the order, duplication or overlap of the tickets in flight, and a row already fetched is not
/// read again.
#[test]
fn prefetched_keys_are_matched_by_row_never_by_position() {
    let cases = prefetch_cases();
    for cache_rows in [0u64, 8192] {
        for io_threads in [Some(0usize), None, Some(3)] {
            for case in &cases {
                let c = prefetch_config(cache_rows, io_threads);
                let tag = format!("{} (cache {cache_rows}, io {io_threads:?})", case.name);
                let src = Mem::new(table(100, 2000 * 90, 90));
                let reader = PleReader::open(src.clone(), c.clone()).unwrap();
                let run = Prefetch { src: &src, c: &c, case, tag };
                run.assert_tickets_return_their_own_rows(&reader);
                run.assert_reversed_batch_is_served_by_row(&reader);
                run.assert_collected_prefetch_covers_the_batch();
            }
        }
    }
}

#[test]
fn after_a_failed_read_every_ticket_and_every_later_issue_returns_the_error_and_never_blocks() {
    for threads in [Some(0), Some(1), Some(2), None] {
        let reader = flaky_reader(threads, false);
        // tickets issued before the failure surfaces: one on the bad page, others behind it in the queue
        let bad = row_on_page(10);
        let tickets: Vec<_> =
            [vec![row_on_page(1)], vec![bad], vec![row_on_page(2), row_on_page(3)], vec![row_on_page(4)]]
                .iter()
                .map(|rows| reader.issue(rows))
                .collect();
        let r = Arc::clone(&reader);
        let results = within("collect after a failed read", move || {
            let results: Vec<_> = tickets.into_iter().map(|t| r.collect(t)).collect();
            // the reader failed: a ticket issued now (even for a good page) reports the error instead of waiting
            let later = r.collect(r.issue(&[row_on_page(5)]));
            (results, later)
        });
        let (results, later) = results;
        assert!(results[1].as_ref().unwrap_err().0.contains("read failed"), "{threads:?}");
        assert!(later.unwrap_err().0.contains("read failed"), "{threads:?}");
        // the tickets that only had good pages either completed before the failure or report it; none is left waiting
        for (i, r) in results.iter().enumerate() {
            if let Err(e) = r {
                assert!(e.0.contains("read failed"), "{threads:?} ticket {i}: {e}");
            }
        }
    }
}

#[test]
fn a_dropped_ticket_and_a_failed_read_together_do_not_wedge_the_reader() {
    let reader = flaky_reader(Some(1), false);
    let abandoned = reader.issue(&[row_on_page(1), row_on_page(2)]);
    let bad = reader.issue(&[row_on_page(10)]);
    drop(abandoned);
    let r = Arc::clone(&reader);
    let result = within("collect", move || r.collect(bad));
    assert!(result.is_err());
    let r = Arc::clone(&reader);
    assert!(within("read_rows", move || r.read_rows(&[row_on_page(3)])).is_err());
}

#[test]
fn a_source_that_panics_is_a_failed_read_not_a_hang() {
    for threads in [Some(0), Some(2), None] {
        let reader = flaky_reader(threads, true);
        let r = Arc::clone(&reader);
        let first = within("collect after a panicking read", move || r.read_rows(&[row_on_page(10)]));
        assert!(first.is_err(), "{threads:?}");
        // the worker that met the panic is still there (or the reads run inline): later tickets fail promptly, they
        // do not wait
        let r = Arc::clone(&reader);
        assert!(within("later ticket", move || r.read_rows(&[row_on_page(2)])).is_err(), "{threads:?}");
    }
}
