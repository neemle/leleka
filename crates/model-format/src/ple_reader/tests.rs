//! Port of `ngram/ple_reader_test.cpp` plus properties against a byte-slice oracle.

use super::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

struct Mem {
    bytes: Vec<u8>,
    reads: AtomicU64,
    fail: AtomicBool,
    reported_len: Option<AtomicU64>,
    log: Mutex<Vec<(u64, usize)>>,
}

impl Mem {
    fn new(bytes: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            bytes,
            reads: AtomicU64::new(0),
            fail: AtomicBool::new(false),
            reported_len: None,
            log: Mutex::new(Vec::new()),
        })
    }
}

impl PageSource for Mem {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.log.lock().unwrap().push((offset, buf.len()));
        if self.fail.load(Ordering::SeqCst) {
            return Err(io::Error::other("injected"));
        }
        let start = (offset as usize).min(self.bytes.len());
        let end = (start + buf.len()).min(self.bytes.len());
        buf[..end - start].copy_from_slice(&self.bytes[start..end]);
        Ok(end - start)
    }
    fn len(&self) -> io::Result<u64> {
        Ok(match &self.reported_len {
            Some(l) => l.load(Ordering::SeqCst),
            None => self.bytes.len() as u64,
        })
    }
}

/// Deterministic table: row r byte k = f(r, k).
fn table(offset: usize, rows: usize, rb: usize) -> Vec<u8> {
    let mut v = vec![0xEEu8; offset];
    for r in 0..rows {
        for k in 0..rb {
            v.push(
                (r.wrapping_mul(31)
                    .wrapping_add(k.wrapping_mul(7))
                    .wrapping_add(r >> 8)) as u8,
            );
        }
    }
    v
}

fn oracle(bytes: &[u8], cfg: &PleReaderConfig, rows: &[u32]) -> Vec<u8> {
    let rb = cfg.row_bytes;
    let mut out = Vec::new();
    for &r in rows {
        if u64::from(r) >= cfg.n_rows {
            out.extend(std::iter::repeat_n(0u8, rb));
        } else {
            let at = cfg.table_offset as usize + r as usize * rb;
            out.extend_from_slice(&bytes[at..at + rb]);
        }
    }
    out
}

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn cfg(offset: u64, rows: u64) -> PleReaderConfig {
    PleReaderConfig::new(offset, rows)
}

#[test]
fn rows_match_the_oracle_including_out_of_range() {
    let c = cfg(100, 1000);
    let src = Mem::new(table(100, 1000, 90));
    let reader = PleReader::open(src.clone(), c.clone()).unwrap();
    let rows = [0u32, 1, 45, 46, 999, 1000, 5_000_000, 3, 3];
    assert_eq!(
        reader.read_rows(&rows).unwrap(),
        oracle(&src.bytes, &c, &rows)
    );
}

#[test]
fn rows_on_one_page_share_one_read_and_straddlers_read_two_pages() {
    // Offset 0: rows 0..=44 are on page 0, row 45 spans bytes 4050..4140 -> pages 0 and 1.
    let c = cfg(0, 200);
    let src = Mem::new(table(0, 200, 90));
    let reader = PleReader::open(src.clone(), c.clone()).unwrap();
    let rows: Vec<u32> = (0..45).collect();
    reader.read_rows(&rows).unwrap();
    let s = reader.snapshot();
    assert_eq!((s.reads, s.dedup_rows, s.bytes), (1, 44, PAGE as u64));
    reader.reset_stats();
    let out = reader.read_rows(&[45]).unwrap();
    assert_eq!(out, oracle(&src.bytes, &c, &[45]));
    let s = reader.snapshot();
    assert_eq!((s.reads, s.bytes), (1, 2 * PAGE as u64));
}

#[test]
fn a_later_straddler_widens_the_read_of_its_first_page() {
    let c = cfg(0, 200);
    let src = Mem::new(table(0, 200, 90));
    let reader = PleReader::open(src.clone(), c.clone()).unwrap();
    let rows = [3u32, 45, 4];
    assert_eq!(
        reader.read_rows(&rows).unwrap(),
        oracle(&src.bytes, &c, &rows)
    );
    let s = reader.snapshot();
    assert_eq!((s.reads, s.dedup_rows, s.bytes), (1, 2, 2 * PAGE as u64));
}

#[test]
fn plan_is_sorted_by_offset_and_covers_every_missing_row_once() {
    let c = cfg(100, 100_000);
    let cache = RowCache::default();
    let rows: Vec<u32> = vec![90_000, 5, 50_000, 6, 70_000, 99_999, 100_000];
    let mut out = vec![0u8; rows.len() * 90];
    let mut stats = ReaderStats::default();
    let plan = plan_reads(&rows, &c, &cache, &mut out, &mut stats);
    assert!(plan.windows(2).all(|w| w[0].offset < w[1].offset));
    assert!(
        plan.iter()
            .all(|r| r.offset % PAGE as u64 == 0 && r.length % PAGE == 0)
    );
    let mut slots: Vec<usize> = plan
        .iter()
        .flat_map(|r| r.uses.iter().map(|u| u.slot))
        .collect();
    slots.sort_unstable();
    assert_eq!(slots, vec![0, 1, 2, 3, 4, 5]); // slot 6 is out of range
    assert_eq!(stats.requests, 7);
}

#[test]
fn cache_serves_repeats_without_reads() {
    let mut c = cfg(100, 1000);
    c.cache_rows = 64;
    let src = Mem::new(table(100, 1000, 90));
    let reader = PleReader::open(src.clone(), c.clone()).unwrap();
    let rows = [10u32, 400, 800];
    let first = reader.read_rows(&rows).unwrap();
    let reads = src.reads.load(Ordering::SeqCst);
    assert_eq!(reader.read_rows(&rows).unwrap(), first);
    assert_eq!(src.reads.load(Ordering::SeqCst), reads);
    let s = reader.snapshot();
    assert_eq!(s.cache_hits, 3);
    assert_eq!(reader.cache_capacity(), 64);
    assert_eq!(reader.cache_size(), 3);
}

#[test]
fn cache_capacity_rounds_down_to_whole_sets_and_zero_disables() {
    assert_eq!(RowCache::new(15, 90).capacity(), 8);
    assert_eq!(RowCache::new(7, 90).capacity(), 0);
    let mut z = RowCache::new(0, 90);
    z.insert(1, &[1u8; 90]);
    assert!(z.find(1).is_none());
}

#[test]
fn cache_is_round_robin_within_a_set_and_bounded() {
    let mut cache = RowCache::new(8, 4); // one set: every row maps to it
    for r in 0..8u32 {
        cache.insert(r, &[r as u8; 4]);
    }
    assert_eq!(cache.len(), 8);
    cache.insert(100, &[100; 4]); // evicts way 0 = row 0
    assert!(cache.find(0).is_none());
    assert_eq!(cache.find(100), Some(&[100u8; 4][..]));
    for r in 1..8u32 {
        assert_eq!(cache.find(r), Some(&[r as u8; 4][..]));
    }
    cache.insert(101, &[101; 4]); // next way = row 1
    assert!(cache.find(1).is_none());
    cache.insert(100, &[9; 4]); // already present: untouched
    assert_eq!(cache.find(100), Some(&[100u8; 4][..]));
    assert_eq!(cache.len(), 8);
}

#[test]
fn a_failed_read_sticks() {
    let c = cfg(0, 1000);
    let src = Mem::new(table(0, 1000, 90));
    let reader = PleReader::open(src.clone(), c).unwrap();
    src.fail.store(true, Ordering::SeqCst);
    assert!(
        reader
            .read_rows(&[5])
            .unwrap_err()
            .0
            .contains("read failed")
    );
    src.fail.store(false, Ordering::SeqCst);
    assert!(reader.read_rows(&[5]).is_err(), "sticky");
}

#[test]
fn a_short_read_inside_the_table_is_an_error() {
    // The source shrinks after open without telling `len`.
    let c = cfg(0, 100);
    let mut bytes = table(0, 100, 90);
    let src = Arc::new(Mem {
        reported_len: Some(AtomicU64::new(bytes.len() as u64)),
        bytes: {
            bytes.truncate(2000);
            bytes
        },
        reads: AtomicU64::new(0),
        fail: AtomicBool::new(false),
        log: Mutex::new(Vec::new()),
    });
    let reader = PleReader::open(src, c).unwrap();
    assert!(
        reader
            .read_rows(&[60])
            .unwrap_err()
            .0
            .contains("short read")
    );
}

#[test]
fn open_rejects_a_table_past_the_end_and_bad_limits() {
    let src = Mem::new(table(0, 10, 90));
    assert!(PleReader::open(src.clone(), cfg(0, 11)).is_err());
    assert!(PleReader::open(src.clone(), cfg(u64::MAX - 5, 1)).is_err());
    let mut c = cfg(0, 10);
    c.max_inflight = 0;
    assert!(PleReader::open(src.clone(), c.clone()).is_err());
    c.max_inflight = 1025;
    assert!(PleReader::open(src.clone(), c.clone()).is_err());
    c.max_inflight = 8;
    c.row_bytes = PAGE + 1;
    assert!(PleReader::open(src.clone(), c.clone()).is_err());
    c.row_bytes = 90;
    c.expected_len = Some(1);
    assert!(
        PleReader::open(src, c)
            .unwrap_err()
            .0
            .contains("changed size")
    );
}

#[test]
fn a_size_change_after_open_fails_collect() {
    let mut c = cfg(0, 100);
    let bytes = table(0, 100, 90);
    c.expected_len = Some(bytes.len() as u64);
    let src = Arc::new(Mem {
        reported_len: Some(AtomicU64::new(bytes.len() as u64)),
        bytes,
        reads: AtomicU64::new(0),
        fail: AtomicBool::new(false),
        log: Mutex::new(Vec::new()),
    });
    let reader = PleReader::open(src.clone(), c).unwrap();
    assert!(reader.read_rows(&[1]).is_ok());
    src.reported_len
        .as_ref()
        .unwrap()
        .store(7, Ordering::SeqCst);
    assert!(
        reader
            .read_rows(&[2])
            .unwrap_err()
            .0
            .contains("changed size")
    );
    assert!(reader.read_rows(&[3]).is_err(), "sticky");
}

#[test]
fn inline_mode_has_no_workers_and_matches() {
    let mut c = cfg(100, 500);
    c.io_threads = Some(0);
    let src = Mem::new(table(100, 500, 90));
    let reader = PleReader::open(src.clone(), c.clone()).unwrap();
    assert!(reader.workers.is_empty());
    let rows: Vec<u32> = (0..60).map(|i| i * 8).collect();
    assert_eq!(
        reader.read_rows(&rows).unwrap(),
        oracle(&src.bytes, &c, &rows)
    );
}

#[test]
fn issue_collect_overlaps_and_tickets_are_independent() {
    let c = cfg(100, 2000);
    let src = Mem::new(table(100, 2000, 90));
    let reader = PleReader::open(src.clone(), c.clone()).unwrap();
    let a_rows = [1u32, 900, 1500];
    let b_rows = [2u32, 901, 1999];
    let a = reader.issue(&a_rows);
    let b = reader.issue(&b_rows);
    assert_eq!(reader.collect(b).unwrap(), oracle(&src.bytes, &c, &b_rows));
    assert_eq!(reader.collect(a).unwrap(), oracle(&src.bytes, &c, &a_rows));
}

#[test]
fn a_dropped_ticket_does_not_wedge_the_reader() {
    let c = cfg(0, 2000);
    let src = Mem::new(table(0, 2000, 90));
    let reader = PleReader::open(src.clone(), c.clone()).unwrap();
    drop(reader.issue(&[1, 500, 1000]));
    assert_eq!(
        reader.read_rows(&[7]).unwrap(),
        oracle(&src.bytes, &c, &[7])
    );
}

#[test]
fn a_ticket_from_another_reader_is_rejected() {
    let c = cfg(0, 100);
    let src = Mem::new(table(0, 100, 90));
    let one = PleReader::open(src.clone(), c.clone()).unwrap();
    let two = PleReader::open(src, c).unwrap();
    assert!(two.collect(one.issue(&[1])).is_err());
}

#[test]
fn injected_delay_is_honoured_and_counted() {
    let c = cfg(0, 2000);
    let src = Mem::new(table(0, 2000, 90));
    let reader = PleReader::open(src, c).unwrap();
    reader.set_injected_delay(Duration::from_millis(40));
    let t = Instant::now();
    reader.read_rows(&[1, 1000, 1900]).unwrap();
    assert!(t.elapsed() >= Duration::from_millis(40));
    let s = reader.snapshot();
    assert_eq!(s.late_injected, s.reads);
    assert!(s.percentile(0.5) >= 40_000.0);
}

#[test]
fn max_inflight_bounds_concurrent_reads() {
    struct Gauge {
        inner: Arc<Mem>,
        now: AtomicU64,
        peak: AtomicU64,
    }
    impl PageSource for Gauge {
        fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
            let n = self.now.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(n, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(3));
            let r = self.inner.read_at(buf, offset);
            self.now.fetch_sub(1, Ordering::SeqCst);
            r
        }
        fn len(&self) -> io::Result<u64> {
            self.inner.len()
        }
    }
    let mut c = cfg(0, 20_000);
    c.max_inflight = 4;
    let gauge = Arc::new(Gauge {
        inner: Mem::new(table(0, 20_000, 90)),
        now: AtomicU64::new(0),
        peak: AtomicU64::new(0),
    });
    let reader = PleReader::open(gauge.clone(), c.clone()).unwrap();
    let rows: Vec<u32> = (0..200).map(|i| i * 90).collect();
    assert_eq!(
        reader.read_rows(&rows).unwrap(),
        oracle(&gauge.inner.bytes, &c, &rows)
    );
    let peak = gauge.peak.load(Ordering::SeqCst);
    assert!((1..=4).contains(&peak), "peak {peak}");
}

#[test]
fn keepalive_reads_a_table_page_when_idle_and_stops_after_the_window() {
    let c = cfg(8192, 5000);
    let src = Mem::new(table(8192, 5000, 90));
    let mut reader = PleReader::open(src.clone(), c.clone()).unwrap();
    reader.set_keepalive(Duration::from_millis(5), Duration::from_millis(120));
    reader.read_rows(&[1]).unwrap();
    let base = reader.snapshot();
    thread::sleep(Duration::from_millis(80));
    let s = reader.snapshot();
    assert!(s.keepalive_reads >= 3, "{}", s.keepalive_reads);
    assert_eq!(
        (s.reads, s.bytes, s.read_us.len()),
        (base.reads, base.bytes, base.read_us.len())
    );
    let end = (c.table_offset + c.n_rows * 90) / PAGE as u64 * PAGE as u64 + PAGE as u64;
    assert!(
        src.log
            .lock()
            .unwrap()
            .iter()
            .all(|&(o, _)| o >= 8192 / PAGE as u64 * PAGE as u64 && o < end)
    );
    thread::sleep(Duration::from_millis(200));
    let settled = reader.snapshot().keepalive_reads;
    thread::sleep(Duration::from_millis(60));
    assert_eq!(
        reader.snapshot().keepalive_reads,
        settled,
        "stopped after the window"
    );
    reader.read_rows(&[2]).unwrap(); // re-arms
    thread::sleep(Duration::from_millis(60));
    assert!(reader.snapshot().keepalive_reads > settled);
}

#[test]
fn a_failing_keepalive_turns_itself_off_not_the_reader() {
    let c = cfg(0, 5000);
    let src = Mem::new(table(0, 5000, 90));
    let mut reader = PleReader::open(src.clone(), c.clone()).unwrap();
    reader.set_keepalive(Duration::from_millis(5), Duration::from_secs(5));
    reader.read_rows(&[1]).unwrap();
    src.fail.store(true, Ordering::SeqCst);
    thread::sleep(Duration::from_millis(60));
    src.fail.store(false, Ordering::SeqCst);
    assert_eq!(
        reader.read_rows(&[2000]).unwrap(),
        oracle(&src.bytes, &c, &[2000])
    );
}

#[test]
fn latency_ring_is_bounded() {
    let c = cfg(0, 50_000);
    let src = Mem::new(table(0, 50_000, 90));
    let mut cc = c;
    cc.io_threads = Some(0);
    let reader = PleReader::open(src, cc).unwrap();
    let rows: Vec<u32> = (0..49_000).step_by(45).collect(); // ~1089 distinct pages
    for _ in 0..70 {
        reader.read_rows(&rows).unwrap();
    }
    assert_eq!(reader.snapshot().read_us.len(), LATENCY_RING);
}

#[test]
fn works_on_a_real_file_with_positional_reads() {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!("ple-reader-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("table.bin");
    let bytes = table(777, 3000, 90);
    std::fs::File::create(&path)
        .unwrap()
        .write_all(&bytes)
        .unwrap();
    let c = PleReaderConfig {
        cache_rows: 32,
        expected_len: Some(bytes.len() as u64),
        ..cfg(777, 3000)
    };
    let reader = PleReader::open(Arc::new(File::open(&path).unwrap()), c.clone()).unwrap();
    let rows: Vec<u32> = (0..3100).step_by(37).collect();
    assert_eq!(reader.read_rows(&rows).unwrap(), oracle(&bytes, &c, &rows));
    drop(reader);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn property_random_requests_always_equal_the_oracle() {
    let mut rng = 0x1234_5678_9ABC_DEF1u64;
    for case in 0..24 {
        let n_rows = 1 + xorshift(&mut rng) % 6000;
        let offset = xorshift(&mut rng) % 9000;
        let rb = [90usize, 160, 37, 4096][(xorshift(&mut rng) % 4) as usize];
        let bytes = table(offset as usize, n_rows as usize, rb);
        let mut c = cfg(offset, n_rows);
        c.row_bytes = rb;
        c.cache_rows = [0, 8, 64, 1024][(xorshift(&mut rng) % 4) as usize];
        c.max_inflight = 1 + (xorshift(&mut rng) % 40) as usize;
        c.io_threads = [None, Some(0), Some(1), Some(5)][(xorshift(&mut rng) % 4) as usize];
        let src = Mem::new(bytes.clone());
        let reader = PleReader::open(src, c.clone()).unwrap();
        for _ in 0..12 {
            let n = (xorshift(&mut rng) % 80) as usize;
            let rows: Vec<u32> = (0..n)
                .map(|_| match xorshift(&mut rng) % 8 {
                    0 => (n_rows + xorshift(&mut rng) % 100) as u32,
                    1 => (xorshift(&mut rng) % n_rows.min(50)) as u32,
                    _ => (xorshift(&mut rng) % n_rows) as u32,
                })
                .collect();
            let ticket = reader.issue(&rows);
            assert_eq!(
                reader.collect(ticket).unwrap(),
                oracle(&bytes, &c, &rows),
                "case {case}"
            );
        }
    }
}

#[test]
fn concurrent_callers_get_their_own_rows() {
    let c = cfg(100, 5000);
    let src = Mem::new(table(100, 5000, 90));
    let mut cc = c.clone();
    cc.cache_rows = 128;
    let reader = Arc::new(PleReader::open(src.clone(), cc).unwrap());
    let handles: Vec<_> = (0..6u64)
        .map(|t| {
            let reader = Arc::clone(&reader);
            let src = Arc::clone(&src);
            let c = c.clone();
            thread::spawn(move || {
                let mut rng = 77 + t;
                for _ in 0..40 {
                    let rows: Vec<u32> = (0..16)
                        .map(|_| (xorshift(&mut rng) % 5100) as u32)
                        .collect();
                    assert_eq!(
                        reader.read_rows(&rows).unwrap(),
                        oracle(&src.bytes, &c, &rows)
                    );
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn aligned_buffers_start_on_a_page() {
    for _ in 0..16 {
        let mut b = AlignedBuf::new(2 * PAGE);
        assert_eq!(b.window(2 * PAGE).as_ptr() as usize % PAGE, 0);
    }
}

#[test]
fn probe_reads_an_aligned_page_and_reports_failures() {
    let src = Mem::new(table(0, 200, 90));
    assert!(probe_aligned_read(src.as_ref(), 5000));
    assert_eq!(src.log.lock().unwrap()[0], (4096, PAGE));
    src.fail.store(true, Ordering::SeqCst);
    assert!(!probe_aligned_read(src.as_ref(), 0));
    assert!(!probe_aligned_read(Mem::new(vec![]).as_ref(), 0));
}

/// Upstream 41cf05a0 `36381540` (`ngram/ple_reader_test.cpp` `prefetched_keys_are_reused`, issue #2622): `gather_batch` matched
/// the prefetched tokens by position, so a prefetch of A..F gathered as D,E,F,A,B,C (or A gathered as A,A,A) read rows that were
/// already in flight a second time. Here a ticket owns its rows and the row cache is keyed by row, so there is no position to
/// match; this pins that: every output slot holds the bytes of ITS row whatever the order, duplication or overlap of the tickets
/// in flight, and a row already fetched is not read again.
#[test]
fn prefetched_keys_are_matched_by_row_never_by_position() {
    struct Case {
        name: &'static str,
        pre: Vec<u32>,
        want: Vec<u32>,
        /// every wanted row is among the prefetched ones: with the cache on, it needs no read of its own
        covered: bool,
    }
    // rows 2 pages apart (90-byte rows: 45 to a page) so that no two rows share a page and reads count rows
    let row = |i: u32| i * 90;
    let seventeen: Vec<u32> = (0..17).map(row).collect();
    let cases = vec![
        Case { name: "ordered", pre: vec![row(0), row(1)], want: vec![row(0), row(1)], covered: true },
        Case {
            name: "permutation",
            pre: (0..6).map(row).collect(),
            want: [3, 4, 5, 0, 1, 2].map(row).to_vec(),
            covered: true,
        },
        Case { name: "subset", pre: (0..6).map(row).collect(), want: vec![row(4), row(1)], covered: true },
        Case { name: "duplicates", pre: vec![row(0)], want: vec![row(0), row(0), row(0)], covered: true },
        Case { name: "duplicate prefetch", pre: vec![row(0), row(0), row(1)], want: vec![row(0), row(1)], covered: true },
        Case { name: "missing key", pre: vec![row(0), row(1)], want: vec![row(0), row(2)], covered: false },
        Case { name: "extra prefetch", pre: (0..3).map(row).collect(), want: vec![row(1)], covered: true },
        Case { name: "none", pre: vec![row(0)], want: vec![], covered: true },
        Case { name: "over the window", pre: vec![row(0), row(1)], want: seventeen.clone(), covered: false },
        Case { name: "window overflow", pre: seventeen, want: vec![row(16)], covered: true },
        Case { name: "out of range among them", pre: vec![row(1), 9_999_999], want: vec![9_999_999, row(1)], covered: false },
    ];
    for cache_rows in [0u64, 8192] {
        for io_threads in [Some(0usize), None, Some(3)] {
            for case in &cases {
                let c = {
                    let mut c = cfg(100, 2000 * 90);
                    c.cache_rows = cache_rows;
                    c.io_threads = io_threads;
                    c
                };
                let tag = format!("{} (cache {cache_rows}, io {io_threads:?})", case.name);
                let src = Mem::new(table(100, 2000 * 90, 90));
                let reader = PleReader::open(src.clone(), c.clone()).unwrap();
                // everything below is in flight at once; the wanted ticket is issued last, collected first, the others in
                // reverse order of issue
                let tickets: Vec<_> = case.pre.iter().map(|&r| reader.issue(&[r])).collect();
                let wanted = reader.issue(&case.want);
                assert_eq!(reader.collect(wanted).unwrap(), oracle(&src.bytes, &c, &case.want), "{tag}: wanted");
                for (ticket, &r) in tickets.into_iter().zip(&case.pre).rev() {
                    assert_eq!(reader.collect(ticket).unwrap(), oracle(&src.bytes, &c, &[r]), "{tag}: prefetched {r}");
                }
                // the same keys again, one batch in the reverse order: slot i is row want[i]
                let mut rev = case.want.clone();
                rev.reverse();
                let before = reader.snapshot();
                let again = reader.read_rows(&rev).unwrap();
                assert_eq!(again, oracle(&src.bytes, &c, &rev), "{tag}: reversed");
                if cache_rows > 0 && !case.want.is_empty() {
                    // every in-range row was fetched above, so none is read again
                    let after = reader.snapshot();
                    let in_range = rev.iter().filter(|&&r| u64::from(r) < c.n_rows).count() as u64;
                    assert_eq!(after.reads, before.reads, "{tag}: a row already fetched is read again");
                    assert_eq!(after.cache_hits - before.cache_hits, in_range, "{tag}: cache hits");
                }
                // prefetch collected first, then the wanted rows: a covered batch costs no read when the cache is on
                let reader = PleReader::open(src.clone(), c.clone()).unwrap();
                for &r in &case.pre {
                    reader.read_rows(&[r]).unwrap();
                }
                let before = reader.snapshot();
                assert_eq!(reader.read_rows(&case.want).unwrap(), oracle(&src.bytes, &c, &case.want), "{tag}: after prefetch");
                let after = reader.snapshot();
                if cache_rows > 0 && case.covered {
                    assert_eq!(after.reads, before.reads, "{tag}: a prefetched row is read again");
                }
                // a batch never reads more pages than it has distinct rows
                let distinct: std::collections::HashSet<_> = case.want.iter().collect();
                assert!(after.reads - before.reads <= distinct.len() as u64, "{tag}: reads {}", after.reads - before.reads);
            }
        }
    }
}

// ---- a failed read never leaves a later ticket waiting (upstream ebe3383a: after a failed read the worker parked, `issue` kept
// queueing and the next `collect` blocked for ever). Every blocking call below runs on its own thread with a deadline.

/// Run `f` on a thread and return its result, or panic when it does not finish in five seconds (the hang this guards against).
fn within<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(Duration::from_secs(5)).unwrap_or_else(|_| panic!("{what}: blocked for ever"))
}

/// A source that fails (or panics) on the reads of one page, like a bad sector, and serves every other page.
struct Flaky {
    bytes: Vec<u8>,
    bad_page: u64,
    panic: bool,
}

impl PageSource for Flaky {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        let end = offset + buf.len() as u64;
        if offset / PAGE as u64 <= self.bad_page && self.bad_page < end.div_ceil(PAGE as u64) {
            assert!(!self.panic, "injected panic in read_at");
            return Err(io::Error::other("injected"));
        }
        let start = (offset as usize).min(self.bytes.len());
        let stop = (start + buf.len()).min(self.bytes.len());
        buf[..stop - start].copy_from_slice(&self.bytes[start..stop]);
        Ok(stop - start)
    }
    fn len(&self) -> io::Result<u64> {
        Ok(self.bytes.len() as u64)
    }
}

/// Rows whose first page is page `page` of a table at offset 0 with 90-byte rows (row 45 = byte 4050 straddles pages 0 and 1).
fn row_on_page(page: u64) -> u32 {
    (page * PAGE as u64 / 90 + 1) as u32
}

fn flaky_reader(threads: Option<usize>, panic: bool) -> Arc<PleReader> {
    let mut c = cfg(0, 4000);
    c.io_threads = threads;
    c.max_inflight = 8;
    let source = Arc::new(Flaky { bytes: table(0, 4000, 90), bad_page: 10, panic });
    Arc::new(PleReader::open(source, c).unwrap())
}

#[test]
fn after_a_failed_read_every_ticket_and_every_later_issue_returns_the_error_and_never_blocks() {
    for threads in [Some(0), Some(1), Some(2), None] {
        let reader = flaky_reader(threads, false);
        // tickets issued before the failure surfaces: one on the bad page, others behind it in the queue
        let bad = row_on_page(10);
        let tickets: Vec<_> = [vec![row_on_page(1)], vec![bad], vec![row_on_page(2), row_on_page(3)], vec![row_on_page(4)]]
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
        // the worker that met the panic is still there (or the reads run inline): later tickets fail promptly, they do not wait
        let r = Arc::clone(&reader);
        assert!(within("later ticket", move || r.read_rows(&[row_on_page(2)])).is_err(), "{threads:?}");
    }
}
