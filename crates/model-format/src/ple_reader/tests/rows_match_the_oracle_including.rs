//! Tests of tests by topic (moved out of the test file by STRA-338): rows_match_the_oracle_including_out_of_range, rows_on_one_page_share_one_read_and_straddlers_read_two_pages, a_later_straddler_widens_the_read_of_its_first_page, plan_is_sorted_by_offset_and_covers_every_missing_row_once ....

#[allow(unused_imports)]
use super::*;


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
