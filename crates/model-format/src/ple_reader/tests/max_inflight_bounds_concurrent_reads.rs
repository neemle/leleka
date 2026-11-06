//! Tests of tests by topic (moved out of the test file by STRA-338): max_inflight_bounds_concurrent_reads, keepalive_reads_a_table_page_when_idle_and_stops_after_the_window, a_failing_keepalive_turns_itself_off_not_the_reader, latency_ring_is_bounded ....

#[allow(unused_imports)]
use super::*;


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
