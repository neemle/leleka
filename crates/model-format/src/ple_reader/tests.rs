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

#[path = "tests/rows_match_the_oracle_including.rs"]
mod rows_match_the_oracle_including;
#[path = "tests/max_inflight_bounds_concurrent_reads.rs"]
mod max_inflight_bounds_concurrent_reads;
#[path = "tests/prefetched_keys_are_matched.rs"]
mod prefetched_keys_are_matched;
