//! Plumbing of the PLE row reader: the File page source, error display, config and statistics helpers, the row
//! cache, read planning (cache hits and out-of-range rows resolved, the rest grouped by page), aligned buffers.

use super::{
    AlignedBuf, EMPTY, File, HashMap, Mutex, MutexGuard, PAGE, PageSource, PlannedRead, PleError, PleReaderConfig,
    ROW_BYTES, ReaderStats, RowCache, State, Use, WAYS, fmt, io,
};

impl PageSource for File {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        #[cfg(unix)]
        {
            std::os::unix::fs::FileExt::read_at(self, buf, offset)
        }
        #[cfg(windows)]
        {
            std::os::windows::fs::FileExt::seek_read(self, buf, offset)
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (buf, offset);
            Err(io::Error::new(io::ErrorKind::Unsupported, "positional reads unavailable"))
        }
    }

    fn len(&self) -> io::Result<u64> {
        Ok(self.metadata()?.len())
    }
}

impl fmt::Display for PleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for PleError {}

pub(super) fn err<T>(message: impl Into<String>) -> Result<T, PleError> {
    Err(PleError(format!("PleReader: {}", message.into())))
}

impl PleReaderConfig {
    pub fn new(table_offset: u64, n_rows: u64) -> Self {
        Self {
            table_offset,
            n_rows,
            row_bytes: ROW_BYTES,
            max_inflight: 64,
            cache_rows: 0,
            io_threads: None,
            expected_len: None,
        }
    }
}

impl ReaderStats {
    pub fn percentile(&self, q: f64) -> f64 {
        if self.read_us.is_empty() {
            return 0.0;
        }
        let mut v = self.read_us.clone();
        let k = ((q * (v.len() - 1) as f64 + 0.5) as usize).min(v.len() - 1);
        v.select_nth_unstable_by(k, f32::total_cmp);
        f64::from(v[k])
    }
}

impl RowCache {
    pub fn new(rows: u64, row_bytes: usize) -> Self {
        let sets = rows / WAYS as u64;
        let slots = (sets as usize) * WAYS;
        Self {
            sets,
            rb: row_bytes,
            keys: vec![EMPTY; slots],
            data: vec![0; slots * row_bytes],
            next: vec![0; sets as usize],
            used: 0,
        }
    }

    pub(super) fn mix(row: u32) -> u64 {
        let x = u64::from(row).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^ (x >> 29)
    }

    pub fn capacity(&self) -> u64 {
        self.sets * WAYS as u64
    }

    pub fn len(&self) -> u64 {
        self.used
    }

    pub fn is_empty(&self) -> bool {
        self.used == 0
    }

    pub fn find(&self, row: u32) -> Option<&[u8]> {
        if self.sets == 0 {
            return None;
        }
        let s = (Self::mix(row) % self.sets) as usize;
        (0..WAYS).find(|&w| self.keys[s * WAYS + w] == row).map(|w| {
            let at = (s * WAYS + w) * self.rb;
            &self.data[at..at + self.rb]
        })
    }

    pub fn insert(&mut self, row: u32, bytes: &[u8]) {
        if self.sets == 0 || self.find(row).is_some() {
            return;
        }
        debug_assert_eq!(bytes.len(), self.rb);
        let s = (Self::mix(row) % self.sets) as usize;
        let w = usize::from(self.next[s]);
        self.next[s] = ((w + 1) % WAYS) as u8;
        if self.keys[s * WAYS + w] == EMPTY {
            self.used += 1;
        }
        self.keys[s * WAYS + w] = row;
        let at = (s * WAYS + w) * self.rb;
        self.data[at..at + self.rb].copy_from_slice(bytes);
    }
}

/// Plan the reads of a ticket exactly as `PleReader::issue` does: cache hits
/// and out-of-range rows are resolved into `out` immediately, the rest are
/// grouped by first page (a later row on the page may widen the read to two
/// pages) and sorted by offset.
pub fn plan_reads(
    rows: &[u32],
    cfg: &PleReaderConfig,
    cache: &RowCache,
    out: &mut [u8],
    stats: &mut ReaderStats,
) -> Vec<PlannedRead> {
    let rb = cfg.row_bytes;
    let mut by_page: HashMap<u64, usize> = HashMap::new();
    let mut jobs: Vec<PlannedRead> = Vec::new();
    for (i, &row) in rows.iter().enumerate() {
        let dst = &mut out[i * rb..(i + 1) * rb];
        stats.requests += 1;
        if resolve_without_read(row, dst, cfg, cache, stats) {
            continue;
        }
        let (first, length, used) = locate_row(cfg, row, i);
        merge_read(&mut by_page, &mut jobs, (first, length), used, stats);
    }
    // Sorted by offset: prefill chunks then read the SSD in near-sequential order.
    jobs.sort_by_key(|job| job.offset);
    jobs
}

/// A row outside the table reads as zeros and a cached row is copied; neither needs a read (true).
fn resolve_without_read(
    row: u32,
    dst: &mut [u8],
    cfg: &PleReaderConfig,
    cache: &RowCache,
    stats: &mut ReaderStats,
) -> bool {
    if u64::from(row) >= cfg.n_rows {
        dst.fill(0);
        return true;
    }
    if let Some(hit) = cache.find(row) {
        dst.copy_from_slice(hit);
        stats.cache_hits += 1;
        return true;
    }
    false
}

/// (first page offset, read length, use) of a row that has to be read; the length is two pages when the row straddles.
fn locate_row(cfg: &PleReaderConfig, row: u32, slot: usize) -> (u64, usize, Use) {
    let rb = cfg.row_bytes;
    let at = cfg.table_offset + u64::from(row) * rb as u64;
    let first = at / PAGE as u64 * PAGE as u64;
    let length = ((at + rb as u64 - 1) / PAGE as u64 * PAGE as u64 - first) as usize + PAGE;
    (first, length, Use { row, in_page: (at - first) as usize, slot })
}

/// Adds the use to the read of its first page (widening it if needed), or starts a read for that page.
fn merge_read(
    by_page: &mut HashMap<u64, usize>,
    jobs: &mut Vec<PlannedRead>,
    (first, length): (u64, usize),
    used: Use,
    stats: &mut ReaderStats,
) {
    if let Some(&j) = by_page.get(&first) {
        jobs[j].length = jobs[j].length.max(length);
        jobs[j].uses.push(used);
        stats.dedup_rows += 1;
    } else {
        by_page.insert(first, jobs.len());
        jobs.push(PlannedRead { offset: first, length, uses: vec![used] });
    }
}

pub(super) fn lock(m: &Mutex<State>) -> MutexGuard<'_, State> {
    // A panicking worker must not wedge the reader: the data is still coherent
    // (every mutation is completed before the lock is released) and the error
    // path reports failures through `State::error`.
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl AlignedBuf {
    pub(super) fn new(len: usize) -> Self {
        let raw = vec![0u8; len + PAGE];
        let start = (PAGE - raw.as_ptr() as usize % PAGE) % PAGE;
        Self { raw, start, len }
    }
    pub(super) fn window(&mut self, len: usize) -> &mut [u8] {
        &mut self.raw[self.start..self.start + len.min(self.len)]
    }
}

/// Whether `source` serves one page-aligned page read at the page holding
/// `offset`, through a 4 KiB-aligned buffer. Used to accept an unbuffered
/// (O_DIRECT) handle only once it demonstrably works on this filesystem.
pub fn probe_aligned_read(source: &(impl PageSource + ?Sized), offset: u64) -> bool {
    let mut buf = AlignedBuf::new(PAGE);
    let page = offset / PAGE as u64 * PAGE as u64;
    matches!(read_full_at(source, buf.window(PAGE), page), Ok(n) if n > 0)
}

pub(super) fn read_full_at(source: &(impl PageSource + ?Sized), buf: &mut [u8], offset: u64) -> io::Result<usize> {
    let mut total = 0;
    while total < buf.len() {
        match source.read_at(&mut buf[total..], offset + total as u64) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}
