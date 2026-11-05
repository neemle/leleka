//! Large-block, high-queue-depth reads of a cold file, with the page cache kept out of the way.
//!
//! A cold start reads two things that are tens of gigabytes long: the KAR archive (copied once into a sealed memfd) and
//! the routed-expert tensors of shard 0 (copied into the page-locked bank). A plain `read()` loop asks the device for
//! one 128 KiB readahead window at a time (queue depth 1-2); on the 5090 server's NVMe that ran at 8-35 MB/s while
//! the same drive does well over 1 GB/s when many requests are in flight (`docs/unattended.md`, "Fast cold load").
//! Here several threads each read large aligned blocks, so the device sees a deep queue.
//!
//! Three strategies, one result (the bytes are the file's, in every strategy):
//!
//! * [`Strategy::Direct`]: `O_DIRECT` into 4 KiB-aligned bounce buffers. The page cache is never touched, so nothing
//!   has to be evicted afterwards and the machine's free-memory state (huge-page blocks) is left alone.
//! * [`Strategy::Advise`]: buffered `pread` with `posix_fadvise(WILLNEED)` kept ahead of the readers and
//!   `posix_fadvise(DONTNEED)` behind them, so the cache holds a bounded window, never the file.
//! * [`Strategy::Plain`]: buffered `pread` of large blocks and eviction behind (the fallback where the other two are
//!   refused, and the reference for tests).
//!
//! `Direct` falls back to `Advise` when the file system refuses `O_DIRECT` (tmpfs, some network and FUSE mounts); the
//! fall-back is reported in [`Report::strategy`]. Memory is bounded by `threads * (chunk + 8 KiB)`. No `unsafe`.
//! Nothing here decides what a digest means: a short read that is not the end of the file, or a file that ends early,
//! is an error, as with `read_exact`.
use std::{
    fs::File,
    io,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

/// Alignment of `O_DIRECT` offsets, lengths and buffers (the logical block size is never larger on supported devices).
const ALIGN: usize = 4096;

/// Spans below this are not worth the threads: callers keep their ordinary read for them.
pub const MIN_PARALLEL_BYTES: u64 = 64 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    Direct,
    Advise,
    Plain,
}

impl Strategy {
    pub fn as_str(self) -> &'static str {
        match self {
            Strategy::Direct => "direct",
            Strategy::Advise => "advise",
            Strategy::Plain => "plain",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub strategy: Strategy,
    /// Reader threads (each has one block in flight).
    pub threads: usize,
    /// Bytes per block (a multiple of 4096).
    pub chunk: usize,
    /// `Advise` only: how far ahead of the readers `WILLNEED` runs.
    pub ahead: u64,
}

impl Plan {
    /// The defaults, then the environment (`LELEKA_LOAD_READ=direct|advise|plain`, `LELEKA_LOAD_THREADS=N`,
    /// `LELEKA_LOAD_CHUNK_MIB=N`, `LELEKA_LOAD_AHEAD_MIB=N`): the switches that let one binary be measured in each form.
    pub fn from_env() -> Plan {
        Plan::with_overrides(Plan::default(), |name| std::env::var(name).ok())
    }

    pub fn with_overrides(mut plan: Plan, var: impl Fn(&str) -> Option<String>) -> Plan {
        if let Some(text) = var("LELEKA_LOAD_READ") {
            plan.strategy = match text.trim() {
                "direct" => Strategy::Direct,
                "advise" => Strategy::Advise,
                "plain" => Strategy::Plain,
                _ => plan.strategy,
            };
        }
        if let Some(n) = var("LELEKA_LOAD_THREADS").and_then(|t| t.trim().parse::<usize>().ok()) {
            plan.threads = n.clamp(1, 128);
        }
        if let Some(n) = var("LELEKA_LOAD_CHUNK_MIB").and_then(|t| t.trim().parse::<usize>().ok()) {
            plan.chunk = (n.clamp(1, 256)) << 20;
        }
        if let Some(n) = var("LELEKA_LOAD_AHEAD_MIB").and_then(|t| t.trim().parse::<u64>().ok()) {
            plan.ahead = n.clamp(1, 8192) << 20;
        }
        plan
    }
}

impl Default for Plan {
    fn default() -> Self {
        Plan {
            strategy: Strategy::Direct,
            threads: 32,
            chunk: 8 << 20,
            ahead: 1 << 30,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Report {
    /// The strategy that actually ran (`Direct` becomes `Advise` where `O_DIRECT` is refused).
    pub strategy: Strategy,
    pub bytes: u64,
    pub elapsed: Duration,
}

impl Report {
    pub fn mb_per_s(&self) -> f64 {
        self.bytes as f64 / self.elapsed.as_secs_f64().max(1e-9) / 1e6
    }
}

/// A byte buffer whose start is 4 KiB-aligned, without `unsafe`.
struct Aligned {
    raw: Vec<u8>,
    start: usize,
    len: usize,
}

impl Aligned {
    fn new(len: usize) -> io::Result<Aligned> {
        let mut raw = Vec::new();
        raw.try_reserve_exact(len + ALIGN)
            .map_err(|_| io::Error::new(io::ErrorKind::OutOfMemory, "read buffer"))?;
        raw.resize(len + ALIGN, 0);
        let start = (ALIGN - raw.as_ptr() as usize % ALIGN) % ALIGN;
        Ok(Aligned { raw, start, len })
    }
    fn bytes(&mut self) -> &mut [u8] {
        &mut self.raw[self.start..self.start + self.len]
    }
}

/// Reopen the open file (the same inode, no pathname lookup) with `O_DIRECT`.
#[cfg(target_os = "linux")]
fn open_direct(file: &File) -> io::Result<File> {
    use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(format!("/proc/self/fd/{}", file.as_raw_fd()))
}

#[cfg(not(target_os = "linux"))]
fn open_direct(_file: &File) -> io::Result<File> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "O_DIRECT"))
}

#[cfg(unix)]
fn read_at(file: &File, buffer: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buffer, offset)
}

#[cfg(windows)]
fn read_at(file: &File, buffer: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buffer, offset)
}

/// Fill `buffer` from `offset`; `Ok(n)` with `n < buffer.len()` only at the end of the file.
fn read_full(file: &File, buffer: &mut [u8], offset: u64) -> io::Result<usize> {
    let mut done = 0;
    while done < buffer.len() {
        match read_at(file, &mut buffer[done..], offset + done as u64) {
            Ok(0) => break,
            Ok(n) => done += n,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(done)
}

#[cfg(target_os = "linux")]
fn advise(file: &File, offset: u64, len: u64, advice: rustix::fs::Advice) {
    if let Some(len) = std::num::NonZeroU64::new(len) {
        let _ = rustix::fs::fadvise(file, offset, Some(len), advice);
    }
}

/// Drop the clean page-cache pages of `file[offset .. offset + len]` (best effort; never `drop_caches`).
pub fn evict(file: &File, offset: u64, len: u64) {
    #[cfg(target_os = "linux")]
    advise(file, offset, len, rustix::fs::Advice::DontNeed);
    #[cfg(not(target_os = "linux"))]
    let _ = (file, offset, len);
}

struct Shared<'a, F> {
    file: &'a File,
    direct: Option<File>,
    strategy: Strategy,
    start: u64,
    len: u64,
    file_len: u64,
    chunk: u64,
    ahead: u64,
    next: AtomicU64,
    advised_to: AtomicU64,
    failure: Mutex<Option<io::Error>>,
    sink: &'a F,
}

impl<F: Fn(u64, &[u8]) -> io::Result<()> + Sync> Shared<'_, F> {
    fn failed(&self) -> bool {
        self.failure.lock().is_ok_and(|f| f.is_some())
    }

    fn fail(&self, error: io::Error) {
        if let Ok(mut slot) = self.failure.lock() {
            slot.get_or_insert(error);
        }
    }

    fn worker(&self, buffer: &mut Aligned) {
        let chunks = self.len.div_ceil(self.chunk);
        loop {
            if self.failed() {
                return;
            }
            let index = self.next.fetch_add(1, Ordering::Relaxed);
            if index >= chunks {
                return;
            }
            let offset = self.start + index * self.chunk;
            let count = (self.len - index * self.chunk).min(self.chunk) as usize;
            if let Err(error) = self.read_block(buffer, offset, count) {
                self.fail(error);
                return;
            }
        }
    }

    fn read_block(&self, buffer: &mut Aligned, offset: u64, count: usize) -> io::Result<()> {
        match (&self.direct, self.strategy) {
            (Some(direct), Strategy::Direct) => {
                let aligned = offset - offset % ALIGN as u64;
                let lead = (offset - aligned) as usize;
                let want = (lead + count).next_multiple_of(ALIGN);
                let got = read_full(direct, &mut buffer.bytes()[..want], aligned)?;
                if got < lead + count {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "the file ended before the span did",
                    ));
                }
                (self.sink)(offset, &buffer.bytes()[lead..lead + count])
            }
            _ => {
                if self.strategy == Strategy::Advise {
                    self.keep_ahead(offset + count as u64);
                }
                let got = read_full(self.file, &mut buffer.bytes()[..count], offset)?;
                if got < count {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "the file ended before the span did",
                    ));
                }
                (self.sink)(offset, &buffer.bytes()[..count])?;
                evict(self.file, offset, count as u64);
                Ok(())
            }
        }
    }

    /// Make sure `WILLNEED` covers `ahead` bytes beyond `until` (each byte is advised once).
    fn keep_ahead(&self, until: u64) {
        let target = (until + self.ahead)
            .min(self.file_len)
            .min(self.start + self.len);
        let mut done = self.advised_to.load(Ordering::Relaxed).max(self.start);
        while done < target {
            match self.advised_to.compare_exchange(
                done,
                target,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    #[cfg(target_os = "linux")]
                    advise(self.file, done, target - done, rustix::fs::Advice::WillNeed);
                    return;
                }
                Err(now) => done = now.max(self.start),
            }
        }
    }
}

/// Read `file[start .. start + len]` in blocks on several threads and hand each block to `sink(absolute_offset, bytes)`.
/// Blocks arrive in no particular order, from different threads; each covers a distinct range of at most `plan.chunk`
/// bytes. The first error stops the others and is returned.
pub fn for_each_chunk<F>(
    file: &File,
    start: u64,
    len: u64,
    plan: Plan,
    sink: F,
) -> io::Result<Report>
where
    F: Fn(u64, &[u8]) -> io::Result<()> + Sync,
{
    let began = Instant::now();
    let file_len = file.metadata()?.len();
    if start.checked_add(len).is_none_or(|end| end > file_len) {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "the span is beyond the end of the file",
        ));
    }
    let chunk = (plan.chunk.max(ALIGN) / ALIGN * ALIGN) as u64;
    let mut strategy = plan.strategy;
    let mut direct = None;
    if strategy == Strategy::Direct {
        match open_direct(file) {
            Ok(handle) => direct = Some(handle),
            Err(_) => strategy = Strategy::Advise,
        }
    }
    if len == 0 {
        return Ok(Report {
            strategy,
            bytes: 0,
            elapsed: began.elapsed(),
        });
    }
    // The block that reaches the file's last bytes may be shorter than its aligned length: `read_full` stops at the end.
    let threads = plan.threads.clamp(1, len.div_ceil(chunk) as usize);
    let buffer_len = chunk as usize + 2 * ALIGN;
    let mut buffers = Vec::with_capacity(threads);
    for _ in 0..threads {
        buffers.push(Aligned::new(buffer_len)?);
    }
    let mut shared = Shared {
        file,
        direct,
        strategy,
        start,
        len,
        file_len,
        chunk,
        ahead: plan.ahead,
        next: AtomicU64::new(0),
        advised_to: AtomicU64::new(start),
        failure: Mutex::new(None),
        sink: &sink,
    };
    if strategy == Strategy::Advise {
        // The first window before any reader asks.
        shared.keep_ahead(start);
    }
    // A direct handle that the file system accepted at open but refuses at read (EINVAL): retry the first block
    // once with the buffered strategy instead of failing the whole load.
    if let (Some(direct), Strategy::Direct) = (&shared.direct, shared.strategy) {
        let mut probe = Aligned::new(ALIGN)?;
        let aligned = start - start % ALIGN as u64;
        if read_full(direct, probe.bytes(), aligned).is_err() {
            shared.direct = None;
            shared.strategy = Strategy::Advise;
            shared.keep_ahead(start);
        }
    }
    let used = shared.strategy;
    thread::scope(|scope| {
        let shared = &shared;
        for buffer in buffers.iter_mut() {
            scope.spawn(move || shared.worker(buffer));
        }
    });
    if let Some(error) = shared.failure.into_inner().ok().flatten() {
        return Err(error);
    }
    if used != Strategy::Direct {
        evict(file, start, len);
    }
    Ok(Report {
        strategy: used,
        bytes: len,
        elapsed: began.elapsed(),
    })
}

/// Fill `dest` with `file[start .. start + dest.len()]`.
pub fn read_into(file: &File, start: u64, dest: &mut [u8], plan: Plan) -> io::Result<Report> {
    let chunk = plan.chunk.max(ALIGN) / ALIGN * ALIGN;
    let len = dest.len() as u64;
    let pieces: Vec<Mutex<&mut [u8]>> = dest.chunks_mut(chunk).map(Mutex::new).collect();
    let plan = Plan { chunk, ..plan };
    for_each_chunk(file, start, len, plan, |offset, bytes| {
        let index = ((offset - start) / chunk as u64) as usize;
        let mut piece = pieces
            .get(index)
            .ok_or_else(|| io::Error::other("block outside the destination"))?
            .lock()
            .map_err(|_| io::Error::other("destination lock poisoned"))?;
        if piece.len() != bytes.len() {
            return Err(io::Error::other(
                "block length differs from the destination piece",
            ));
        }
        piece.copy_from_slice(bytes);
        Ok(())
    })
}

#[cfg(test)]
mod tests;
