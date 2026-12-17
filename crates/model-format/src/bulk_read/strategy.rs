//! Read configuration and low-level IO of the bulk reader: Strategy and Plan (defaults plus LELEKA_LOAD_* env
//! overrides), aligned bounce buffers, O_DIRECT reopen, pread, fadvise and eviction, and the per-block worker loop.

use super::{ALIGN, Aligned, File, Ordering, Plan, Report, Shared, Strategy, io};

impl Strategy {
    pub fn as_str(self) -> &'static str {
        match self {
            Strategy::Direct => "direct",
            Strategy::Advise => "advise",
            Strategy::Plain => "plain",
        }
    }
}

impl Plan {
    /// The defaults, then the environment (`LELEKA_LOAD_READ=direct|advise|plain`, `LELEKA_LOAD_THREADS=N`,
    /// `LELEKA_LOAD_CHUNK_MIB=N`, `LELEKA_LOAD_AHEAD_MIB=N`): the switches that let one binary be measured in each
    /// form.
    pub fn from_env() -> Plan {
        Plan::with_overrides(Plan::default(), crate::settings::load_variable)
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
        Plan { strategy: Strategy::Direct, threads: 32, chunk: 8 << 20, ahead: 1 << 30 }
    }
}

impl Report {
    pub fn mb_per_s(&self) -> f64 {
        self.bytes as f64 / self.elapsed.as_secs_f64().max(1e-9) / 1e6
    }
}

impl Plan {
    /// The bytes this plan holds at its peak while reading `len` of file: one aligned block per reader, plus the
    /// probe. A caller sizing a memory admission adds it to what it keeps.
    pub fn transient_bytes(&self, len: u64) -> usize {
        let chunk = self.chunk.max(ALIGN) / ALIGN * ALIGN;
        let readers = self.threads.clamp(1, usize::try_from(len).unwrap_or(usize::MAX).div_ceil(chunk));
        readers.checked_mul(chunk + 3 * ALIGN).and_then(|n| n.checked_add(2 * ALIGN)).unwrap_or(usize::MAX)
    }
}

impl Aligned {
    pub(super) fn new(len: usize) -> io::Result<Aligned> {
        let mut raw = Vec::new();
        raw.try_reserve_exact(len + ALIGN).map_err(|_| io::Error::new(io::ErrorKind::OutOfMemory, "read buffer"))?;
        raw.resize(len + ALIGN, 0);
        let start = (ALIGN - raw.as_ptr() as usize % ALIGN) % ALIGN;
        Ok(Aligned { raw, start, len })
    }
    pub(super) fn bytes(&mut self) -> &mut [u8] {
        &mut self.raw[self.start..self.start + self.len]
    }
}

/// Reopen the open file (the same inode, no pathname lookup) with `O_DIRECT`.
#[cfg(target_os = "linux")]
pub(super) fn open_direct(file: &File) -> io::Result<File> {
    use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(format!("/proc/self/fd/{}", file.as_raw_fd()))
}

#[cfg(not(target_os = "linux"))]
pub(super) fn open_direct(_file: &File) -> io::Result<File> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "O_DIRECT"))
}

#[cfg(unix)]
pub(super) fn read_at(file: &File, buffer: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buffer, offset)
}

#[cfg(windows)]
pub(super) fn read_at(file: &File, buffer: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buffer, offset)
}

/// Fill `buffer` from `offset`; `Ok(n)` with `n < buffer.len()` only at the end of the file.
pub(super) fn read_full(file: &File, buffer: &mut [u8], offset: u64) -> io::Result<usize> {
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
pub(super) fn advise(file: &File, offset: u64, len: u64, advice: rustix::fs::Advice) {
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

impl<F: Fn(u64, &[u8]) -> io::Result<()> + Sync> Shared<'_, F> {
    pub(super) fn failed(&self) -> bool {
        self.failure.lock().is_ok_and(|f| f.is_some())
    }

    pub(super) fn fail(&self, error: io::Error) {
        if let Ok(mut slot) = self.failure.lock() {
            slot.get_or_insert(error);
        }
    }

    pub(super) fn worker(&self, buffer: &mut Aligned) {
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

    pub(super) fn read_block(&self, buffer: &mut Aligned, offset: u64, count: usize) -> io::Result<()> {
        match (&self.direct, self.strategy) {
            (Some(direct), Strategy::Direct) => {
                let aligned = offset - offset % ALIGN as u64;
                let lead = (offset - aligned) as usize;
                let want = (lead + count).next_multiple_of(ALIGN);
                let got = read_full(direct, &mut buffer.bytes()[..want], aligned)?;
                if got < lead + count {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the file ended before the span did"));
                }
                (self.sink)(offset, &buffer.bytes()[lead..lead + count])
            }
            _ => {
                if self.strategy == Strategy::Advise {
                    self.keep_ahead(offset + count as u64);
                }
                let got = read_full(self.file, &mut buffer.bytes()[..count], offset)?;
                if got < count {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the file ended before the span did"));
                }
                (self.sink)(offset, &buffer.bytes()[..count])?;
                evict(self.file, offset, count as u64);
                Ok(())
            }
        }
    }

    /// Make sure `WILLNEED` covers `ahead` bytes beyond `until` (each byte is advised once).
    pub(super) fn keep_ahead(&self, until: u64) {
        let target = (until + self.ahead).min(self.file_len).min(self.start + self.len);
        let mut done = self.advised_to.load(Ordering::Relaxed).max(self.start);
        while done < target {
            match self.advised_to.compare_exchange(done, target, Ordering::Relaxed, Ordering::Relaxed) {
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
