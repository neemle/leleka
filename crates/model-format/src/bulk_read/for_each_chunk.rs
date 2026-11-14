//! Public entry points of the cold bulk read: for_each_chunk (reader threads over aligned blocks, first error stops
//! all, sink gets each block) and read_into (fills a buffer); also strategy opening and the shared reader state.

use super::{
    ALIGN, Aligned, AtomicU64, File, Instant, Mutex, Plan, Report, Shared, Strategy, evict, io, open_direct, read_full,
    thread,
};

/// Read `file[start .. start + len]` in blocks on several threads and hand each block to `sink(absolute_offset,
/// bytes)`.
/// Blocks arrive in no particular order, from different threads; each covers a distinct range of at most `plan.chunk`
/// bytes. The first error stops the others and is returned.
pub fn for_each_chunk<F>(file: &File, start: u64, len: u64, plan: Plan, sink: F) -> io::Result<Report>
where
    F: Fn(u64, &[u8]) -> io::Result<()> + Sync,
{
    // Measurement timer, not decision logic (instant-now exception in architecture.json).
    let began = Instant::now();
    let file_len = span_file_len(file, start, len)?;
    let chunk = (plan.chunk.max(ALIGN) / ALIGN * ALIGN) as u64;
    let (strategy, direct) = open_strategy(file, plan.strategy);
    if len == 0 {
        return Ok(Report { strategy, bytes: 0, elapsed: began.elapsed() });
    }
    // The block that reaches the file's last bytes may be shorter than its aligned length: `read_full` stops at the
    // end.
    let threads = plan.threads.clamp(1, len.div_ceil(chunk) as usize);
    let mut buffers = aligned_buffers(threads, chunk as usize + 2 * ALIGN)?;
    let mut shared = Shared::new(file, (strategy, direct), (start, len, file_len, chunk), plan.ahead, &sink);
    shared.begin(start)?;
    let used = shared.strategy;
    run_readers(&shared, &mut buffers);
    if let Some(error) = shared.failure.into_inner().ok().flatten() {
        return Err(error);
    }
    if used != Strategy::Direct {
        evict(file, start, len);
    }
    Ok(Report { strategy: used, bytes: len, elapsed: began.elapsed() })
}

/// The length of the file, once the span `[start, start + len)` is known to lie inside it.
fn span_file_len(file: &File, start: u64, len: u64) -> io::Result<u64> {
    let file_len = file.metadata()?.len();
    if start.checked_add(len).is_none_or(|end| end > file_len) {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the span is beyond the end of the file"));
    }
    Ok(file_len)
}

/// One reader thread per buffer, until the span is read or a read fails.
fn run_readers<F: Fn(u64, &[u8]) -> io::Result<()> + Sync>(shared: &Shared<'_, F>, buffers: &mut [Aligned]) {
    thread::scope(|scope| {
        for buffer in buffers.iter_mut() {
            scope.spawn(move || shared.worker(buffer));
        }
    });
}

/// The strategy that will run and, for `Direct`, the handle it reads through (`Advise` where `O_DIRECT` is refused).
fn open_strategy(file: &File, strategy: Strategy) -> (Strategy, Option<File>) {
    if strategy != Strategy::Direct {
        return (strategy, None);
    }
    match open_direct(file) {
        Ok(handle) => (Strategy::Direct, Some(handle)),
        Err(_) => (Strategy::Advise, None),
    }
}

fn aligned_buffers(count: usize, len: usize) -> io::Result<Vec<Aligned>> {
    let mut buffers = Vec::with_capacity(count);
    for _ in 0..count {
        buffers.push(Aligned::new(len)?);
    }
    Ok(buffers)
}

impl<'a, F: Fn(u64, &[u8]) -> io::Result<()> + Sync> Shared<'a, F> {
    /// The shared state of a read of `span = (start, len, file_len, chunk)` with the strategy that was opened.
    fn new(
        file: &'a File,
        (strategy, direct): (Strategy, Option<File>),
        (start, len, file_len, chunk): (u64, u64, u64, u64),
        ahead: u64,
        sink: &'a F,
    ) -> Self {
        Shared {
            file,
            direct,
            strategy,
            start,
            len,
            file_len,
            chunk,
            ahead,
            next: AtomicU64::new(0),
            advised_to: AtomicU64::new(start),
            failure: Mutex::new(None),
            sink,
        }
    }

    /// Before the readers start: the first `WILLNEED` window, and the probe of a direct handle.
    fn begin(&mut self, start: u64) -> io::Result<()> {
        if self.strategy == Strategy::Advise {
            // The first window before any reader asks.
            self.keep_ahead(start);
        }
        // A direct handle that the file system accepted at open but refuses at read (EINVAL): retry the first block
        // once with the buffered strategy instead of failing the whole load.
        if let (Some(direct), Strategy::Direct) = (&self.direct, self.strategy) {
            let mut probe = Aligned::new(ALIGN)?;
            let aligned = start - start % ALIGN as u64;
            if read_full(direct, probe.bytes(), aligned).is_err() {
                self.direct = None;
                self.strategy = Strategy::Advise;
                self.keep_ahead(start);
            }
        }
        Ok(())
    }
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
            return Err(io::Error::other("block length differs from the destination piece"));
        }
        piece.copy_from_slice(bytes);
        Ok(())
    })
}
