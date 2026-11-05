//! Moved out of the parent module by STRA-338: fn for_each_chunk, fn read_into.

#[allow(unused_imports)]
use super::*;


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
