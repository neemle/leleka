//! Moved out of the parent module by STRA-338: fn independent_handles, fn reopen_independent, fn reopen_independent, impl KarPleRowReader, fn read_rows_parallel, fn check_archive_state ....

#[allow(unused_imports)]
use super::*;

/// `n` handles on `file` that can serve reads at the same time; the file itself when no more can be had.
pub(super) fn independent_handles(file: &File, n: usize) -> Vec<File> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        match reopen_independent(file) {
            Ok(f) => out.push(f),
            Err(_) => break,
        }
    }
    if out.is_empty() {
        if let Ok(f) = file.try_clone() {
            out.push(f);
        }
    }
    out
}
#[cfg(windows)]
pub(super) fn reopen_independent(file: &File) -> std::io::Result<File> {
    leleka_libc_shim::reopen_file_read(file)
}
#[cfg(not(windows))]
pub(super) fn reopen_independent(file: &File) -> std::io::Result<File> {
    // positional reads of one descriptor do not queue behind each other
    file.try_clone()
}
impl KarPleRowReader {
    /// `max_threads` positional-read threads at most (one per 512 rows).
    pub fn read_rows(&self, rows: &[u64], max_threads: usize) -> Result<Vec<KarPleRowPacket>, KarError> {
        read_rows_parallel(&self.files, &self.parts, self.archive_bytes, self.identity.as_ref(), rows, max_threads, 512, false)
    }
}
#[allow(clippy::too_many_arguments)]
pub(super) fn read_rows_parallel(
    files: &[File],
    parts: &[VerifiedPart],
    archive_bytes: u64,
    identity: Option<&crate::verify_stamp::FileIdentity>,
    rows: &[u64],
    max_threads: usize,
    min_rows_per_thread: usize,
    warm_probe: bool,
) -> Result<Vec<KarPleRowPacket>, KarError> {
    let Some(first) = files.first() else {
        return Err(KarError::Io(std::io::ErrorKind::NotFound.into()));
    };
    if rows.iter().any(|r| *r >= PLE_ROWS) {
        return Err(KarError::Range("KAR PLE row outside table"));
    }
    check_archive_state(first, archive_bytes, identity)?;
    let mut packets = Vec::new();
    packets
        .try_reserve_exact(rows.len())
        .map_err(|_| KarError::Allocation)?;
    packets.resize(
        rows.len(),
        KarPleRowPacket {
            payload: [0; 50],
            partition: 0,
        },
    );
    // positional reads of a file that is not in the page cache are latency-bound: many in flight
    let workers = (rows.len() / min_rows_per_thread.max(1)).clamp(1, max_threads.max(1));
    if warm_probe && workers > 1 {
        use std::sync::atomic::Ordering;
        if COLD_SKIP.load(Ordering::Relaxed) > 0 {
            COLD_SKIP.fetch_sub(1, Ordering::Relaxed);
        } else {
            let started = std::time::Instant::now();
            read_rows_chunk(first, parts, &rows[..1], &mut packets[..1])?;
            if started.elapsed().as_nanos() <= WARM_ROW_NS {
                read_rows_chunk(first, parts, &rows[1..], &mut packets[1..])?;
                return Ok(packets);
            }
            COLD_SKIP.store(COLD_SKIP_CALLS, Ordering::Relaxed);
        }
    }
    if workers == 1 {
        read_rows_chunk(first, parts, rows, &mut packets)?;
    } else {
        let per = rows.len().div_ceil(workers);
        let results: Vec<Result<(), KarError>> = std::thread::scope(|scope| {
            let handles: Vec<_> = rows
                .chunks(per)
                .zip(packets.chunks_mut(per))
                .enumerate()
                .map(|(i, (rows, out))| {
                    let file = &files[i % files.len()];
                    scope.spawn(move || read_rows_chunk(file, parts, rows, out))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or(Err(KarError::Format("KAR PLE reader thread panicked")))
                })
                .collect()
        });
        for r in results {
            r?;
        }
    }
    Ok(packets)
}
/// The per-read guard of the archive: the pinned length, and for an ordinary file the state it had when it was verified. One `fstat` (the
/// length check always did one); a different size, modification time or change time (any write, `touch`, `chmod`, rename or hard link made
/// after verification) is refused rather than served.
pub(super) fn check_archive_state(
    file: &File,
    archive_bytes: u64,
    identity: Option<&crate::verify_stamp::FileIdentity>,
) -> Result<(), KarError> {
    let meta = file.metadata().map_err(KarError::Io)?;
    if meta.len() != archive_bytes {
        return Err(KarError::Integrity("KAR archive length changed"));
    }
    if let Some(expected) = identity
        && crate::verify_stamp::FileIdentity::of(&meta).as_ref() != Some(expected)
    {
        return Err(KarError::Integrity("KAR archive file changed since it was verified"));
    }
    Ok(())
}

/// `LELEKA_KAR_IDENTITY_RECHECK=off` (or `0`) turns the per-read comparison with the verified file state off (a file system that does not
/// keep `ctime` stable, for example). Read once; the default is on.
pub(super) fn identity_recheck_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("LELEKA_KAR_IDENTITY_RECHECK").as_deref().map(str::trim),
            Ok("off" | "0" | "no" | "false")
        )
    })
}

pub(super) fn read_rows_chunk(
    file: &File,
    parts: &[VerifiedPart],
    rows: &[u64],
    out: &mut [KarPleRowPacket],
) -> Result<(), KarError> {
    for (row, packet) in rows.iter().zip(out) {
        let index = parts
            .partition_point(|p| p.row_base <= *row)
            .checked_sub(1)
            .ok_or(KarError::Range("KAR PLE partition range"))?;
        let p = &parts[index];
        let local = row - p.row_base;
        if local >= p.row_count {
            return Err(KarError::Range("KAR PLE local row range"));
        }
        let scale = p
            .scales
            .checked_add(
                local
                    .checked_mul(10)
                    .ok_or(KarError::Range("KAR PLE scale overflow"))?,
            )
            .ok_or(KarError::Range("KAR PLE scale overflow"))?;
        read_at(file, scale, &mut packet.payload[..10])?;
        for plane in 0..2usize {
            let at = p
                .planes
                .checked_add(
                    (plane as u64)
                        .checked_mul(p.stride)
                        .ok_or(KarError::Range("KAR PLE plane overflow"))?,
                )
                .and_then(|at| local.checked_mul(20).and_then(|n| at.checked_add(n)))
                .ok_or(KarError::Range("KAR PLE plane overflow"))?;
            read_at(file, at, &mut packet.payload[10 + plane * 20..30 + plane * 20])?;
        }
        if packet.payload[..10]
            .as_chunks::<2>()
            .0
            .iter()
            .any(|b| u16::from_le_bytes(*b) & 0x7c00 == 0x7c00)
        {
            return Err(KarError::Profile("KAR PLE nonfinite scale"));
        }
        packet.partition =
            u16::try_from(index).map_err(|_| KarError::Range("KAR PLE partition index"))?;
    }
    Ok(())
}
#[cfg(unix)]
pub(super) fn read_at(file: &File, offset: u64, buffer: &mut [u8]) -> Result<(), KarError> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buffer, offset).map_err(KarError::Io)
}
#[cfg(not(unix))]
pub(super) fn read_at(file: &File, offset: u64, buffer: &mut [u8]) -> Result<(), KarError> {
    use std::os::windows::fs::FileExt;
    let mut done = 0;
    while done < buffer.len() {
        let n = file
            .seek_read(&mut buffer[done..], offset + done as u64)
            .map_err(KarError::Io)?;
        if n == 0 {
            return Err(KarError::Io(std::io::ErrorKind::UnexpectedEof.into()));
        }
        done += n;
    }
    Ok(())
}
