//! Reading side of the private copy: a checked reader over the frozen inode and `copy_exact`, which copies exactly the
//! pinned byte count and refuses a source that holds more.

use super::{COPY_BUFFER, InputBindingError, InputResult, IoPhase, LoadPhase, Read, Write, input_failure, report_io};
#[cfg(not(target_os = "linux"))]
use super::{File, Metadata, MetadataExt, OpenOptions, OpenOptionsExt, SOURCE_FLAGS, Seek, inode, phase_error};

#[cfg(target_os = "macos")]
pub(super) fn checked_reader(own: &OwnedCopy, bytes: u64) -> InputResult<File> {
    let reader = OpenOptions::new()
        .read(true)
        .custom_flags(SOURCE_FLAGS)
        .open(&own.path)
        .map_err(|e| phase_error(IoPhase::OpenReader, e))?;
    let meta = reader.metadata().map_err(|e| phase_error(IoPhase::OpenReader, e))?;
    // Preserve open_regular's exact file/length refusal separately from
    // the existing inode/mode/link checks below.
    if !meta.is_file() || meta.len() != bytes {
        return Err(input_failure(LoadPhase::ReaderLength, InputBindingError::Range));
    }
    if Some(inode(&meta)) != own.file_inode || meta.mode() & 0o7777 != 0o400 || meta.nlink() != 1 {
        return Err(input_failure(LoadPhase::ReaderIdentity, InputBindingError::Metadata));
    }
    Ok(reader)
}

pub(super) fn copy_exact<R: Read, W: Write>(source: &mut R, destination: &mut W, bytes: u64) -> InputResult<()> {
    copy_exact_reporting(source, destination, bytes, report_io)
}

pub(super) fn copy_exact_reporting<R: Read, W: Write, F: FnMut(IoPhase, &std::io::Error)>(
    source: &mut R,
    destination: &mut W,
    bytes: u64,
    mut report: F,
) -> InputResult<()> {
    let mut buffer = copy_buffer()?;
    let mut remaining = bytes;
    while remaining != 0 {
        let count = remaining.min(COPY_BUFFER as u64) as usize;
        source.read_exact(&mut buffer[..count]).map_err(|e| {
            report(IoPhase::CopyRead, &e);
            InputBindingError::Read
        })?;
        destination.write_all(&buffer[..count]).map_err(|e| {
            report(IoPhase::CopyWrite, &e);
            InputBindingError::Read
        })?;
        remaining -= count as u64;
    }
    expect_eof(source, &mut buffer[..1], report)
}

fn copy_buffer() -> InputResult<Vec<u8>> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(COPY_BUFFER)
        .map_err(|_| input_failure(LoadPhase::CopyAllocation, InputBindingError::Allocation))?;
    buffer.resize(COPY_BUFFER, 0);
    Ok(buffer)
}

/// The source holds nothing past the copied bytes.
fn expect_eof<R: Read>(
    source: &mut R,
    probe: &mut [u8],
    mut report: impl FnMut(IoPhase, &std::io::Error),
) -> InputResult<()> {
    if source.read(probe).map_err(|e| {
        report(IoPhase::CopyEof, &e);
        InputBindingError::Read
    })? != 0
    {
        return Err(input_failure(LoadPhase::CopyTrailingBytes, InputBindingError::Range));
    }
    Ok(())
}
