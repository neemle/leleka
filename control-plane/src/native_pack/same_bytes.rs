//! Byte-for-byte comparison of two runs of file data, read in 1 MiB chunks, used to check that a float tensor is
//! identical in the new pack and in its base pack.

use super::{File, Read, Result, Seek, SeekFrom};

/// A byte run of a file: where it starts and how long it is.
pub(super) struct FileRun<'a> {
    pub(super) file: &'a mut File,
    pub(super) offset: u64,
    pub(super) len: u64,
}

pub(super) fn same_bytes(a: FileRun<'_>, b: FileRun<'_>) -> Result<bool> {
    if a.len != b.len {
        return Ok(false);
    }
    let len = a.len;
    let mut left = vec![0u8; 1 << 20];
    let mut right = vec![0u8; 1 << 20];
    let mut done = 0u64;
    while done < len {
        let n = (len - done).min(left.len() as u64) as usize;
        a.file.seek(SeekFrom::Start(a.offset + done))?;
        a.file.read_exact(&mut left[..n])?;
        b.file.seek(SeekFrom::Start(b.offset + done))?;
        b.file.read_exact(&mut right[..n])?;
        if left[..n] != right[..n] {
            return Ok(false);
        }
        done += n as u64;
    }
    Ok(true)
}
