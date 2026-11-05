//! Moved out of the parent module by STRA-338: fn same_bytes.

#[allow(unused_imports)]
use super::*;

pub(super) fn same_bytes(
    a: &mut File,
    a_at: u64,
    b: &mut File,
    b_at: u64,
    a_len: u64,
    b_len: u64,
) -> Result<bool> {
    if a_len != b_len {
        return Ok(false);
    }
    let mut left = vec![0u8; 1 << 20];
    let mut right = vec![0u8; 1 << 20];
    let mut done = 0u64;
    while done < a_len {
        let n = (a_len - done).min(left.len() as u64) as usize;
        a.seek(SeekFrom::Start(a_at + done))?;
        a.read_exact(&mut left[..n])?;
        b.seek(SeekFrom::Start(b_at + done))?;
        b.read_exact(&mut right[..n])?;
        if left[..n] != right[..n] {
            return Ok(false);
        }
        done += n as u64;
    }
    Ok(true)
}
