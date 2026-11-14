//! Host-memory charge of a prefill chunk of `tokens` rows ending at `end`: rolling state, attention and column
//! temporaries, row metadata and the MTP half-window readback. Refused above the caller's row limit or beyond the
//! served cells.

use super::{Error, Rc, Result};

pub(super) fn host_charge_bounded(tokens: usize, end: u64, limit: usize) -> Result<usize> {
    if !(1..=limit).contains(&tokens) || end > crate::qwen_forward::contract::serving_cells() {
        return Err(Error::InvalidDimension);
    }
    let rolling: usize = 36 * (786432 + 30720) * 4 + 9 * 10240 * 4;
    // Actual detached GR host rows plus conservative simultaneous Q6
    // output/readback/copy and input packing admission, separate from FFN.
    let attention =
        tokens.checked_mul((10240 + 2560 + 4 + 3 * (12288 + 512 + 512) + 2560) * 4 + 2048).ok_or(Error::Overflow)?;
    let columns = tokens
        .checked_mul((10240 * 4 * 3) + 16 * 2560 * 4 + 8192 + (10240 + 2560 + 4) * 4 + 10 * 640 * 4 * 3)
        .ok_or(Error::Overflow)?;
    let metadata = usize::try_from(end)
        .map_err(|_| Error::Overflow)?
        .checked_mul(12 * 2 * std::mem::size_of::<Rc<()>>())
        .ok_or(Error::Overflow)?;
    rolling
        .checked_add(2 * (786432 + 30720) * 4)
        .and_then(|v| v.checked_add(10240 * 4))
        // Maximum MTP key/value half-window readback plus bounded scalar
        // stage host temporaries, privately forked KV vector and warm rows.
        .and_then(|v| v.checked_add(98 * 1024 * 1024))
        .ok_or(Error::Overflow)?
        .checked_add(columns)
        .and_then(|v| v.checked_add(attention))
        .and_then(|v| v.checked_add(metadata))
        .and_then(|v| v.checked_add(12 * tokens * (2 * 2048 * 2 + 512)))
        .ok_or(Error::Overflow)
}
