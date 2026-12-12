//! Host-memory charge of a prefill chunk of `tokens` rows ending at `end`: rolling state, attention and column
//! temporaries, row metadata and the MTP half-window readback. Refused above the caller's row limit or beyond the
//! served cells. Every width comes from the dims the model was bound under.

use super::{Error, Rc, Result};
use leleka_cuda_driver::Dims;

/// Bytes of one linear layer's recurrent matrix and its convolution history (three rows), as F32 values.
fn gdn_layer_values(dims: Dims) -> usize {
    dims.value_heads * dims.state_size * dims.state_size + 3 * dims.conv_channels()
}

/// Bytes of one rolling state: every linear layer's recurrent state and convolution history, and nine residual rows.
pub(super) fn rolling_state_bytes(dims: Dims) -> usize {
    dims.gdn_layers() * gdn_layer_values(dims) * 4 + 9 * dims.hc_width() * 4
}

/// Bytes of the pointer vectors one position of the sparse attention layers retains.
pub(super) fn attention_pointer_bytes(dims: Dims) -> usize {
    dims.qsa_layers() * 2 * std::mem::size_of::<Rc<()>>()
}

/// Detached GR host rows plus conservative simultaneous Q6 output/readback/copy and input packing admission, per row.
fn attention_row_bytes(dims: Dims) -> usize {
    let (n, hc) = (dims.n, dims.hc_width());
    let projections = 2 * dims.heads * dims.head_dim + 2 * dims.kv_heads * dims.head_dim;
    (hc + n + 4 + 3 * projections + n) * 4 + 2048
}

/// Column temporaries, per row.
fn column_row_bytes(dims: Dims) -> usize {
    let (n, hc) = (dims.n, dims.hc_width());
    hc * 4 * 3 + 16 * n * 4 + 8192 + (hc + n + 4) * 4 + dims.experts_used * dims.ff * 4 * 3
}

/// Key/value cells the selected-attention step copies, per row and sparse layer.
fn selection_row_bytes(dims: Dims) -> usize {
    2 * dims.index_top_k * 2 + dims.kv_heads * dims.head_dim
}

pub(super) fn host_charge_bounded(
    dims: Dims,
    tokens: usize,
    end: u64,
    (limit, serving_cells): (usize, u64),
) -> Result<usize> {
    if !(1..=limit).contains(&tokens) || end > serving_cells {
        return Err(Error::InvalidDimension);
    }
    let attention = tokens.checked_mul(attention_row_bytes(dims)).ok_or(Error::Overflow)?;
    let columns = tokens.checked_mul(column_row_bytes(dims)).ok_or(Error::Overflow)?;
    let metadata = usize::try_from(end)
        .map_err(|_| Error::Overflow)?
        .checked_mul(attention_pointer_bytes(dims))
        .ok_or(Error::Overflow)?;
    rolling_state_bytes(dims)
        .checked_add(2 * gdn_layer_values(dims) * 4)
        .and_then(|v| v.checked_add(dims.hc_width() * 4))
        // Maximum MTP key/value half-window readback plus bounded scalar
        // stage host temporaries, privately forked KV vector and warm rows.
        .and_then(|v| v.checked_add(98 * 1024 * 1024))
        .ok_or(Error::Overflow)?
        .checked_add(columns)
        .and_then(|v| v.checked_add(attention))
        .and_then(|v| v.checked_add(metadata))
        .and_then(|v| v.checked_add(dims.qsa_layers() * tokens * selection_row_bytes(dims)))
        .ok_or(Error::Overflow)
}

#[cfg(test)]
mod tests {
    use super::{Error, host_charge_bounded, rolling_state_bytes};
    use leleka_cuda_driver::{FLASH_NEXT, QWEN4_35B};

    #[test]
    fn flash_next_charges_are_those_of_the_literal_formula() {
        let flash = FLASH_NEXT.geometry.dims();
        assert_eq!(rolling_state_bytes(flash), 36 * (786_432 + 30_720) * 4 + 9 * 10_240 * 4);
        let charge = |tokens: usize, end: u64, limit: usize| host_charge_bounded(flash, tokens, end, (limit, 262_144));
        assert_eq!(charge(1, 1, 64), Ok(228_127_968));
        assert_eq!(charge(64, 64, 64), Ok(275_429_376));
        assert_eq!(charge(256, 190_000, 256), Ok(456_016_896));
        assert_eq!(charge(4, 4, 256), Ok(230_380_416));
        assert_eq!(charge(0, 0, 64), Err(Error::InvalidDimension));
        assert_eq!(charge(65, 65, 64), Err(Error::InvalidDimension));
        assert_eq!(charge(1, 262_145, 64), Err(Error::InvalidDimension));
    }

    #[test]
    fn qwen4_charges_follow_its_30_linear_and_10_sparse_layers() {
        let q4 = QWEN4_35B.geometry.dims();
        // 30 x (32 value heads x 128 x 128 + 3 x 8192 channels) values and nine residual rows of 8192.
        assert_eq!(rolling_state_bytes(q4), 30 * (524_288 + 24_576) * 4 + 9 * 8192 * 4);
        let flash = FLASH_NEXT.geometry.dims();
        for (tokens, end) in [(1, 1), (64, 64), (256, 190_000)] {
            let q = host_charge_bounded(q4, tokens, end, (256, 262_144)).unwrap();
            let f = host_charge_bounded(flash, tokens, end, (256, 262_144)).unwrap();
            assert!(q < f, "{tokens} rows ending at {end}: {q} >= {f}");
        }
        assert_eq!(host_charge_bounded(q4, 1, 1, (64, 262_144)), Ok(173_919_424));
    }
}
