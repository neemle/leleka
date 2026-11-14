//! The device image of a dispatch, the copy back of its compact rows and the per-request counters.

use super::{
    Dispatch, META_BYTES, META_COUNT_OFFSET, META_DST_OFFSET, META_PTR_OFFSET, META_START_OFFSET, META_TOK_OFFSET,
};

/// The device image of a dispatch (`struct RemoteMeta`): group device pointers (`device_slot(slot)`, supplied
/// by the cache), starts, destinations, token indices and the group count. Unused tails are zero.
pub struct RemoteMeta;

impl RemoteMeta {
    pub fn to_bytes(d: &Dispatch, device_slot: &(impl Fn(i32) -> u64 + ?Sized)) -> [u8; META_BYTES] {
        let mut b = [0u8; META_BYTES];
        for (g, grp) in d.groups.iter().enumerate() {
            b[META_PTR_OFFSET + g * 8..][..8].copy_from_slice(&device_slot(grp.slot).to_le_bytes());
        }
        for (i, s) in d.start.iter().enumerate() {
            b[META_START_OFFSET + i * 4..][..4].copy_from_slice(&s.to_le_bytes());
        }
        for (i, v) in d.dst.iter().enumerate() {
            b[META_DST_OFFSET + i * 4..][..4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in d.tok.iter().enumerate() {
            b[META_TOK_OFFSET + i * 4..][..4].copy_from_slice(&v.to_le_bytes());
        }
        b[META_COUNT_OFFSET..][..4].copy_from_slice(&(d.groups.len() as i32).to_le_bytes());
        b
    }
}

/// `RemoteExperts::finish`'s copy: compact row `i` of `h_out` returns to routed row `original_row[i]` of `out`
/// (`row_len` floats each; `H` in the engine).
pub fn scatter(out: &mut [f32], h_out: &[f32], original_row: &[i32], row_len: usize) {
    for (i, &r) in original_row.iter().enumerate() {
        out[r as usize * row_len..][..row_len].copy_from_slice(&h_out[i * row_len..][..row_len]);
    }
}

/// Counters the engine reports per request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    pub computed: u64,
    pub launched_layers: u64,
    pub returned_bytes: u64,
    pub full_row_bytes: u64,
}

impl Totals {
    /// After a `begin` that launched (`groups` non-empty).
    pub fn record(&mut self, d: &Dispatch) {
        self.computed += d.computed;
        if !d.is_empty() {
            self.launched_layers += 1;
            self.returned_bytes += d.returned_bytes();
            self.full_row_bytes += d.full_row_bytes();
        }
    }
}
