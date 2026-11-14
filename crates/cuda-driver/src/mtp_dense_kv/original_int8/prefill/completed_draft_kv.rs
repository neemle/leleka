//! Accessors of CompletedDraftKv (the finished draft KV of a prefill: snapshots at a position or window, validity
//! against the ring), the native and compressed MTP embedding table layouts, and the original int8 DraftKvPolicy.

use super::{
    CompletedDraftKv, CompressedEmbedding, DeviceBuffer, DraftKvPolicy, EmbeddingKind, Error, MtpInt8OwnerId,
    MtpInt8Snapshot, MtpOriginalInt8, OriginalMtpEmbedding, Rc, Result, Snapshot,
};

impl CompletedDraftKv {
    pub fn validate_current(&self, ring: &MtpOriginalInt8<'_>) -> Result<()> {
        ring.validate_snapshot(&self.snapshot)?;
        if ring.is_failed()
            || ring.generation != self.generation
            || self.snapshot.0.end != self.end
            || self.first_materialized >= self.end
            || ring.current.as_ref().is_none_or(|current| !Rc::ptr_eq(&current.0, &self.snapshot.0))
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    pub fn first_materialized(&self) -> usize {
        self.first_materialized
    }
    pub fn next_position(&self) -> usize {
        self.end
    }
    pub fn owner_id(&self) -> MtpInt8OwnerId {
        self.snapshot.owner_id()
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
    pub fn snapshot_after(&self, position: usize) -> Result<MtpInt8Snapshot> {
        if position < self.first_materialized || position >= self.end {
            return Err(Error::InvalidQwenShape);
        }
        if position + 1 == self.end {
            return Ok(self.snapshot.clone());
        }
        Ok(MtpInt8Snapshot(Rc::new(Snapshot {
            origin: self.snapshot.0.origin.clone(),
            pages: self.snapshot.0.pages.clone(),
            end: position + 1,
            checked: std::cell::Cell::new(self.snapshot.0.checked.get()),
        })))
    }
    /// Use only after checking the true requested window excludes pruned cells.
    pub fn snapshot_for_window(&self, position: usize, window: usize) -> Result<MtpInt8Snapshot> {
        if window == 0
            || position >= self.end
            || position.checked_add(1).ok_or(Error::InvalidSize)?.saturating_sub(window) < self.first_materialized
        {
            return Err(Error::InvalidQwenShape);
        }
        self.snapshot_after(position)
    }
}
/// Per-row units (ten rows make a row of the table) of a native quantization kind.
fn native_block_units(kind: i32) -> Result<usize> {
    const UNITS: [(i32, usize); 15] = [
        (16, 66),
        (17, 74),
        (18, 98),
        (20, 144),
        (21, 110),
        (22, 82),
        (23, 136),
        (29, 56),
        (11, 110),
        (12, 144),
        (13, 176),
        (7, 192),
        (8, 272),
        (42, 72),
        (30, 512),
    ];
    UNITS.iter().find(|(k, _)| *k == kind).map(|(_, units)| *units).ok_or(Error::UnsupportedProjection)
}
/// `(codes, scales, total)` bytes of a compressed embedding table.
fn compressed_bytes(bits: i32, group: usize, vocab: usize, offsets: bool) -> Result<(usize, usize, usize)> {
    let codes = vocab.checked_mul(2560 / (8 / bits as usize)).ok_or(Error::InvalidSize)?;
    let scales = vocab.checked_mul(2560 / group).and_then(|n| n.checked_mul(4)).ok_or(Error::InvalidSize)?;
    let total = codes
        .checked_add(scales.checked_mul(if offsets { 2 } else { 1 }).ok_or(Error::InvalidSize)?)
        .ok_or(Error::InvalidSize)?;
    Ok((codes, scales, total))
}
impl<'a, 'ctx> OriginalMtpEmbedding<'a, 'ctx> {
    pub fn native(table: &'a DeviceBuffer<'ctx>, kind: i32, row_bytes: usize, vocab: usize) -> Result<Self> {
        let per = native_block_units(kind)?;
        if row_bytes != 10 * per
            || vocab == 0
            || vocab > 262144
            || table.bytes != row_bytes.checked_mul(vocab).ok_or(Error::InvalidSize)?
        {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(Self { table, kind: EmbeddingKind::Native { kind, row_bytes, vocab } })
    }
    pub fn compressed(table: &'a DeviceBuffer<'ctx>, layout: CompressedEmbedding) -> Result<Self> {
        let CompressedEmbedding { bits, bias, group, vocab, offsets } = layout;
        if !matches!(bits, 2 | 4 | 8) || group == 0 || !2560usize.is_multiple_of(group) || vocab == 0 || vocab > 262144
        {
            return Err(Error::InvalidProjectionShape);
        }
        let (codes, scales, total) = compressed_bytes(bits, group, vocab, offsets)?;
        if table.bytes != total {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(Self { table, kind: EmbeddingKind::Compressed { bits, bias, group, vocab, codes, scales, offsets } })
    }
    pub(super) fn vocab(&self) -> usize {
        match self.kind {
            EmbeddingKind::Native { vocab, .. } | EmbeddingKind::Compressed { vocab, .. } => vocab,
        }
    }
}
impl DraftKvPolicy {
    pub fn original_int8(theta_scale: f32) -> Self {
        Self {
            disabled: false,
            alternate_f16: false,
            rotated: false,
            q4: false,
            hybrid: false,
            mode: 0,
            theta_scale,
            freq_scale: 1.0,
            corr_low: 0.0,
            corr_high: 0.0,
            ext_factor: 0.0,
            mscale: 1.0,
            rope_table_enabled: false,
            multimodal_positions: false,
        }
    }
}
pub(super) fn fastdiv(d: u32) -> [u32; 3] {
    let l = 32 - (d - 1).leading_zeros();
    [(((1u64 << 32) * ((1u64 << l) - u64::from(d)) / u64::from(d)) + 1) as u32, l, d]
}
pub(super) fn aligned(n: usize) -> Result<usize> {
    n.checked_add(255).map(|n| n & !255).ok_or(Error::InvalidSize)
}
pub(super) fn q8_bytes(rows: usize) -> Result<usize> {
    rows.checked_mul(20 * 144).and_then(|n| n.checked_add(128 * 144)).ok_or(Error::InvalidSize)
}
