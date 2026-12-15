//! Snapshot bookkeeping of the original MTP int8 KV: owner identity, the copy-on-write Pages list shared by
//! snapshots, snapshot size and position accessors, the completed replay rows, and the snapshot memo switch.

use super::{
    CompletedMtpAttention, CompletedMtpKvReplay, Context, DeviceBuffer, Error, MtpInt8OwnerId, MtpInt8Snapshot,
    MtpOriginalMixed, MtpOriginalQuery, MtpOriginalRingResources, Origin, PAGES_PER_CHUNK, Page, Pages, PhysicalRing,
    Rc, Result, Snapshot, checked, rows_range,
};

impl MtpInt8OwnerId {
    pub fn same_owner(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}
/// `LELEKA_MTP_SNAPSHOT_MEMO=off`: scan every page of a snapshot on each `validate_snapshot` (the earlier behaviour;
/// the A/B control).
pub(super) fn snapshot_memo() -> bool {
    crate::settings::MTP_SNAPSHOT_MEMO.get()
}
impl Pages {
    pub(super) fn empty() -> Self {
        Self { chunks: Rc::new(Vec::new()), len: 0 }
    }
    pub(super) fn from_vec(pages: Vec<Rc<Page>>) -> Self {
        let len = pages.len();
        let chunks = pages.chunks(PAGES_PER_CHUNK).map(|c| Rc::new(c.to_vec())).collect();
        Self { chunks: Rc::new(chunks), len }
    }
    /// The first `keep` pages of `self` (`keep <= len`), then `tail`. Whole chunks inside `keep` are shared, not
    /// copied.
    pub(super) fn with_tail(&self, keep: usize, tail: Vec<Rc<Page>>) -> Self {
        let keep = keep.min(self.len);
        let whole = keep / PAGES_PER_CHUNK;
        let mut chunks: Vec<Rc<Vec<Rc<Page>>>> = Vec::with_capacity(whole + 1 + tail.len() / PAGES_PER_CHUNK);
        chunks.extend(self.chunks[..whole].iter().cloned());
        let mut open: Vec<Rc<Page>> = Vec::with_capacity(PAGES_PER_CHUNK);
        if !keep.is_multiple_of(PAGES_PER_CHUNK) {
            open.extend(self.chunks[whole][..keep % PAGES_PER_CHUNK].iter().cloned());
        }
        let len = keep + tail.len();
        for page in tail {
            open.push(page);
            if open.len() == PAGES_PER_CHUNK {
                chunks.push(Rc::new(std::mem::replace(&mut open, Vec::with_capacity(PAGES_PER_CHUNK))));
            }
        }
        if !open.is_empty() {
            chunks.push(Rc::new(open));
        }
        Self { chunks: Rc::new(chunks), len }
    }
    pub(super) fn len(&self) -> usize {
        self.len
    }
    pub(super) fn get(&self, p: usize) -> Option<&Rc<Page>> {
        if p >= self.len {
            return None;
        }
        self.chunks.get(p / PAGES_PER_CHUNK)?.get(p % PAGES_PER_CHUNK)
    }
    pub(super) fn iter(&self) -> impl Iterator<Item = &Rc<Page>> {
        self.chunks.iter().flat_map(|c| c.iter())
    }
}
impl MtpInt8Snapshot {
    pub fn owner_id(&self) -> MtpInt8OwnerId {
        MtpInt8OwnerId(self.0.origin.clone())
    }
    pub fn next_position(&self) -> usize {
        self.0.end
    }
    pub fn encoded_bytes(&self) -> usize {
        self.0.pages.len() * 4224
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Snapshot>()
            + std::mem::size_of::<Origin>()
            + 8 * std::mem::size_of::<usize>()
            + self.0.pages.len()
                * (std::mem::size_of::<Rc<Page>>() + std::mem::size_of::<Page>() + 2 * std::mem::size_of::<usize>())
    }
}
impl<'loan, 'buffers> MtpOriginalMixed<'loan, 'buffers> {
    pub(crate) fn from_completed_gr(
        c: &Context<'_>,
        mixed: &'loan DeviceBuffer<'buffers>,
        first: usize,
        rows: usize,
    ) -> Result<Self> {
        rows_range(first, rows, 8)?;
        checked(c, mixed, rows * c.serving().draft_shape().n * 4)?;
        Ok(Self { mixed, first, rows })
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn first_position(&self) -> usize {
        self.first
    }
}
impl<'loan, 'buffers> MtpOriginalQuery<'loan, 'buffers> {
    pub(crate) fn from_completed_native(c: &Context<'_>, query: &'loan DeviceBuffer<'buffers>) -> Result<Self> {
        checked(c, query, c.serving().draft_shape().attention_width() * 4)?;
        Ok(Self { query })
    }
}
impl CompletedMtpKvReplay<'_, '_, '_, '_> {
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn final_snapshot(&self) -> &MtpInt8Snapshot {
        &self.snapshot
    }
    /// End can only be derived from a real row of this completed append.
    pub fn snapshot_after(&self, row: usize) -> Result<MtpInt8Snapshot> {
        self.owner.validate()?;
        if row >= self.rows {
            return Err(Error::InvalidQwenShape);
        }
        Ok(MtpInt8Snapshot(Rc::new(Snapshot {
            origin: self.snapshot.0.origin.clone(),
            pages: self.snapshot.0.pages.clone(),
            end: self.first + row + 1,
            checked: std::cell::Cell::new(self.snapshot.0.checked.get()),
        })))
    }
    pub fn into_final_snapshot(self) -> MtpInt8Snapshot {
        self.snapshot
    }
}
impl CompletedMtpAttention<'_, '_, '_> {
    pub fn with_output<R>(&self, f: impl FnOnce(&DeviceBuffer<'_>) -> Result<R>) -> Result<R> {
        self.owner.validate()?;
        f(self.owner.buffer(11)?)
    }
    pub fn into_values(self) -> Result<Box<[f32]>> {
        self.owner.validate()?;
        let width = self.owner.context.serving().draft_shape().attention_width();
        let bytes = self.owner.buffer(11)?.copy_to_owned(width * 4)?;
        let mut out = Vec::new();
        out.try_reserve_exact(width).map_err(|_| Error::HostAllocation)?;
        for x in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes(x.try_into().map_err(|_| Error::InvalidSize)?));
        }
        Ok(out.into_boxed_slice())
    }
}
impl Clone for MtpOriginalRingResources<'_> {
    fn clone(&self) -> Self {
        Self { physical: Rc::clone(&self.physical) }
    }
}
impl MtpOriginalRingResources<'_> {
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.physical.validate_context(c)
    }
    pub fn owner_id(&self) -> MtpInt8OwnerId {
        MtpInt8OwnerId(self.physical.origin.clone())
    }
    pub fn allocated_bytes(&self) -> usize {
        self.physical.buffers.iter().flatten().map(|b| b.bytes).sum::<usize>()
            + self.physical.selected.as_ref().map_or(0, |s| s.unique_bytes())
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<PhysicalRing<'_>>() + 2 * std::mem::size_of::<usize>() + std::mem::size_of::<Self>()
    }
}
