//! Layout and identity helpers of QSA prompt K/V: run offsets and sizes of the mapped pools, the validated K/V inputs,
//! snapshot and owner-id accessors, the device Pools owner, size admission and the Context constructors.

use super::{
    CompletedQsaKvAppend, Context, DeviceBuffer, Error, Origin, Page, Pools, QSA_PROMPT_HOST_PAGE_BYTES, QsaKvInputs,
    QsaKvOwnerId, QsaKvSnapshot, QsaPromptKv, QsaPromptStage, RESERVE, Rc, Result, Snapshot, combine,
};
use leleka_context::geometry::QsaGeometry;

/// Run offsets inside the mapped allocation for the serving context of `geometry`.
pub(super) fn offsets(geometry: QsaGeometry) -> Result<[usize; 4]> {
    geometry.stage_offsets().map_err(|_| Error::InvalidSize)
}
/// Run lengths of the full staging pool for the serving context of `geometry`.
pub(super) fn stage_runs(geometry: QsaGeometry) -> Result<[usize; 4]> {
    geometry.stage_runs().map_err(|_| Error::InvalidSize)
}
/// The four resident runs of `slots` resident pages (`[16777216, 16777216, 524288, 524288]` at 8192).
pub(super) fn resident_runs(slots: usize) -> Result<[usize; 4]> {
    leleka_context::geometry::resident_runs(slots).map_err(|_| Error::InvalidSize)
}
impl<'loan, 'buffers> QsaKvInputs<'loan, 'buffers> {
    pub fn new(keys: &'loan DeviceBuffer<'buffers>, values: &'loan DeviceBuffer<'buffers>, t: usize) -> Result<Self> {
        if !(1..=8192).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        checked(keys.context, keys, t * 512 * 4)?;
        checked(keys.context, values, t * 512 * 4)?;
        Ok(Self { keys, values, t })
    }
}
impl QsaKvOwnerId {
    pub fn same_owner(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}
impl QsaKvSnapshot {
    pub fn owner_id(&self) -> QsaKvOwnerId {
        QsaKvOwnerId(self.0.origin.clone())
    }
    pub fn next_position(&self) -> usize {
        self.0.end
    }
    pub fn encoded_bytes(&self) -> usize {
        self.0.pages.len() * QSA_PROMPT_HOST_PAGE_BYTES
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Snapshot>()
            + std::mem::size_of::<Origin>()
            + 4 * std::mem::size_of::<usize>()
            + std::mem::size_of::<Box<[Rc<Page>]>>()
            + 2 * std::mem::size_of::<usize>()
            + self.0.pages.len()
                * (std::mem::size_of::<Rc<Page>>() + std::mem::size_of::<Page>() + 2 * std::mem::size_of::<usize>())
    }
    /// Diagnostic comparison of actual encoded logical cells. Completed batch
    /// snapshots may retain future backing; it is excluded from causal equality.
    pub fn logical_payload_eq(&self, other: &Self) -> bool {
        if self.0.end != other.0.end {
            return false;
        }
        let pages = self.0.end.div_ceil(4);
        if self.0.pages.len() < pages || other.0.pages.len() < pages {
            return false;
        }
        for page in 0..pages {
            let cells = (self.0.end - page * 4).min(4);
            if !page_payload_eq(&self.0.pages[page], &other.0.pages[page], cells) {
                return false;
            }
        }
        true
    }
}
/// The first `cells` cells of every run of the two pages are present and equal.
fn page_payload_eq(a: &Page, b: &Page, cells: usize) -> bool {
    (0..4).all(|run| {
        let bytes = cells * if run < 2 { 512 } else { 16 };
        a.bytes[run].len() >= bytes && b.bytes[run].len() >= bytes && a.bytes[run][..bytes] == b.bytes[run][..bytes]
    })
}
impl CompletedQsaKvAppend {
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn snapshot_after(&self, row: usize) -> Result<QsaKvSnapshot> {
        if row >= self.rows {
            return Err(Error::InvalidQwenShape);
        }
        let end = self.first + row + 1;
        Ok(QsaKvSnapshot(Rc::new(Snapshot {
            origin: self.final_snapshot.0.origin.clone(),
            pages: self.final_snapshot.0.pages.clone(),
            end,
        })))
    }
    /// Borrow the genuine final completion without changing its current snapshot identity.
    pub fn final_snapshot(&self) -> &QsaKvSnapshot {
        &self.final_snapshot
    }
    pub fn into_final_snapshot(self) -> QsaKvSnapshot {
        self.final_snapshot
    }
}
impl<'ctx> Pools<'ctx> {
    pub(super) fn empty() -> Self {
        Self { buffers: [None, None, None, None], table: None }
    }
    pub(super) fn allocate(&mut self, c: &'ctx Context<'ctx>, sizes: [usize; 4]) -> Result<()> {
        for (i, n) in sizes.into_iter().enumerate() {
            self.buffers[i] = Some(c.allocate(n)?);
        }
        self.table = Some(c.allocate(c.serving_geometry().page_table_bytes())?);
        Ok(())
    }
    pub(super) fn addresses(&self) -> Result<[u64; 4]> {
        let mut a = [0; 4];
        for (i, b) in self.buffers.iter().enumerate() {
            a[i] = b.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?.qwen_address();
        }
        Ok(a)
    }
    pub(super) fn table(&self) -> Result<u64> {
        Ok(self.table.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?.qwen_address())
    }
    pub(super) fn validate(&self, c: &Context<'_>, sizes: [usize; 4]) -> Result<()> {
        for (b, n) in self.buffers.iter().zip(sizes) {
            checked(c, b.as_ref().ok_or(Error::ContextPoisoned)?, n)?;
        }
        checked(c, self.table.as_ref().ok_or(Error::ContextPoisoned)?, c.serving_geometry().page_table_bytes())?;
        Ok(())
    }
    pub(super) fn close(&mut self) -> Result<()> {
        let mut r = Ok(());
        for b in &mut self.buffers {
            if let Some(b) = b.take() {
                r = combine(r, b.release());
            }
        }
        if let Some(b) = self.table.take() {
            r = combine(r, b.release());
        }
        r
    }
    pub(super) fn bytes(&self) -> usize {
        self.buffers.iter().flatten().map(DeviceBuffer::len).sum::<usize>()
            + self.table.as_ref().map_or(0, DeviceBuffer::len)
    }
}
pub(crate) fn checked(c: &Context<'_>, b: &DeviceBuffer<'_>, n: usize) -> Result<u64> {
    if c.is_poisoned() {
        return Err(Error::ContextPoisoned);
    }
    if !std::ptr::eq(c, b.context) {
        return Err(Error::ContextMismatch);
    }
    if b.bytes != n {
        return Err(Error::ShapeMismatch { expected: n, actual: b.bytes });
    }
    let h = b.handle.ok_or(Error::ContextPoisoned)?;
    h.validate_projection_extent(n, 4)?;
    Ok(h.qwen_address())
}
pub(super) fn admit(c: &Context<'_>, n: usize) -> Result<()> {
    if c.is_poisoned() {
        return Err(Error::ContextPoisoned);
    }
    let n = n.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
    if c.allocated_bytes().checked_add(n).is_none_or(|x| x > c.budget) || c.memory_info()?.0 < n {
        return Err(Error::BudgetExceeded);
    }
    Ok(())
}
pub(super) fn bytes_i32(xs: impl Iterator<Item = i32>) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(xs.size_hint().0.saturating_mul(4)).map_err(|_| Error::HostAllocation)?;
    for x in xs {
        v.extend_from_slice(&x.to_le_bytes());
    }
    Ok(v)
}
impl Context<'_> {
    pub fn qsa_prompt_kv(&self) -> Result<QsaPromptKv<'_>> {
        QsaPromptKv::new(self)
    }
    pub fn qsa_prompt_stage(&self) -> Result<QsaPromptStage<'_>> {
        QsaPromptStage::new(self)
    }
}
