//! Moved out of the parent module by STRA-338: impl OriginalVerifyQsaJournal.

#[allow(unused_imports)]
use super::*;

type Indices<'ctx> = [OriginalQsaResidentIndex<'ctx>; 12];
/// The window the bank staged (and its keep count) must be the window armed in `live`.
pub(super) fn check_armed_window(
    live: &Live,
    (generation, position, rows): (u64, usize, usize),
    keep: usize,
) -> Result<()> {
    if !live.armed
        || live.generation != generation
        || live.position != position
        || live.rows != rows
        || keep == 0
        || keep > rows
    {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}
/// The tail, `dead`, pooled-key and block-position addresses of an index image.
pub(super) fn image_addresses(i: &OriginalQsaResidentIndex<'_>) -> Result<[u64; 4]> {
    let tail = i.h(1, 0, 1536)?.qwen_address();
    let dead = i.h(2, 0, 512)?.qwen_address();
    let pooled = i.h(0, 0, i.image[0].as_ref().ok_or(Error::ContextPoisoned)?.len())?.qwen_address();
    let block_pos = i.h(3, 0, 4)?.qwen_address();
    Ok([tail, dead, pooled, block_pos])
}
/// A buffer must not overlap any buffer of an index image.
fn image_clear(buffer: &DeviceBuffer<'_>, index: &OriginalQsaResidentIndex<'_>) -> Result<()> {
    for b in index.image.iter().flatten() {
        if overlaps(buffer, b)? {
            return Err(Error::OutputAliasesInput);
        }
    }
    Ok(())
}
/// Every norm weight is a whole buffer that overlaps no index image.
fn check_gamma<'ctx>(
    context: &'ctx Context<'ctx>,
    gamma: &[&DeviceBuffer<'ctx>; 12],
    indices: &Indices<'ctx>,
) -> Result<()> {
    for g in gamma.iter().copied() {
        whole(context, g, 512)?;
        for i in indices {
            image_clear(g, i)?;
        }
    }
    Ok(())
}
/// The retained RoPE tables must not overlap any index image.
fn check_rope_clear(rope: &OriginalVerifyRope<'_, '_>, indices: &Indices<'_>) -> Result<()> {
    for b in indices.iter().flat_map(|i| i.image.iter().flatten()) {
        if let Some(p) = rope.positions {
            if overlaps(p, b)? {
                return Err(Error::OutputAliasesInput);
            }
        }
        if let Some((cos, sin, _)) = rope.angles {
            if overlaps(cos, b)? || overlaps(sin, b)? {
                return Err(Error::OutputAliasesInput);
            }
        }
    }
    Ok(())
}
/// Every index and journal belongs to `context`, is idle and stands at `end`.
fn check_aligned<'ctx>(
    context: &'ctx Context<'ctx>,
    indices: &Indices<'ctx>,
    mapped: &[OriginalQsaMappedJournal<'ctx>; 12],
    end: usize,
) -> Result<()> {
    for (i, m) in indices.iter().zip(mapped.iter()) {
        i.validate_context(context)?;
        m.validate_context(context)?;
        if i.in_flight || i.unpublished || i.end != end || m.next_position() != end {
            return Err(Error::InvalidQwenShape);
        }
    }
    Ok(())
}
impl<'a, 'ctx> OriginalVerifyQsaJournal<'a, 'ctx> {
    pub fn new(
        context: &'ctx Context<'ctx>,
        indices: [OriginalQsaResidentIndex<'ctx>; 12],
        mapped: [OriginalQsaMappedJournal<'ctx>; 12],
        gamma: [&'a DeviceBuffer<'ctx>; 12],
        rope: OriginalVerifyRope<'a, 'ctx>,
    ) -> Result<Rc<Self>> {
        let end = indices[0].next_position();
        check_aligned(context, &indices, &mapped, end)?;
        check_gamma(context, &gamma, &indices)?;
        rope.validate(context, crate::serving_context::geometry().cells())?;
        check_rope_clear(&rope, &indices)?;
        Ok(Rc::new(Self {
            context,
            indices: indices.map(RefCell::new),
            mapped: mapped.map(RefCell::new),
            gamma,
            rope,
            live: RefCell::new(Live { generation: 0, position: end, rows: 0, armed: false }),
            failed: Cell::new(false),
            snapshots: Cell::new(false),
            snapshot: RefCell::new(Vec::new()),
            ple_snapshot: RefCell::new(Vec::new()),
        }))
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.failed.get() || c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        for (i, m) in self.indices.iter().zip(self.mapped.iter()) {
            let i = i.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
            let m = m.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
            i.validate_context(c)?;
            m.validate_context(c)?;
            if i.next_position() != m.next_position() {
                return Err(Error::InvalidQwenShape);
            }
        }
        Ok(())
    }
    pub(crate) fn identity(&self) -> usize {
        self as *const Self as usize
    }
    /// Only driver siblings can bind actual image pointers into captured kernels.
    /// The aggregate retains this actual owner after the short borrow ends.
    pub(crate) fn with_image<R>(
        &self,
        layer: usize,
        consume: impl FnOnce([&DeviceBuffer<'ctx>; 4], &DeviceBuffer<'ctx>) -> Result<R>,
    ) -> Result<R> {
        self.validate_context(self.context)?;
        if layer >= 12 {
            return Err(Error::InvalidQwenShape);
        }
        let i = self.indices[layer].try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        consume(
            [
                i.image[0].as_ref().ok_or(Error::ContextPoisoned)?,
                i.image[1].as_ref().ok_or(Error::ContextPoisoned)?,
                i.image[2].as_ref().ok_or(Error::ContextPoisoned)?,
                i.image[3].as_ref().ok_or(Error::ContextPoisoned)?,
            ],
            self.gamma[layer],
        )
    }
    pub(crate) fn with_committed_index<R>(
        &self,
        layer: usize,
        consume: impl FnOnce(&mut OriginalQsaResidentIndex<'ctx>) -> Result<R>,
    ) -> Result<R> {
        self.validate_context(self.context)?;
        if layer >= 12 || self.live.try_borrow().map_err(|_| Error::InvalidQwenShape)?.armed {
            return Err(Error::InvalidQwenShape);
        }
        let mut i = self.indices[layer].try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        if i.in_flight || i.unpublished {
            return Err(Error::InvalidQwenShape);
        }
        consume(&mut i)
    }
    /// `with_committed_index(.., checkpoint)` of all twelve layers in one fenced batch (`checkpoint_fenced_all`): the
    /// caller (the verifier) has waited its commit event, the only writer of these images.
    pub(crate) fn checkpoint_committed_all(
        &self,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<[OriginalQsaIndexCheckpoint<'ctx>; 12]> {
        self.validate_context(self.context)?;
        if self.live.try_borrow().map_err(|_| Error::InvalidQwenShape)?.armed {
            return Err(Error::InvalidQwenShape);
        }
        let mut held = Vec::new();
        held.try_reserve_exact(12).map_err(|_| Error::HostAllocation)?;
        for i in &self.indices {
            held.push(i.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?)
        }
        let mut refs: Vec<&mut OriginalQsaResidentIndex<'ctx>> = held.iter_mut().map(|i| &mut **i).collect();
        let saved = OriginalQsaResidentIndex::checkpoint_fenced_all(&mut refs, ws)?;
        saved.try_into().map_err(|_| Error::InvalidQwenShape)
    }
    /// Access to the genuine mapped K/V owner is restricted to the driver graph
    /// bridge.  A caller cannot mint a prefix from an index snapshot.
    pub(crate) fn with_committed_mapped<R>(
        &self,
        layer: usize,
        consume: impl FnOnce(&mut OriginalQsaMappedJournal<'ctx>) -> Result<R>,
    ) -> Result<R> {
        self.validate_context(self.context)?;
        if layer >= 12 || self.live.try_borrow().map_err(|_| Error::InvalidQwenShape)?.armed {
            return Err(Error::InvalidQwenShape);
        }
        let mut m = self.mapped[layer].try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        consume(&mut m)
    }
    /// The resolved Original RoPE constants and optional retained tables (read only).
    pub(crate) fn rope(&self) -> OriginalVerifyRope<'a, 'ctx> {
        self.rope
    }
    /// Fixed device addresses the captured window kernels of one QSA layer bind: the streamed INT8 KV
    /// (resident pools, page table, host copy, resolver) and the index image's pooled keys and spare key.
    /// Read only; the window recorder may call it while a window is armed because no state changes.
    pub(crate) fn window_addresses(&self, layer: usize) -> Result<OriginalVerifyQsaWindowAddresses> {
        self.validate_context(self.context)?;
        if layer >= 12 {
            return Err(Error::InvalidQwenShape);
        }
        let (resident, table, host, resolver, slots) =
            self.mapped[layer].try_borrow().map_err(|_| Error::InvalidQwenShape)?.window_kv_addresses()?;
        let ((pooled, pooled_bytes), (dead, dead_bytes)) = self.index_spans(layer)?;
        Ok(OriginalVerifyQsaWindowAddresses {
            resident,
            table,
            host,
            resolver,
            slots,
            pooled,
            pooled_bytes,
            dead,
            dead_bytes,
        })
    }
    /// The device address and byte length of the index image's pooled keys and of its spare key, as `(pooled, dead)`.
    fn index_spans(&self, layer: usize) -> Result<((u64, usize), (u64, usize))> {
        let i = self.indices[layer].try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let pooled = i.image[0].as_ref().ok_or(Error::ContextPoisoned)?;
        let dead = i.image[2].as_ref().ok_or(Error::ContextPoisoned)?;
        let address =
            |b: &DeviceBuffer<'ctx>| -> Result<u64> { Ok(b.handle.ok_or(Error::ContextPoisoned)?.qwen_address()) };
        Ok(((address(pooled)?, pooled.len()), (address(dead)?, dead.len())))
    }
    pub fn allocated_bytes(&self) -> usize {
        self.indices.iter().map(|i| i.borrow().allocated_bytes()).sum::<usize>()
            + self.mapped.iter().map(|m| m.borrow().allocated_bytes()).sum::<usize>()
    }
    /// Every index and journal is idle and stands at `position`.
    fn check_idle_at(&self, position: usize) -> Result<()> {
        for (i, m) in self.indices.iter().zip(self.mapped.iter()) {
            let i = i.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
            let m = m.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
            if i.in_flight || i.unpublished || i.end != position || m.next_position() != position {
                return Err(Error::InvalidQwenShape);
            }
        }
        Ok(())
    }
    /// The NaN guard's undo (`discard_window`): the state a window disturbs, as it stands before this one. The device
    /// is idle here (the previous commit was waited), so these are plain synchronous reads; off, nothing is read.
    fn snapshot_window_state(&self) -> Result<()> {
        if !self.snapshots.get() {
            return Ok(());
        }
        let n = OriginalQsaResidentIndex::WINDOW_STATE_BYTES;
        let mut snapshot = self.snapshot.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        snapshot.clear();
        snapshot.try_reserve_exact(12 * n).map_err(|_| Error::HostAllocation)?;
        snapshot.resize(12 * n, 0);
        for (layer, i) in self.indices.iter().enumerate() {
            let i = i.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
            i.read_window_state(&mut snapshot[layer * n..(layer + 1) * n])?;
        }
        Ok(())
    }
    pub(crate) fn begin_window(&self, bank: &OriginalVerifyBank<'ctx>) -> Result<()> {
        self.validate_context(self.context)?;
        bank.validate_context(self.context)?;
        let mut live = self.live.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        if live.armed {
            return Err(Error::InvalidQwenShape);
        }
        let (generation, position, rows) = bank.staged_window()?;
        self.check_idle_at(position)?;
        self.snapshot_window_state()?;
        // All immutable borrows above are gone. This single-thread-affine owner
        // has no escaping RefMut; the fixed pass performs no fallible allocation.
        for i in &self.indices {
            let mut i = i.borrow_mut();
            i.in_flight = true;
            i.unpublished = true;
        }
        *live = Live { generation, position, rows, armed: true };
        Ok(())
    }
    /// Recorded before the layer's first append; actual prior tail survives the
    /// full provisional window and is restored by the accepted-prefix graph.
    pub fn capture_tail_snapshot(
        &self,
        journal: &OriginalVerifyGdnJournal<'_, 'ctx>,
        capture: &mut OriginalCapture<'_, 'ctx>,
        layer: usize,
    ) -> Result<()> {
        self.validate_context(journal.context())?;
        if layer >= 12 {
            return Err(Error::InvalidQwenShape);
        }
        let i = self.indices[layer].try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        journal.submit(
            capture,
            vec![Command::new(
                "verify_copy_from_mapped_kernel",
                [1, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    Arg::Address(journal.address("tail_snap", layer * 1536, 1536)?),
                    Arg::Address(i.h(1, 0, 1536)?.qwen_address()),
                    Arg::I64(96),
                ],
            )?],
        )
    }
}
