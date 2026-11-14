//! Closed real chunk route -> finite producer copy -> original ordered combine.
//! No constructors are exported outside the private resident FFN stage.
use super::super::moe_down::ResidentPackedDown;
use super::{
    ChunkFfnRow, Context, DeviceBuffer, DownOrigin, DownScope, Error, ExpertReady, K, LayerId, ModelBinding,
    MoeWeightCache, Pair, QwenChunkTxn, Rc, Result, RowTail, Stage, finish_shared_queued, finish_shared_with,
    use_shared_tail,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::LoadedArms;

pub(super) struct GroupOrigin {
    owner: Rc<()>,
    expert: u32,
    pairs: Vec<Pair>,
    origins: Vec<Rc<DownOrigin>>,
}
pub(super) struct SlotPacks<'source, 'session, 'ctx> {
    owner: Rc<()>,
    txn: &'source QwenChunkTxn<'session, 'ctx>,
    binding: &'source ModelBinding,
    layer: LayerId,
    rows: &'source [ChunkFfnRow],
    context: &'ctx Context<'ctx>,
    scope: &'source DownScope<'ctx>,
    origins: Vec<Rc<DownOrigin>>,
    packets: Vec<ResidentPackedDown<'ctx>>,
}
/// The sealed chunk transaction, the binding and the layer a window row is validated against.
#[derive(Clone, Copy)]
pub(super) struct SealedLayer<'a, 'session, 'ctx> {
    pub(super) txn: &'a QwenChunkTxn<'session, 'ctx>,
    pub(super) binding: &'a ModelBinding,
    pub(super) layer: LayerId,
}
impl SealedLayer<'_, '_, '_> {
    fn validate_row(&self, index: usize, row: &ChunkFfnRow, origin: &Rc<DownOrigin>) -> Result<()> {
        let Self { txn, binding, layer } = *self;
        let global = txn.micro_row_index(index)?;
        txn.validate_ffn_row(global, layer, row)?;
        let (token, position) = txn.row_ids(global)?;
        if !origin.binding.matches(&binding.identity()) || origin.identity != row.row().route.identity() {
            return Err(Error::IdentityMismatch);
        }
        origin.identity.validate(token, position, layer)?;
        row.row().validate(&binding.identity(), token, position, layer)
    }
}
/// The sealed rows a group copy is validated against, borrowed apart from the mutable packet storage.
struct RowsView<'a, 'session, 'ctx> {
    txn: &'a QwenChunkTxn<'session, 'ctx>,
    binding: &'a ModelBinding,
    layer: LayerId,
    rows: &'a [ChunkFfnRow],
    origins: &'a [Rc<DownOrigin>],
}
impl<'a, 'session, 'ctx> RowsView<'a, 'session, 'ctx> {
    fn validate_group_columns(&self, group: &GroupOrigin) -> Result<()> {
        for (column, pair) in group.pairs.iter().enumerate() {
            let row = self.rows.get(pair.row).ok_or(Error::IdentityMismatch)?;
            let origin = self.origins.get(pair.row).ok_or(Error::IdentityMismatch)?;
            if !Rc::ptr_eq(origin, &group.origins[column]) || row.row().route.experts()[pair.slot].get() != group.expert
            {
                return Err(Error::IdentityMismatch);
            }
            self.sealed().validate_row(pair.row, row, origin)?;
        }
        Ok(())
    }
    fn sealed(&self) -> SealedLayer<'a, 'session, 'ctx> {
        SealedLayer { txn: self.txn, binding: self.binding, layer: self.layer }
    }
}
/// The packets of the group rows, in ascending row order, each with the slot its column lands in.
fn select_packets<'p, 'ctx>(
    packets: &'p mut [ResidentPackedDown<'ctx>],
    pairs: &[Pair],
) -> Result<Vec<(&'p mut ResidentPackedDown<'ctx>, usize)>> {
    let mut selected = Vec::new();
    selected.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
    let mut pairs_left = pairs.iter().peekable();
    for (row, packet) in packets.iter_mut().enumerate() {
        if pairs_left.peek().is_some_and(|pair| pair.row == row) {
            let pair = pairs_left.next().ok_or(Error::IdentityMismatch)?;
            selected.push((packet, pair.slot));
        }
    }
    if pairs_left.next().is_some() || selected.len() != pairs.len() {
        return Err(Error::IdentityMismatch);
    }
    Ok(selected)
}
/// Before allocating any private destinations, validate every actual
/// sealed phase row. Immutable txn/row borrows forbid phase mutation.
fn validate_phase_rows(
    txn: &QwenChunkTxn<'_, '_>,
    binding: &ModelBinding,
    layer: LayerId,
    rows: &[ChunkFfnRow],
) -> Result<()> {
    for (index, row) in rows.iter().enumerate() {
        let global = txn.micro_row_index(index)?;
        txn.validate_ffn_row(global, layer, row)?;
        let (token, position) = txn.row_ids(global)?;
        row.row().validate(&binding.identity(), token, position, layer)?;
    }
    Ok(())
}
/// One fresh origin and one private resident destination per row of the window.
fn reserve_packets<'ctx>(
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    scope: &DownScope<'ctx>,
) -> Result<(Vec<Rc<DownOrigin>>, Vec<ResidentPackedDown<'ctx>>)> {
    let mut origins = Vec::new();
    origins.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
    let mut packets = Vec::new();
    packets.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
    for row in rows {
        origins.push(Rc::new(DownOrigin { binding: binding.identity(), identity: row.row().route.identity() }));
        packets.push(ResidentPackedDown::new(scope)?);
    }
    Ok((origins, packets))
}
impl<'source, 'session, 'ctx> SlotPacks<'source, 'session, 'ctx> {
    pub(super) fn new(
        sealed: SealedLayer<'source, 'session, 'ctx>,
        rows: &'source [ChunkFfnRow],
        context: &'ctx Context<'ctx>,
        scope: &'source DownScope<'ctx>,
    ) -> Result<Self> {
        let SealedLayer { txn, binding, layer } = sealed;
        if rows.len() != txn.micro_len()? || !(1..=64).contains(&rows.len()) || !std::ptr::eq(context, txn.context()?) {
            return Err(Error::IdentityMismatch);
        }
        validate_phase_rows(txn, binding, layer, rows)?;
        let (origins, packets) = reserve_packets(binding, rows, scope)?;
        Ok(Self { owner: Rc::new(()), txn, binding, layer, rows, context, scope, origins, packets })
    }
    fn sealed(&self) -> SealedLayer<'source, 'session, 'ctx> {
        SealedLayer { txn: self.txn, binding: self.binding, layer: self.layer }
    }
    pub(super) fn group(&self, expert: u32, pairs: &[Pair]) -> Result<GroupOrigin> {
        if expert >= 512 || !(1..=self.rows.len()).contains(&pairs.len()) {
            return Err(Error::InvalidExpert);
        }
        let mut previous = None;
        let mut actual = Vec::new();
        actual.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
        let mut origins = Vec::new();
        origins.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
        for pair in pairs {
            origins.push(self.admit_pair(expert, previous, pair)?);
            previous = Some(pair.row);
            actual.push(*pair);
        }
        Ok(GroupOrigin { owner: Rc::clone(&self.owner), expert, pairs: actual, origins })
    }
    /// A pair of a group: a genuine row of this window routed to `expert` in ascending row order, in a valid slot.
    fn admit_pair(&self, expert: u32, previous: Option<usize>, pair: &Pair) -> Result<Rc<DownOrigin>> {
        let row = self.rows.get(pair.row).ok_or(Error::IdentityMismatch)?;
        let origin = self.origins.get(pair.row).ok_or(Error::IdentityMismatch)?;
        self.sealed().validate_row(pair.row, row, origin)?;
        if pair.slot >= K
            || previous.is_some_and(|old| old >= pair.row)
            || row.row().route.experts()[pair.slot].get() != expert
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(Rc::clone(origin))
    }
    fn validate_group(&self, group: &GroupOrigin) -> Result<()> {
        if !Rc::ptr_eq(&self.owner, &group.owner)
            || !(1..=self.rows.len()).contains(&group.pairs.len())
            || group.origins.len() != group.pairs.len()
        {
            return Err(Error::IdentityMismatch);
        }
        let mut previous = None;
        for (column, pair) in group.pairs.iter().enumerate() {
            let origin = self.admit_group_column(group, column, previous, pair)?;
            self.sealed().validate_row(pair.row, origin.0, origin.1)?;
            previous = Some(pair.row);
        }
        Ok(())
    }
    /// A column of a published group still names its own row, origin and expert; returns the row and origin to
    /// re-validate.
    fn admit_group_column(
        &self,
        group: &GroupOrigin,
        column: usize,
        previous: Option<usize>,
        pair: &Pair,
    ) -> Result<(&ChunkFfnRow, &Rc<DownOrigin>)> {
        let row = self.rows.get(pair.row).ok_or(Error::IdentityMismatch)?;
        let origin = self.origins.get(pair.row).ok_or(Error::IdentityMismatch)?;
        if !Rc::ptr_eq(origin, &group.origins[column])
            || pair.slot >= K
            || previous.is_some_and(|old| old >= pair.row)
            || row.row().route.experts()[pair.slot].get() != group.expert
        {
            return Err(Error::IdentityMismatch);
        }
        Ok((row, origin))
    }
    pub(super) fn copy_group(
        &mut self,
        group: &GroupOrigin,
        copy: impl FnOnce(&mut [(u32, &mut DeviceBuffer<'ctx>, u32)]) -> Result<()>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        self.validate_group(group)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        // Iterating unique storage once supplies disjoint exclusive packets.
        // Genuine group row order is strictly ascending, so producer column
        // index remains its real inverse route mapping without raw buffer views.
        let mut selected = select_packets(&mut self.packets, &group.pairs)?;
        let view = RowsView {
            txn: self.txn,
            binding: self.binding,
            layer: self.layer,
            rows: self.rows,
            origins: &self.origins,
        };
        ResidentPackedDown::copy_group_with(self.scope, &mut selected, |destinations| {
            copy(destinations)?;
            view.validate_group_columns(group)?;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            Ok(())
        })
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn finish_native_micro(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        finish: &mut super::prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<ExpertReady>> {
        let mut packets = Vec::new();
        packets.try_reserve_exact(self.rows.len()).map_err(|_| Error::InputAllocation)?;
        for (index, packet) in self.packets.iter().enumerate() {
            self.sealed().validate_row(index, &self.rows[index], &self.origins[index])?;
            packet.complete(self.scope)?;
            packets.push(packet);
        }
        let window = super::prompt_finish::PromptRows {
            context: self.context,
            binding: self.binding,
            layer: self.layer,
            rows: self.rows,
            txn: self.txn,
            scope: self.scope,
        };
        super::prompt_finish::finish(window, &packets, cache, finish, cancelled)
    }
    fn finish_values(
        &self,
        tail: RowTail<'_, 'ctx, '_>,
        packed: &ResidentPackedDown<'ctx>,
        cache: &mut MoeWeightCache<'_>,
    ) -> Result<Box<[f32]>> {
        let scope = self.scope;
        if use_shared_tail(cache) {
            packed.with_completed(scope, |packet| finish_shared_queued(tail, cache, packet))
        } else {
            finish_shared_with(tail, cache, |weights, scaled| packed.combine(scope, weights, scaled))
        }
    }
    pub(super) fn finish_row(
        &self,
        index: usize,
        activation: &DeviceBuffer<'_>,
        cache: &mut MoeWeightCache<'_>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ExpertReady> {
        let row = self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        let origin = self.origins.get(index).ok_or(Error::IdentityMismatch)?;
        self.sealed().validate_row(index, row, origin)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let packed = self.packets.get(index).ok_or(Error::IdentityMismatch)?;
        packed.complete(self.scope)?;
        let tail = RowTail {
            context: self.context,
            binding: self.binding,
            row: row.row(),
            activation,
            scope: self.scope,
            origin,
        };
        let values = self.finish_values(tail, packed, cache)?;
        self.sealed().validate_row(index, row, origin)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        ExpertReady::from_completed(self.binding.identity(), row.row().route.identity(), values)
    }
    pub(super) fn close(self) -> Result<()> {
        let mut result = Ok(());
        for packet in self.packets {
            let next = packet.close();
            if result.is_ok() {
                result = next;
            }
        }
        result
    }
}
