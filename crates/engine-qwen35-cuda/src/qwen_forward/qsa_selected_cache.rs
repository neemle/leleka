//! Lossless selected-cell residency. The immutable host pages remain canonical.
//! A lookup address is only an index: every hit also proves a live identical Rc page.
use super::*;
use leleka_cuda_driver::QsaSelectedKvWorkspace;
use std::{collections::HashMap, rc::Weak};

const SLOTS: usize = 2051;
const CELL_BYTES: usize = KV * 2;
const WORKSPACE_BYTES: usize = 58_822_680;
type CellKey = (usize, u8);

#[derive(Clone)]
struct CachedCell {
    page: Weak<KvPage>,
    offset: u8,
}
impl CachedCell {
    fn matches(&self, page: &Rc<KvPage>, offset: u8) -> bool {
        self.offset == offset && self.page.upgrade().is_some_and(|old| Rc::ptr_eq(&old, page))
    }
    fn key(&self) -> CellKey {
        (self.page.as_ptr() as usize, self.offset)
    }
}
struct LayerDirectory {
    owner: Option<QsaOwner>,
    cells: Vec<Option<CachedCell>>,
    index: HashMap<CellKey, usize>,
    cursor: usize,
}
impl LayerDirectory {
    fn empty() -> Result<Self> {
        let mut cells = reserve(SLOTS)?;
        cells.resize_with(SLOTS, || None);
        let mut index = HashMap::new();
        index.try_reserve(SLOTS).map_err(|_| Error::InputAllocation)?;
        Ok(Self { owner: None, cells, index, cursor: 0 })
    }
    fn copy_for(&self, owner: &QsaOwner) -> Result<Self> {
        let mut next = Self::empty()?;
        next.owner = Some(owner.clone());
        if self.owner.as_ref().is_some_and(|old| old.matches(owner)) {
            next.cells.clone_from_slice(&self.cells);
            next.index.extend(self.index.iter().map(|(key, slot)| (*key, *slot)));
            next.cursor = self.cursor;
        }
        Ok(next)
    }
}
struct Plan {
    next: LayerDirectory,
    misses: Vec<u32>,
    k: Vec<u8>,
    v: Vec<u8>,
    selected: Vec<u32>,
}

impl LayerDirectory {
    /// Record the new cell at `slot` and advance the cursor behind it.
    fn install(&mut self, slot: usize, page: &Rc<KvPage>, offset: u8) {
        self.cells[slot] = Some(CachedCell { page: Rc::downgrade(page), offset });
        self.index.insert((Rc::as_ptr(page) as usize, offset), slot);
        self.cursor = (slot + 1) % SLOTS;
    }
}
fn filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let mut values = reserve(len)?;
    values.resize(len, value);
    Ok(values)
}
/// One live page reference and cell offset per selected id.
fn plan_sources(prior: &QsaPrior, ids: &[i32]) -> Result<Vec<(Rc<KvPage>, u8)>> {
    let mut sources = reserve(ids.len())?;
    for &id in ids {
        let cell = usize::try_from(id).map_err(|_| Error::InvalidPosition)?;
        let page = prior.0.pages.get(cell / 4).ok_or(Error::InvalidPosition)?;
        sources.push((page.clone(), (cell % 4) as u8));
    }
    Ok(sources)
}
/// Rows whose cell is already resident are protected from eviction and select their slot.
fn mark_hits(next: &LayerDirectory, sources: &[(Rc<KvPage>, u8)], protected: &mut [bool], selected: &mut [u32]) {
    for (row, (page, offset)) in sources.iter().enumerate() {
        let key = (Rc::as_ptr(page) as usize, *offset);
        if let Some(&slot) = next.index.get(&key)
            && next.cells[slot].as_ref().is_some_and(|old| old.matches(page, *offset))
        {
            protected[slot] = true;
            selected[row] = slot as u32;
        }
    }
}
/// The next unprotected slot after the cursor, with its previous occupant evicted from the index.
fn claim_slot(next: &mut LayerDirectory, protected: &[bool]) -> Result<usize> {
    let slot = (0..SLOTS)
        .map(|step| (next.cursor + step) % SLOTS)
        .find(|&slot| !protected[slot])
        .ok_or(Error::InvalidDimension)?;
    if let Some(old) = next.cells[slot].take()
        && next.index.get(&old.key()) == Some(&slot)
    {
        next.index.remove(&old.key());
    }
    Ok(slot)
}
/// Preserve exact cell/head order and validate both FP16 domains before upload.
fn copy_cell(page: &KvPage, offset: u8, k: &mut Vec<u8>, v: &mut Vec<u8>) -> Result<()> {
    for head in 0..2 {
        let start = (head * 4 + usize::from(offset)) * 256;
        for i in start..start + 256 {
            validate_half(page.k[i])?;
            validate_half(page.v[i])?;
            k.extend_from_slice(&page.k[i].to_le_bytes());
            v.extend_from_slice(&page.v[i].to_le_bytes());
        }
    }
    Ok(())
}
// Entire plan, protected-hit set and miss payload are prepared before any device write.
// The candidate carries real binding/session/layer authority; ids are actual causal selection.
fn plan(old: &LayerDirectory, prior: &QsaPrior, ids: &[i32]) -> Result<Plan> {
    prior.validate_extent()?;
    validate_ids(ids, prior.next_position())?;
    let mut next = old.copy_for(&prior.0.owner)?;
    let sources = plan_sources(prior, ids)?;
    let mut protected = filled(SLOTS, false)?;
    let mut selected = filled(ids.len(), u32::MAX)?;
    mark_hits(&next, &sources, &mut protected, &mut selected);
    let miss_count = selected.iter().filter(|&&slot| slot == u32::MAX).count();
    install_misses(next, &sources, (protected, selected), miss_count)
}
/// Every row that is not resident claims a slot and carries its cell bytes into the upload payload.
fn install_misses(
    mut next: LayerDirectory,
    sources: &[(Rc<KvPage>, u8)],
    (mut protected, mut selected): (Vec<bool>, Vec<u32>),
    miss_count: usize,
) -> Result<Plan> {
    let mut misses = reserve(miss_count)?;
    let bytes = miss_count.checked_mul(CELL_BYTES).ok_or(Error::Overflow)?;
    let (mut k, mut v) = (reserve(bytes)?, reserve(bytes)?);
    for (row, (page, offset)) in sources.iter().enumerate() {
        if selected[row] != u32::MAX {
            continue;
        }
        let slot = claim_slot(&mut next, &protected)?;
        copy_cell(page, *offset, &mut k, &mut v)?;
        next.install(slot, page, *offset);
        protected[slot] = true;
        selected[row] = slot as u32;
        misses.push(slot as u32);
    }
    Ok(Plan { next, misses, k, v, selected })
}

pub(in crate::qwen_forward) struct QsaSelectedCache<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    failed: Rc<Cell<bool>>,
    layers: [LayerDirectory; 12],
    workspace: Option<QsaSelectedKvWorkspace<'ctx>>,
}
/// A driver failure on the context: a poisoned context also marks the cache failed.
fn context_failure(context: &Context<'_>, failed: &Cell<bool>, error: leleka_cuda_driver::Error) -> Error {
    if context.is_poisoned() {
        failed.set(true);
    }
    driver_error(error)
}
/// The workspace plus the peak of the device scratch must fit the budget and the free device memory.
fn admit_workspace(context: &Context<'_>, failed: &Cell<bool>) -> Result<()> {
    if failed.get() || context.is_poisoned() {
        return Err(Error::CudaExecution);
    }
    let required = WORKSPACE_BYTES.checked_add(device_peak()).ok_or(Error::Overflow)?;
    if context.allocated_bytes().checked_add(required).is_none_or(|bytes| bytes > context.budget_bytes()) {
        return Err(Error::InputAllocation);
    }
    let (free, _) = context.memory_info().map_err(|error| context_failure(context, failed, error))?;
    if free < required {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
fn open_workspace<'ctx>(context: &'ctx Context<'ctx>, failed: &Cell<bool>) -> Result<QsaSelectedKvWorkspace<'ctx>> {
    let workspace = context.qsa_selected_kv_workspace().map_err(|error| context_failure(context, failed, error))?;
    if workspace.allocated_bytes() != WORKSPACE_BYTES {
        if workspace.close().is_err() {
            failed.set(true);
        }
        return Err(Error::InvalidDimension);
    }
    Ok(workspace)
}
impl<'ctx> QsaSelectedCache<'ctx> {
    pub(in crate::qwen_forward) fn new(
        binding: BindingIdentity,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        admit_workspace(context, &failed)?;
        let mut layers = reserve(12)?;
        for _ in 0..12 {
            layers.push(LayerDirectory::empty()?);
        }
        let layers = layers.try_into().map_err(|_| Error::InvalidDimension)?;
        let workspace = open_workspace(context, &failed)?;
        Ok(Self { binding, context, failed, layers, workspace: Some(workspace) })
    }

    /// The pre-device guards of `attend`: the cache is healthy, and the prepared candidate belongs to this
    /// binding, context and a causal layer. Returns the layer and its directory slot.
    fn admit_attend(
        &self,
        binding: &BindingIdentity,
        context: &Context<'_>,
        prepared: &QsaPrepared,
    ) -> Result<(u32, usize)> {
        self.check_healthy()?;
        prepared.validate_binding(binding)?;
        let layer = prepared.identity.layer().get();
        self.check_candidate(binding, context, prepared)?;
        Ok((layer, (layer / 4) as usize))
    }
    fn check_healthy(&self) -> Result<()> {
        if self.failed.get()
            || self.context.is_poisoned()
            || self.workspace.as_ref().is_none_or(|workspace| workspace.is_failed())
        {
            self.failed.set(true);
            return Err(Error::CudaExecution);
        }
        Ok(())
    }
    fn check_candidate(&self, binding: &BindingIdentity, context: &Context<'_>, prepared: &QsaPrepared) -> Result<()> {
        let candidate = &prepared.candidate;
        let layer = prepared.identity.layer().get();
        if !self.binding.matches(binding)
            || !candidate.0.binding.matches(binding)
            || !std::ptr::eq(self.context, context)
            || layer >= 48
            || layer % 4 != 3
            || candidate.layer() != prepared.identity.layer()
            || prepared.identity.position().get().checked_add(1) != Some(candidate.next_position())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn attend(
        &mut self,
        binding: &BindingIdentity,
        context: &Context<'_>,
        prepared: &QsaPrepared,
        query: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        let (layer, slot) = self.admit_attend(binding, context, prepared)?;
        let plan = plan(&self.layers[slot], &prepared.candidate, &prepared.ids)?;
        let workspace = self.workspace.as_mut().ok_or(Error::CudaExecution)?;
        let operation = (|| {
            let products =
                workspace.prepare(layer / 4, &plan.misses, &plan.k, &plan.v, &plan.selected).map_err(driver_error)?;
            if products.width() as usize != plan.selected.len() {
                self.failed.set(true);
                return Err(Error::InvalidDimension);
            }
            // All host allocations and guards preceded device writes; this swap is infallible.
            // A complete byte gather is the only authority for publishing this directory.
            self.layers[slot] = plan.next;
            products.attend(query, output).map_err(driver_error)
        })();
        if workspace.is_failed() || self.context.is_poisoned() {
            self.failed.set(true);
        }
        operation
    }

    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        let primary = self.failed.get().then_some(Error::CudaExecution);
        let cleanup = self.workspace.take().map_or(Ok(()), |workspace| workspace.close().map_err(driver_error));
        if cleanup.is_err() || self.context.is_poisoned() {
            self.failed.set(true);
        }
        primary.map_or(cleanup, Err)
    }
}
impl Drop for QsaSelectedCache<'_> {
    fn drop(&mut self) {
        if let Some(workspace) = self.workspace.take()
            && workspace.close().is_err()
        {
            self.failed.set(true);
        }
        if self.context.is_poisoned() {
            self.failed.set(true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen_forward::contract::{Dimension, TokenId};

    fn append(prior: &QsaPrior, word: u16) -> Result<QsaPrior> {
        let identity = TokenLayer::new(
            TokenId::new(7, Dimension::new(248320)?)?,
            Position::new(prior.next_position(), crate::qwen_forward::contract::position_dimension())?,
            prior.layer(),
        );
        let mut index = [0.0; 640];
        index[384..512].fill(0.25);
        index[512..].fill(-0.5);
        QsaPending::new(prior, identity, &word.to_le_bytes().repeat(KV), &0x8000u16.to_le_bytes().repeat(KV), &index)
            .map(QsaPending::into_prior)
    }

    // Pure planning fixture; it never claims a device upload or invents a ModelBinding.
    // Real immutable QsaPending pages supply all cell lineage and halfword payloads.
    #[test]
    fn selected_cell_plan_preserves_page_lineage_tail_checkpoint_reset_and_order() {
        let binding = BindingIdentity::test_identity();
        let owner = QsaOwner::new();
        let layer = LayerId::new(3, Dimension::new(48).unwrap()).unwrap();
        let empty = QsaPrior::empty(binding.clone(), &owner, layer).unwrap();
        let mut four = empty.clone();
        for offset in 0..4 {
            four = append(&four, 0x3c00 + offset).unwrap();
        }
        let empty_directory = LayerDirectory::empty().unwrap();
        let first = plan(&empty_directory, &four, &[0, 1, 2, 3]).unwrap();
        let (original_k, original_v) = four.gather(&[0, 1, 2, 3]).unwrap();
        assert_eq!(first.k.as_slice(), original_k.as_ref());
        assert_eq!(first.v.as_slice(), original_v.as_ref());
        assert_eq!(first.misses, [0, 1, 2, 3]);
        let reuse = plan(&first.next, &four, &[0, 1, 2, 3]).unwrap();
        assert!(reuse.misses.is_empty() && reuse.k.is_empty() && reuse.v.is_empty());
        assert_eq!(reuse.selected, first.selected);

        let five = append(&four, 0x3c04).unwrap();
        let added = plan(&reuse.next, &five, &[0, 1, 2, 3, 4]).unwrap();
        assert_eq!(added.misses.len(), 1);
        assert_eq!(&added.selected[..4], first.selected.as_slice());
        let six = append(&five, 0x3c05).unwrap();
        let replaced_tail = plan(&added.next, &six, &[0, 1, 2, 3, 4, 5]).unwrap();
        assert_eq!(replaced_tail.misses.len(), 2);
        assert_eq!(&replaced_tail.selected[..4], first.selected.as_slice());
        // A live checkpoint can reuse its exact old immutable tail, never a newer tail.
        let checkpoint = plan(&replaced_tail.next, &five, &[0, 1, 2, 3, 4]).unwrap();
        assert!(checkpoint.misses.is_empty());
        assert_eq!(checkpoint.selected, added.selected);

        let reset = QsaPrior::empty(binding, &QsaOwner::new(), layer).unwrap();
        let reset = append(&reset, 0x3c00).unwrap();
        let reset_plan = plan(&checkpoint.next, &reset, &[0]).unwrap();
        assert_eq!(reset_plan.misses.len(), 1);
        assert!(matches!(plan(&checkpoint.next, &five, &[0, 1, 3, 2, 4]), Err(Error::InvalidPosition)));
        assert!(matches!(plan(&checkpoint.next, &five, &[0, 1, 2, 3, 5]), Err(Error::InvalidPosition)));
        assert!(matches!(append(&five, 0x7c00), Err(Error::NonFinite)));
        assert!(plan(&checkpoint.next, &five, &[0, 1, 2, 3, 4]).unwrap().misses.is_empty());

        // Weak entries retain neither reset pages nor speculative branch host payloads.
        let retired = Rc::downgrade(&six.0.pages[1]);
        drop(six);
        assert!(retired.upgrade().is_none());
        assert!(
            replaced_tail
                .next
                .cells
                .iter()
                .flatten()
                .filter(|cell| cell.offset <= 1)
                .any(|cell| cell.page.upgrade().is_none())
        );
    }
}
