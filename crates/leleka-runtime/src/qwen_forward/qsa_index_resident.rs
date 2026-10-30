//! Actor-owned bounded index-key mirror; host QsaPrior remains canonical.
//! Only exact immutable parent identity permits incremental device publication.
use super::*;
use std::cell::Cell;
const ROW_BYTES: usize = 128 * 4;
/// Pooled key rows of the serving context (`65537` at 262144 cells).
fn max_rows() -> usize {
    context() / 4 + 1
}
#[derive(Debug, PartialEq, Eq)]
enum Update {
    Reuse,
    Append(usize),
    Reload,
}
fn update(old: &QsaPrior, next: &QsaPrior) -> Result<Update> {
    old.validate_extent()?;
    next.validate_extent()?;
    if old.same_state(next) {
        return Ok(Update::Reuse);
    }
    // Reset/replay, speculative branches and unrelated sessions are misses.
    // Weak parent does not retain an unbounded chain of prior state versions.
    if !next
        .0
        .parent
        .upgrade()
        .is_some_and(|parent| Rc::ptr_eq(&parent, &old.0))
    {
        return Ok(Update::Reload);
    }
    if !old.0.binding.matches(&next.0.binding)
        || !old.0.owner.matches(&next.0.owner)
        || old.layer() != next.layer()
        || old.next_position().checked_add(1) != Some(next.next_position())
    {
        return Err(Error::IdentityMismatch);
    }
    if old.0.pooled.len() == next.0.pooled.len() {
        // QsaPending has proved spare row invariant for positions after zero.
        if old
            .0
            .dead
            .iter()
            .zip(&next.0.dead)
            .all(|(a, b)| a.to_bits() == b.to_bits())
        {
            Ok(Update::Reuse)
        } else {
            Ok(Update::Append(old.0.pooled.len()))
        }
    } else if old.0.pooled.len().checked_add(1) == Some(next.0.pooled.len()) {
        Ok(Update::Append(old.0.pooled.len()))
    } else {
        Err(Error::InvalidDimension)
    }
}
fn capacity(rows: usize) -> Result<usize> {
    if rows == 0 || rows > max_rows() {
        return Err(Error::InvalidDimension);
    }
    Ok(max_rows())
}
fn upload_words(values: &[f32]) -> Result<Vec<u8>> {
    validate_values(values, values.len())?;
    let mut bytes = reserve(values.len().checked_mul(4).ok_or(Error::Overflow)?)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}
fn delta(next: &QsaPrior, offset: usize) -> Result<Vec<u8>> {
    if offset > next.0.pooled.len() || next.0.pooled.len() - offset > 1 {
        return Err(Error::InvalidDimension);
    }
    let mut values = reserve(256)?;
    if let Some(row) = next.0.pooled.get(offset) {
        values.extend_from_slice(row.as_ref());
    }
    values.extend_from_slice(&next.0.dead);
    upload_words(&values)
}
struct Entry<'ctx> {
    prior: Option<QsaPrior>,
    buffer: DeviceBuffer<'ctx>,
}
pub(in crate::qwen_forward) struct QsaIndexKeyCache<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    failed: Rc<Cell<bool>>,
    entries: [Option<Entry<'ctx>>; 12],
    #[cfg(test)]
    uploads: usize,
}
impl<'ctx> QsaIndexKeyCache<'ctx> {
    /// Bytes of one layer's mirror (`max_rows` pooled key rows).
    fn layer_bytes() -> Result<usize> {
        max_rows().checked_mul(ROW_BYTES).ok_or(Error::Overflow)
    }
    /// The mirror serves the legacy host-canonical QSA path (`qsa_index.rs`, `QsaPrior`); the serve path keeps its keys in the resident index
    /// (`OriginalQsaResidentIndex`) and never calls `select`, so the twelve 32 MiB buffers (384 MiB, 408 MiB for the driver) are allocated
    /// by the first `select` of a layer instead of at construction. `LELEKA_FOOTPRINT_LEGACY=1` allocates all twelve here, as before.
    pub(in crate::qwen_forward) fn new(
        binding: BindingIdentity,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        Self::with_eager(binding, context, failed, crate::qwen_forward::original_serve_config::legacy_footprint())
    }
    fn with_eager(
        binding: BindingIdentity,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
        eager: bool,
    ) -> Result<Self> {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        let bytes = Self::layer_bytes()?;
        let total = bytes.checked_mul(12).ok_or(Error::Overflow)?;
        // lazy: only the transient peak of one selection must fit; eager: the whole mirror too
        let charge = if eager { total } else { 0 };
        if context
            .allocated_bytes()
            .checked_add(charge)
            .and_then(|n| n.checked_add(device_peak()))
            .is_none_or(|n| n > context.budget_bytes())
        {
            return Err(Error::InputAllocation);
        }
        let mut cache = Self {
            binding,
            context,
            failed,
            entries: std::array::from_fn(|_| None),
            #[cfg(test)]
            uploads: 0,
        };
        if eager {
            for slot in 0..12 {
                if let Err(primary) = cache.ensure(slot) {
                    let _ = cache.close();
                    return Err(primary);
                }
            }
        }
        Ok(cache)
    }
    /// The layer's mirror, allocated when it is first needed.
    fn ensure(&mut self, slot: usize) -> Result<&mut Entry<'ctx>> {
        if self.entries[slot].is_none() {
            let buffer = self.context.allocate(Self::layer_bytes()?).map_err(driver_error)?;
            self.entries[slot] = Some(Entry { prior: None, buffer });
        }
        self.entries[slot].as_mut().ok_or(Error::IdentityMismatch)
    }
    /// Layers whose mirror exists (0 on the serve path).
    #[cfg(test)]
    fn allocated_layers(&self) -> usize {
        self.entries.iter().flatten().count()
    }
    pub(in crate::qwen_forward) fn select(
        &mut self,
        binding: &BindingIdentity,
        context: &Context<'_>,
        next: &QsaPrior,
        iq: &[f32],
        p: u32,
    ) -> Result<Box<[i32]>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.binding.matches(binding)
            || !next.0.binding.matches(binding)
            || !std::ptr::eq(self.context, context)
            || next.next_position() != u64::from(p) + 1
        {
            return Err(Error::IdentityMismatch);
        }
        if next.layer().get() >= 48 || next.layer().get() % 4 != 3 {
            return Err(Error::InvalidLayer);
        }
        next.validate_extent()?;
        validate_values(iq, 512)?;
        validate_values(&next.0.dead, 128)?;
        admit_budget(context)?;
        let context = self.context;
        let slot = next.layer().get() as usize / 4;
        let rows = next.0.pooled.len().checked_add(1).ok_or(Error::Overflow)?;
        #[cfg(test)]
        let needed = rows.checked_mul(ROW_BYTES).ok_or(Error::Overflow)?;
        let entry = self.ensure(slot)?;
        if entry.buffer.len()
            != capacity(rows)?
                .checked_mul(ROW_BYTES)
                .ok_or(Error::Overflow)?
        {
            return Err(Error::InvalidDimension);
        }
        let action = entry
            .prior
            .as_ref()
            .map(|old| update(old, next))
            .transpose()?
            .unwrap_or(Update::Reload);
        let result = (|| -> Result<Box<[i32]>> {
            match action {
                Update::Reload => {
                    let values = next.score_keys()?;
                    let bytes = upload_words(&values)?;
                    let entry = self.entries[slot].as_mut().ok_or(Error::IdentityMismatch)?;
                    entry
                        .buffer
                        .copy_from_range(0, &bytes)
                        .map_err(driver_error)?;
                    entry.prior = Some(next.clone());
                    #[cfg(test)]
                    {
                        self.uploads += needed;
                    }
                }
                Update::Append(row) => {
                    let bytes = delta(next, row)?;
                    let entry = self.entries[slot].as_mut().ok_or(Error::IdentityMismatch)?;
                    entry
                        .buffer
                        .copy_from_range(row.checked_mul(ROW_BYTES).ok_or(Error::Overflow)?, &bytes)
                        .map_err(driver_error)?;
                    entry.prior = Some(next.clone());
                    #[cfg(test)]
                    {
                        self.uploads += bytes.len();
                    }
                }
                Update::Reuse => {
                    self.entries[slot]
                        .as_mut()
                        .ok_or(Error::IdentityMismatch)?
                        .prior = Some(next.clone());
                }
            }
            let entry = self.entries[slot].as_ref().ok_or(Error::IdentityMismatch)?;
            let ids = select_with_keys(context, &entry.buffer, &next.0.dead, iq, p, true)?;
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            combined_qsa_observer::action(match action {
                Update::Reload => 0,
                Update::Append(_) => 1,
                Update::Reuse => 2,
            });
            Ok(ids)
        })();
        if result.is_err() {
            self.failed.set(true);
        }
        result
    }
    pub(in crate::qwen_forward) fn close(self) -> Result<()> {
        let mut error = self.failed.get().then_some(Error::CudaExecution);
        for entry in self.entries.into_iter().flatten() {
            if let Err(e) = entry.buffer.release().map_err(driver_error) {
                self.failed.set(true);
                error.get_or_insert(e);
            }
        }
        error.map_or(Ok(()), Err)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen_forward::contract::{Dimension, TokenId};
    fn pending(prior: &QsaPrior, p: u64) -> QsaPrior {
        let mut index = [0.; 640];
        index[384..512].fill(0.25);
        index[512..].fill(p as f32 + 0.5);
        let identity = TokenLayer::new(
            TokenId::new(0, Dimension::new(1).unwrap()).unwrap(),
            Position::new(p, crate::qwen_forward::contract::position_dimension()).unwrap(),
            prior.layer(),
        );
        QsaPending::new(prior, identity, &[0; KV * 2], &[0; KV * 2], &index)
            .unwrap()
            .into_prior()
    }
    #[test]
    fn resident_plan_exact_bytes_across_append_reuse_branch_reset() {
        let owner = QsaOwner::new();
        let empty = QsaPrior::empty(
            BindingIdentity::test_identity(),
            &owner,
            LayerId::new(3, Dimension::new(48).unwrap()).unwrap(),
        )
        .unwrap();
        let mut prior = empty.clone();
        let mut bytes = Vec::new();
        let mut transferred = 0;
        for p in 0..20 {
            let next = pending(&prior, p);
            let action = if p == 0 {
                Update::Reload
            } else {
                update(&prior, &next).unwrap()
            };
            match action {
                Update::Reload => {
                    bytes = upload_words(&next.score_keys().unwrap()).unwrap();
                    transferred += bytes.len();
                }
                Update::Append(row) => {
                    let d = delta(&next, row).unwrap();
                    bytes.resize((next.0.pooled.len() + 1) * ROW_BYTES, 0);
                    bytes[row * ROW_BYTES..row * ROW_BYTES + d.len()].copy_from_slice(&d);
                    transferred += d.len();
                }
                Update::Reuse => {}
            }
            assert_eq!(bytes, upload_words(&next.score_keys().unwrap()).unwrap());
            assert_eq!(update(&next, &next).unwrap(), Update::Reuse);
            prior = next;
        }
        assert_eq!(transferred, 512 + 5 * 1024);
        let reset = QsaPrior::empty(
            BindingIdentity::test_identity(),
            &owner,
            LayerId::new(3, Dimension::new(48).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(update(&prior, &pending(&reset, 0)).unwrap(), Update::Reload);
        let branch1 = pending(&prior, 20);
        let branch2 = pending(&prior, 20);
        assert_eq!(update(&branch1, &branch2).unwrap(), Update::Reload);
        assert_eq!(update(&prior, &branch1).unwrap(), Update::Reuse);
        let other = QsaPrior::empty(
            BindingIdentity::test_identity(),
            &QsaOwner::new(),
            LayerId::new(3, Dimension::new(48).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(update(&prior, &pending(&other, 0)).unwrap(), Update::Reload);
    }
    #[test]
    fn resident_capacity_and_tail_guards_at_190k() {
        assert_eq!(capacity(0), Err(Error::InvalidDimension));
        assert_eq!(capacity(max_rows() + 1), Err(Error::InvalidDimension));
        assert_eq!(capacity(190000 / 4 + 1), Ok(max_rows()));
        assert_eq!(capacity(max_rows()), Ok(max_rows()));
        assert_eq!(max_rows() * ROW_BYTES * 12, 402659328);
        assert!(upload_words(&[1., f32::NAN]).is_err());
        let empty = QsaPrior::empty(
            BindingIdentity::test_identity(),
            &QsaOwner::new(),
            LayerId::new(3, Dimension::new(48).unwrap()).unwrap(),
        )
        .unwrap();
        assert!(delta(&empty, 1).is_err());
    }
}

#[cfg(test)]
fn synthetic_late_prior(position: u64) -> QsaPrior {
    synthetic_late_prior_for(BindingIdentity::test_identity(), position)
}
#[cfg(test)]
/// `BindingIdentity` is pointer-identity: a prior only matches a cache built from the same binding.
fn synthetic_late_prior_for(binding: BindingIdentity, position: u64) -> QsaPrior {
    use crate::qwen_forward::contract::Dimension;
    let owner = QsaOwner::new();
    let page = Rc::new(KvPage {
        k: Box::new([0; PAGE]),
        v: Box::new([0; PAGE]),
    });
    let row = Rc::new([0.5; 128]);
    QsaPrior(Rc::new(State {
        parent: std::rc::Weak::new(),
        binding,
        owner,
        layer: LayerId::new(3, Dimension::new(48).unwrap()).unwrap(),
        next_position: position,
        pages: Directory::from_entries(vec![page; (position as usize).div_ceil(4)]).unwrap(),
        pooled: Directory::from_entries(vec![row; position as usize / 4]).unwrap(),
        tail: [0.; 384],
        dead: [0.25; 128],
        native_kv: None,
    }))
}
#[cfg(test)]
mod late_cpu {
    use super::*;
    use crate::qwen_forward::contract::{Dimension, TokenId};
    #[test]
    fn resident_plan_190k_exact_new_row_and_expired_parent_miss() {
        let prior = synthetic_late_prior(190003);
        let mut index = [0.; 640];
        index[384..512].fill(0.25);
        index[512..].fill(2.0);
        let identity = TokenLayer::new(
            TokenId::new(0, Dimension::new(1).unwrap()).unwrap(),
            Position::new(190003, crate::qwen_forward::contract::position_dimension()).unwrap(),
            prior.layer(),
        );
        let next = QsaPending::new(&prior, identity, &[0; KV * 2], &[0; KV * 2], &index)
            .unwrap()
            .into_prior();
        assert_eq!(update(&prior, &next).unwrap(), Update::Append(47500));
        let patch = delta(&next, 47500).unwrap();
        assert_eq!(patch.len(), 1024);
        let mut bytes = upload_words(&prior.score_keys().unwrap()).unwrap();
        bytes.resize((next.0.pooled.len() + 1) * ROW_BYTES, 0);
        bytes[47500 * ROW_BYTES..].copy_from_slice(&patch);
        assert_eq!(bytes, upload_words(&next.score_keys().unwrap()).unwrap());
        drop(prior);
        assert!(next.0.parent.upgrade().is_none());
        assert_eq!(
            update(&synthetic_late_prior(190003), &next).unwrap(),
            Update::Reload
        );
    }
}
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod gpu {
    use super::*;
    use crate::qwen_forward::contract::{Dimension, TokenId};
    use leleka_cuda_driver::Driver;
    #[test]
    #[ignore = "Root-only serial installed-driver QSA transport proof, no model inference"]
    fn resident_index_transport_matches_uncached_at_190k_and_reset() {
        let driver = Driver::load().unwrap();
        let context = driver
            .device(0)
            .unwrap()
            .create_context(1024 * 1024 * 1024)
            .unwrap();
        let binding = BindingIdentity::test_identity();
        let failed = Rc::new(Cell::new(false));
        // the legacy footprint (LELEKA_FOOTPRINT_LEGACY=1) allocates all twelve mirrors at construction
        let eager = QsaIndexKeyCache::with_eager(binding.clone(), &context, failed.clone(), true).unwrap();
        assert_eq!(context.allocated_bytes(), 402659328);
        assert_eq!(eager.allocated_layers(), 12);
        eager.close().unwrap();
        assert_eq!(context.allocated_bytes(), 0);
        // the default holds nothing until a layer is selected
        let mut cache = QsaIndexKeyCache::with_eager(binding.clone(), &context, failed.clone(), false).unwrap();
        assert_eq!(context.allocated_bytes(), 0);
        assert_eq!(cache.allocated_layers(), 0);
        let iq = [0.1; 512];
        let mut prior = synthetic_late_prior_for(binding.clone(), 190000);
        let mut total = 0;
        for p in 190000..190005 {
            let mut index = [0.; 640];
            index[384..512].fill(0.25);
            index[512..].fill(2.0);
            let identity = TokenLayer::new(
                TokenId::new(0, Dimension::new(1).unwrap()).unwrap(),
                Position::new(p, crate::qwen_forward::contract::position_dimension()).unwrap(),
                prior.layer(),
            );
            let next = QsaPending::new(&prior, identity, &[0; KV * 2], &[0; KV * 2], &index)
                .unwrap()
                .into_prior();
            let expected = select(
                &context,
                &next.score_keys().unwrap(),
                &next.0.dead,
                &iq,
                p as u32,
            )
            .unwrap();
            let actual = cache
                .select(&binding, &context, &next, &iq, p as u32)
                .unwrap();
            assert_eq!(actual.as_ref(), expected.as_ref());
            total += actual.len();
            prior = next;
        }
        assert_eq!(cache.uploads, (47500 + 1) * ROW_BYTES + 1024);
        // layer 3 is mirror slot 0: only that one exists
        assert_eq!(cache.allocated_layers(), 1);
        assert_eq!(context.allocated_bytes(), 402659328 / 12);
        let replacement = synthetic_late_prior_for(binding.clone(), 190004);
        let expected = select(
            &context,
            &replacement.score_keys().unwrap(),
            &replacement.0.dead,
            &iq,
            190003,
        )
        .unwrap();
        let actual = cache
            .select(&binding, &context, &replacement, &iq, 190003)
            .unwrap();
        assert_eq!(actual.as_ref(), expected.as_ref());
        let uploads = cache.uploads;
        assert_eq!(
            cache
                .select(&binding, &context, &replacement, &iq, 190003)
                .unwrap()
                .as_ref(),
            expected.as_ref()
        );
        assert_eq!(cache.uploads, uploads);
        let wrong = BindingIdentity::test_identity();
        // Bound position and malformed source must refuse before any transfer.
        assert!(
            cache
                .select(&wrong, &context, &replacement, &iq, 190002)
                .is_err()
        );
        let mut bad = iq;
        bad[511] = f32::NAN;
        assert!(
            cache
                .select(&binding, &context, &replacement, &bad, 190003)
                .is_err()
        );
        assert_eq!(cache.uploads, uploads);
        assert!(!failed.get());
        cache.close().unwrap();
        assert_eq!(context.allocated_bytes(), 0);
        context.close().unwrap();
        eprintln!(
            "qsa-resident synthetic-190k exact-selected-ids={} reset-miss=true repeat-hit=true guarded-refusals=2 allocated=0 model-inference=false",
            total
        );
    }
}
