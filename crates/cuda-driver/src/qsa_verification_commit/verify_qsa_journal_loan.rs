//! The owner loan of `OriginalVerifyQsaJournal` (ledger row Q7, docs/experiments/decode-graph-reuse.md).
//!
//! The captured window graphs retain this journal and bind the addresses of the twelve index images and mapped K/V
//! journals it owns. The prompt executor needs those owners again for the next request. `lend` hands them out without
//! dropping the journal (and so the graphs), `take_back` receives them, and the journal accepts them only if every
//! address the graphs bound is unchanged. While the owners are out every use of the journal is refused (the accessors
//! find nothing); a mismatch fails the journal for good, so the graph set that retains it is retired and never
//! replayed.

use super::original_verify_qsa_journal::{check_aligned, image_addresses};
#[allow(unused_imports)]
use super::*;
use crate::owner_loan::LoanError;
use std::cell::{Ref, RefMut};

/// The twelve index images and mapped journals of a loan.
pub type OriginalQsaOwners<'ctx> = ([OriginalQsaResidentIndex<'ctx>; 12], [OriginalQsaMappedJournal<'ctx>; 12]);

/// Every address one layer's captured kernels bind: the window addresses plus the image's tail and block position.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct OwnerPrint {
    pub(super) window: OriginalVerifyQsaWindowAddresses,
    image: [u64; 4],
}

/// The addresses the window graphs bind for one layer's owners.
pub(super) fn print_of(index: &OriginalQsaResidentIndex<'_>, kv: &OriginalQsaMappedJournal<'_>) -> Result<OwnerPrint> {
    let (resident, table, host, resolver, slots) = kv.window_kv_addresses()?;
    let address = |b: &DeviceBuffer<'_>| -> Result<u64> { Ok(b.handle.ok_or(Error::ContextPoisoned)?.qwen_address()) };
    let pooled = index.image[0].as_ref().ok_or(Error::ContextPoisoned)?;
    let dead = index.image[2].as_ref().ok_or(Error::ContextPoisoned)?;
    let window = OriginalVerifyQsaWindowAddresses {
        resident,
        table,
        host,
        resolver,
        slots,
        pooled: address(pooled)?,
        pooled_bytes: pooled.len(),
        dead: address(dead)?,
        dead_bytes: dead.len(),
    };
    Ok(OwnerPrint { window, image: image_addresses(index)? })
}

/// The accessors every use of the owners goes through: an error while the owners are out.
impl<'a, 'ctx> OriginalVerifyQsaJournal<'a, 'ctx> {
    pub(super) fn index(&self, layer: usize) -> Result<Ref<'_, OriginalQsaResidentIndex<'ctx>>> {
        let cell = self.indices.get(layer).ok_or(Error::InvalidQwenShape)?;
        let held = cell.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        Ref::filter_map(held, Option::as_ref).map_err(|_| Error::InvalidQwenShape)
    }

    pub(super) fn index_mut(&self, layer: usize) -> Result<RefMut<'_, OriginalQsaResidentIndex<'ctx>>> {
        let cell = self.indices.get(layer).ok_or(Error::InvalidQwenShape)?;
        let held = cell.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        RefMut::filter_map(held, Option::as_mut).map_err(|_| Error::InvalidQwenShape)
    }

    pub(super) fn kv(&self, layer: usize) -> Result<Ref<'_, OriginalQsaMappedJournal<'ctx>>> {
        let cell = self.mapped.get(layer).ok_or(Error::InvalidQwenShape)?;
        let held = cell.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        Ref::filter_map(held, Option::as_ref).map_err(|_| Error::InvalidQwenShape)
    }

    pub(super) fn kv_mut(&self, layer: usize) -> Result<RefMut<'_, OriginalQsaMappedJournal<'ctx>>> {
        let cell = self.mapped.get(layer).ok_or(Error::InvalidQwenShape)?;
        let held = cell.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        RefMut::filter_map(held, Option::as_mut).map_err(|_| Error::InvalidQwenShape)
    }

    /// The addresses of the twelve layers' owners, as the graphs bound them.
    fn prints(&self) -> Result<[OwnerPrint; 12]> {
        let mut prints = Vec::new();
        prints.try_reserve_exact(12).map_err(|_| Error::HostAllocation)?;
        for layer in 0..12 {
            let (index, kv) = (self.index(layer)?, self.kv(layer)?);
            prints.push(print_of(&index, &kv)?);
        }
        prints.try_into().map_err(|_| Error::InvalidQwenShape)
    }

    /// Whether the owners are out on loan.
    pub fn owners_lent(&self) -> bool {
        self.loan.try_borrow().map(|loan| loan.is_lent()).unwrap_or(true)
    }

    /// Hand the twelve owners out (to the prompt executor) and keep the journal, and so the graphs that retain it.
    /// Needs the journal idle: no window armed, every index published and standing where its journal does. The
    /// fingerprint of the owners' addresses is kept for `take_back`. Any use of the journal fails until then.
    pub fn lend(&self) -> Result<OriginalQsaOwners<'ctx>> {
        self.validate_context(self.context)?;
        let (position, armed) = {
            let live = self.live.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
            (live.position, live.armed)
        };
        if armed {
            return Err(Error::InvalidQwenShape);
        }
        self.check_idle_at(position)?;
        let prints = self.prints()?;
        let mut loan = self.loan.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        loan.lend(prints).map_err(|_| Error::InvalidQwenShape)?;
        let (indices, mapped) = (self.take_all(&self.indices)?, self.take_all(&self.mapped)?);
        Ok((indices, mapped))
    }

    /// Move the twelve values out of their cells: all twelve are borrowed and found full before the first moves.
    pub(super) fn take_all<T>(&self, cells: &[RefCell<Option<T>>; 12]) -> Result<[T; 12]> {
        let mut held = Vec::new();
        held.try_reserve_exact(12).map_err(|_| Error::HostAllocation)?;
        for cell in cells {
            held.push(cell.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?);
        }
        if held.iter().any(|value| value.is_none()) {
            return Err(Error::InvalidQwenShape);
        }
        let taken: Vec<T> = held.iter_mut().filter_map(|value| value.take()).collect();
        taken.try_into().map_err(|_| Error::InvalidQwenShape)
    }

    /// Receive the owners back. They must be the lent ones: every address the graphs bound unchanged, all twelve idle
    /// and standing at one position. Otherwise the journal is failed for good (the graph set must be retired) and the
    /// owners come back to the caller with the error, so that none is lost.
    pub fn take_back(
        &self,
        owners: OriginalQsaOwners<'ctx>,
    ) -> std::result::Result<(), (Error, OriginalQsaOwners<'ctx>)> {
        let now = self.print_owners(&owners);
        let end = owners.0[0].next_position();
        let aligned = check_aligned(self.context, &owners.0, &owners.1, end);
        let outcome = match (aligned, self.loan.try_borrow_mut()) {
            (Ok(()), Ok(mut loan)) => loan.take_back(now.ok()),
            (_, Ok(mut loan)) => {
                loan.fail();
                Err(LoanError::Changed)
            }
            (_, Err(_)) => Err(LoanError::Failed),
        };
        match outcome {
            Ok(()) => Ok(self.receive(owners, end)),
            Err(_) => {
                self.failed.set(true);
                Err((Error::InvalidQwenShape, owners))
            }
        }
    }

    fn print_owners(&self, owners: &OriginalQsaOwners<'ctx>) -> Result<[OwnerPrint; 12]> {
        let mut prints = Vec::new();
        prints.try_reserve_exact(12).map_err(|_| Error::HostAllocation)?;
        for (index, kv) in owners.0.iter().zip(owners.1.iter()) {
            prints.push(print_of(index, kv)?);
        }
        prints.try_into().map_err(|_| Error::InvalidQwenShape)
    }

    /// Put the accepted owners in their cells and stand the journal at their position, disarmed.
    fn receive(&self, owners: OriginalQsaOwners<'ctx>, end: usize) {
        let (indices, mapped) = owners;
        for (cell, index) in self.indices.iter().zip(indices) {
            *cell.borrow_mut() = Some(index);
        }
        for (cell, kv) in self.mapped.iter().zip(mapped) {
            *cell.borrow_mut() = Some(kv);
        }
        let mut live = self.live.borrow_mut();
        *live = Live { generation: live.generation, position: end, rows: 0, armed: false };
    }
}
