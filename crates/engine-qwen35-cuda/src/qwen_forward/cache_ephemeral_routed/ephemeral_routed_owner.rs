//! Groups the submodules `ephemeral_owner_allocation`, `ephemeral_owner_loans_and_drain`, `ephemeral_owner_stage_tra...
//! Split out of `cache_ephemeral_routed` to keep its files under the line limit.

use super::{
    Buffers, CLOSED_MAXIMUM, Cell, Context, DeviceBuffer, EphemeralRoutedOwner, Error, HOST_LIMIT, MappedStage,
    ModelBinding, MoeExpertBlock, MoeRoutedSourceScope, MoeWeightDescriptor, OwnedCopyPoll, PendingOwnedCopy, RESERVE,
    ROLES, Result, SLOTS, Slot, TripletLoanRequest, binding_error, close_buffers, close_slot, combine, driver_error,
    empty_slot, healthy_cancel,
};

#[path = "ephemeral_routed_owner/ephemeral_owner_allocation.rs"]
mod ephemeral_owner_allocation;
#[path = "ephemeral_routed_owner/ephemeral_owner_loans_and_drain.rs"]
mod ephemeral_owner_loans_and_drain;
#[path = "ephemeral_routed_owner/ephemeral_owner_stage_transfer.rs"]
mod ephemeral_owner_stage_transfer;
