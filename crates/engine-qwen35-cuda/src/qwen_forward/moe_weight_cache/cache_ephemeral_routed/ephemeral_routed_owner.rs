//! The non-mapped half of `EphemeralRoutedOwner`, split by phase: allocation and key checks, staging and transfer,
//! loans and drain. Each phase file is an `impl` block of the one owner; the slot state machine stays in the parent.

use super::{
    Buffers, CLOSED_MAXIMUM, Cell, Context, DeviceBuffer, EphemeralRoutedOwner, Error, HOST_LIMIT, MappedStage,
    ModelBinding, MoeExpertBlock, MoeRoutedSourceScope, MoeWeightDescriptor, OwnedCopyPoll, PendingOwnedCopy, RESERVE,
    ROLES, Result, SLOTS, Slot, TripletLoanRequest, binding_error, close_buffers, close_slot, combine, driver_error,
    empty_slot, healthy_cancel,
};

mod ephemeral_owner_allocation;
mod ephemeral_owner_loans_and_drain;
mod ephemeral_owner_stage_transfer;
