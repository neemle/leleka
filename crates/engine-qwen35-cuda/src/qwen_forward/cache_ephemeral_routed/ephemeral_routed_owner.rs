//! Moved out of the parent module by STRA-338: impl EphemeralRoutedOwner.

#[allow(unused_imports)]
use super::*;

#[path = "ephemeral_routed_owner/ephemeral_owner_allocation.rs"]
mod ephemeral_owner_allocation;
#[path = "ephemeral_routed_owner/ephemeral_owner_loans_and_drain.rs"]
mod ephemeral_owner_loans_and_drain;
#[path = "ephemeral_routed_owner/ephemeral_owner_stage_transfer.rs"]
mod ephemeral_owner_stage_transfer;
