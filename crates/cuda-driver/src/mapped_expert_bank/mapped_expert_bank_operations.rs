//! The files that implement the operations of one type, one responsibility each: closing, PCIe aliases and triplets,
//! pieces and pinning.
//! One impl split over these files so that each stays under the line limit.

use super::{
    Context, DeviceBuffer, Error, LayerRole, MappedExpertBank, MappedExpertCopyScratch, PAGE, PendingMappedExpertCopy,
    Rc, RegisteredBank, ResidentExpertBankSpan, Result, TensorRole, api, combine, range_covered, size_of,
};

mod mapped_expert_bank_close;
mod mapped_expert_bank_pcie_and_triplets;
mod mapped_expert_bank_pieces_and_pinning;
