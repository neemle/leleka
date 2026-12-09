//! Exact mode2 byte transport from opaque retained source banks. A real alias
//! attests addressability only; runtime rechecks source, whole encoded finite,
//! current row and coverage independently. No caller bytes or raw alias API.
use crate::{Context, DeviceBuffer, Error, Result, api, combine};
use leleka_model_format::qwen4exp::{
    LayerRole, ResidentExpertBankLease, ResidentExpertBankMember, ResidentExpertBankSpan, TensorRole,
};
use std::{mem::size_of, rc::Rc};
/// Banks (gate, up and down of every layer) of the largest compiled model.
const BANKS: usize = 3 * leleka_model_profile::MAX_LAYERS as usize;
const SOURCE_CAP: usize = 52 * 1024 * 1024 * 1024;
struct RegisteredBank {
    member: ResidentExpertBankMember,
    alias: u64,
    registered: bool,
}
pub struct MappedExpertBank<'ctx> {
    context: &'ctx Context<'ctx>,
    lease: ResidentExpertBankLease,
    banks: Vec<RegisteredBank>,
    api: Option<api::MappedApi>,
    page_charge: usize,
    closed: bool,
    /// The low-RAM source: the banks are read-only shared mappings of the GGUF file
    /// (`ResidentExpertBankLease::file_mapped`). They are NOT page-locked (that would read and lock the whole
    /// 50 GB file in RAM); every consumer copies from pageable memory (`cache_source` + `cuMemcpyHtoDAsync`,
    /// which the driver stages), and the zero-copy device aliases (`retained_span_handle`, `copy_triplet`)
    /// are refused. This is the Original's `--mmap-experts` without `--resident-cpu-experts`: unpinned
    /// experts are copied, the OS file cache keeps the hot ones.
    pageable: bool,
    /// The low-RAM RAM budget (`pin_resident`, the Original's `--resident-budget-gib`): page-aligned ranges of
    /// the file mappings that are page-locked read-only, hottest experts first. Unregistered at close.
    resident: std::cell::RefCell<Vec<(usize, usize)>>,
}
const PAGE: usize = 4096;
/// Extra bytes a ring slot needs to hold three page-aligned supersets next to each other: the pieces start up to one
/// page early and end up to one page late.
pub(crate) const ALIGNED_COPY_SLACK: usize = 3 * 2 * PAGE;
pub struct PendingMappedExpertCopy<'ctx> {
    bank: Option<Rc<MappedExpertBank<'ctx>>>,
    spans: Option<[ResidentExpertBankSpan; 3]>,
    destinations: Option<[DeviceBuffer<'ctx>; 3]>,
    tables: Vec<DeviceBuffer<'ctx>>,
    arguments: Vec<api::MappedCopyArguments>,
    stream: Option<api::Stream>,
    event: Option<api::Event>,
    attempted: bool,
    recorded: bool,
    complete: bool,
}

/// Six genuine fixed table/count owners, 36B. Eager admission is separate from
/// source registration and no caller-selected device address is exposed.
pub struct MappedExpertCopyScratch<'ctx> {
    context: &'ctx Context<'ctx>,
    tables: Vec<DeviceBuffer<'ctx>>,
    arguments: Vec<api::MappedCopyArguments>,
}
pub struct MappedExpertCopyCompletion<'ctx> {
    destinations: [DeviceBuffer<'ctx>; 3],
    scratch: MappedExpertCopyScratch<'ctx>,
}

#[cfg(test)]
mod locked_tests {
    use super::range_covered;

    #[test]
    fn a_piece_is_covered_only_by_one_range_that_holds_all_of_it() {
        let ranges = [(0x1000, 0x2000), (0x8000, 0x1000), (0x10000, 0x4000)];
        assert!(range_covered(&ranges, 0x1000, 0x2000));
        assert!(range_covered(&ranges, 0x1800, 0x100));
        assert!(range_covered(&ranges, 0x8000, 0x1000));
        assert!(!range_covered(&ranges, 0x0fff, 0x10), "starts before the range");
        assert!(!range_covered(&ranges, 0x2f00, 0x200), "runs past the end");
        assert!(!range_covered(&ranges, 0x3000, 0x10), "in the gap");
        assert!(!range_covered(&ranges, 0x2000, 0x8000), "spans two ranges");
        assert!(!range_covered(&[], 0, 1));
        assert!(range_covered(&ranges, 0x13fff, 1));
        assert!(!range_covered(&ranges, 0x14000, 1));
    }
}

mod context;
pub(crate) use context::aligned_copy_enabled;
mod mapped_expert_bank_drop;
mod mapped_expert_bank_operations;
use mapped_expert_bank_drop::range_covered;
