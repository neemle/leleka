//! The fixed host footprint the startup plan must fit: the pinned K/V image of the QSA layers, the expert bank and the
//! rings, staging pool and checkpoints.

use super::{OTHER_FIXED_ESTIMATE, OTHER_FIXED_ESTIMATE_RESIDENT, StartArgs};
use leleka_memory::{FixedItem, Space};

/// The expert bank's line of the fixed footprint; `reserve` is the mapped working set of `mapped_reserve`.
pub(super) fn bank_item(args: &StartArgs, reserve: u64) -> FixedItem {
    if args.expert_source_mapped {
        FixedItem::new(
            "expert_bank_working_set",
            reserve,
            Space::HostMapped,
            "min(MemTotal / 2 or LELEKA_MAPPED_WORKING_SET_GIB, bank): the hot part of the file-mapped bank, \
             reclaimable but constantly touched",
        )
    } else {
        FixedItem::new(
            "expert_bank_resident",
            args.expert_bank_bytes,
            Space::HostPinned,
            "routed experts of shard 0 as a RAM copy (--expert-source resident)",
        )
    }
}

/// The fixed host footprint the plan must fit.
pub(super) fn fixed_items(args: &StartArgs, reserve: u64) -> Vec<FixedItem> {
    let footprint = args.geometry.kv_stream_footprint(args.kv_resident, args.qsa_layers).ok();
    let mut fixed = Vec::new();
    if let Some(f) = footprint {
        fixed.push(FixedItem::new(
            "kv_host_pinned",
            f.pinned_host_bytes as u64,
            Space::HostPinned,
            &format!(
                "{} QSA layers x {} cells x 1056 B (the pinned host image of the whole serving context)",
                args.qsa_layers, f.cells
            ),
        ));
    }
    fixed.push(bank_item(args, reserve));
    fixed.push(FixedItem::new(
        "rings_staging_pool_checkpoints",
        if args.expert_source_mapped { OTHER_FIXED_ESTIMATE } else { OTHER_FIXED_ESTIMATE_RESIDENT },
        Space::HostPinned,
        "dense weights host side, native head, MoE arena, MTP pins, CPU pool, empty-prompt checkpoints (measured, \
         spec node memory-safety.md section 3)",
    ));
    fixed
}
