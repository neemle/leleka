//! The files that implement the operations of one type, one responsibility each: split-K attention, KV-only replay,
//! restore, ring bring-up, validate and execute.
//! One impl split over these files so that each stays under the line limit.

use super::{
    ATTN_ENTRIES, Arg, Arguments, CHUNKS, Cell, Command, CompletedMtpAttention, CompletedMtpKvReplay, Context,
    DeviceBuffer, Error, HOST_OFFSETS, KV_ENTRIES, LaunchDims, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_PINNED_HOST_BYTES,
    MTP_ORIGINAL_SNAPSHOT_PAYLOAD_BYTES, MTP_ORIGINAL_WINDOW, MappedOwner, Module, MtpInt8Snapshot, MtpOriginalInt8,
    MtpOriginalMixed, MtpOriginalQuery, MtpOriginalRingResources, NativeBatchWorkspace, Origin, PAGE_BYTES, Page,
    Pages, PhysicalRing, RESERVE, Rc, Ref, RefCell, RefMut, Result, SCRATCH_FLOATS, STATUS_WORDS, Snapshot,
    TAIL_ENTRIES, abi, checked, combine, layout, rows_range, snapshot_memo, zero_bytes,
};

#[path = "mtp_original_int8_operations/mtp_original_int8_attend_split_k.rs"]
mod mtp_original_int8_attend_split_k;
#[path = "mtp_original_int8_operations/mtp_original_int8_kv_only_replay.rs"]
mod mtp_original_int8_kv_only_replay;
#[path = "mtp_original_int8_operations/mtp_original_int8_restore.rs"]
mod mtp_original_int8_restore;
#[path = "mtp_original_int8_operations/mtp_original_int8_ring_bring_up.rs"]
mod mtp_original_int8_ring_bring_up;
#[path = "mtp_original_int8_operations/mtp_original_int8_validate_execute.rs"]
mod mtp_original_int8_validate_execute;
