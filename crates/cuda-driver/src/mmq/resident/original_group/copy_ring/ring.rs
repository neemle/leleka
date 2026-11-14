//! Groups the submodules `ring_construction`, `ring_gather_and_finish`, `ring_init` and 2 more.
//! Split out of `copy_ring` to keep its files under the line limit.

use super::{
    Api, COMMAND_CAP, Command, Context, DeviceBuffer, Drain, Error, FORMATS, GatherDest, GroupArena, HostStage, Job,
    MmqFormat, OriginalEventKind, OriginalGpuEvent, OriginalGpuStream, OriginalMmqCopySchedule, Rc,
    ResidentExpertBankSpan, Result, Ring, RingArena, RingExperts, Slot, Source, TMP, TensorRole, combine, ffi,
    host_stage, kind, serialize_ring, skip_expert_dma,
};

mod ring_construction;
mod ring_gather_and_finish;
mod ring_init;
mod ring_prefetch;
pub(super) use ring_prefetch::profile_prefetch;
mod ring_stage_expert_copies;
pub(super) use ring_init::RingPlan;
