//! Closed actual persistent MMQ bank producer for the global Original issuer.
//! Raw Stage members are read only by gather; copied group storage is then the
//! sole weight source. Every owned command/status survives the provided stream.
use super::*;
use crate::ffi::original_enqueue::{Api, Command};
use crate::original_expert_stager::{
    OriginalStreamAllGatheredGroup, OriginalStreamAllGroupProducer, OriginalStreamAllMember,
};
use crate::original_gpu_schedule::OriginalGpuStream;
const COMMAND_CAP: usize = 2048;
struct Transport<'ctx> {
    context: &'ctx Context<'ctx>,
    api: Option<Api>,
    commands: Vec<Command>,
    status: Option<DeviceBuffer<'ctx>>,
    flags: Vec<u8>,
    submitted: bool,
    drained: bool,
}
struct Producer<'producer, 'layer, 'ctx> {
    layer: &'producer mut OriginalMmqLayer<'layer, 'ctx>,
    transport: Transport<'ctx>,
    formats: [MmqFormat; 3],
    experts: &'producer [u32],
    layer_id: u8,
}

#[path = "mmq_original_stream_all/impl_transport.rs"]
mod impl_transport;
#[path = "mmq_original_stream_all/impl_originalstreamallgroupproducer_for_producer.rs"]
mod impl_originalstreamallgroupproducer_for_producer;
#[allow(unused_imports)]
use impl_originalstreamallgroupproducer_for_producer::rows_group_span;
#[path = "mmq_original_stream_all/impl_originalmmqlayer.rs"]
mod impl_originalmmqlayer;
