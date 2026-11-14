//! The files that implement the operations of one type, one responsibility each: bring-up, closing the resources, the
//! coupled draft, the verify window.
//! One impl split over these files so that each stays under the line limit.

use super::{
    Arg, Context, DRAFTS, DeviceBuffer, ENTRIES, Error, HIST, KernelModule, Launch, MappedAllocation, OriginalSampler,
    RESERVE, Result, SampleRequest, SampleWindow, SamplerLaunchShape, SamplerParams, SamplerPath, asset, combine,
};

mod original_sampler_bring_up;
mod original_sampler_close_resources;
mod original_sampler_coupled_draft;
mod original_sampler_run_verify_window;
