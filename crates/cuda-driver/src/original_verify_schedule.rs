//! Verifier::run/capture/commit host scheduling. Real graph resources contain
//! the full native layer producers; this controller never substitutes prompt
//! GEMM arithmetic or per-token forward calls for a verification window.
use super::{
    Context, DeviceBuffer, Error, LogitRows, LogprobReadout, MappedAllocation, MappedRouteOperands, OriginalCapture,
    OriginalVerifyBank, OriginalVerifyDiag, OriginalVerifyGeometry, OriginalVerifyGraphResources,
    OriginalVerifyProfile, OriginalVerifyRearm, OriginalVerifyRow, OriginalVerifyWindow, Result, RouteRowSpan, combine,
    diag, handle, logpos_topk_from_environment, poison, transport, window_plan, write_window_logprobs, zero,
};
#[cfg(test)]
use super::{OriginalGraphResources, OriginalVerifyGdnJournal, profile_stamp_words};
use crate::OriginalNativeHeadGraphResources;
use crate::{
    NativeHeadSampling, NativeHeadSelection, OriginalCapturePolicy, OriginalEventKind, OriginalGpuEvent,
    OriginalGpuGraph, OriginalGpuStream, OriginalStreamKind,
};
use std::io::Write;
use std::time::{Duration, Instant};
/// CPU source callback receives borrowed actual mapped layer rows. No tensor or
/// source certificate is minted; Root keeps descriptor/cache owners through it.
pub struct OriginalVerifyCpuRows<'a> {
    pub layer: usize,
    pub group: usize,
    pub first_row: usize,
    pub activation: &'a [f32],
    pub ids: &'a [i32],
    pub route_weights: &'a [f32],
}
/// Borrowed real mapped destination; CPU writes it directly before M publication.
/// This cannot escape the actual group callback or publish flags independently.
/// `layer`, `group`, `groups` and `ring` name the doorbell this callback serves; the GPU plan of the group
/// (`publish_gpu_plan`, original_verify_gpu_plan.rs) is published through the same sink.
pub struct OriginalVerifyCpuSink<'a, 'ctx> {
    pub(super) bank: &'a mut OriginalVerifyBank<'ctx>,
    pub(super) first: usize,
    pub(super) rows: usize,
    pub(super) layer: usize,
    pub(super) group: usize,
    pub(super) groups: usize,
    pub(super) ring: u32,
}
/// The draft window `OriginalVerifier::run` verifies: its tokens, the position of the first token, and the
/// per-layer-embedding rows (`ple`, `tokens.len() * 2560` floats) when the model has a PLE block.
#[derive(Clone, Copy, Debug)]
pub struct OriginalVerifyWindowTokens<'a> {
    pub tokens: &'a [i32],
    pub position: usize,
    pub ple: Option<&'a [f32]>,
}
pub struct OriginalVerifyWindowResult {
    pub selection: NativeHeadSelection,
    pub generation: u64,
    pub first_position: usize,
    pub rows: usize,
}
pub struct OriginalVerifier<'ctx, R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>> {
    bank: Option<OriginalVerifyBank<'ctx>>,
    compute: Option<OriginalGpuStream<'ctx>>,
    copy: Option<OriginalGpuStream<'ctx>>,
    window: [Option<OriginalGpuGraph<'ctx, R>>; 8],
    commit: Option<OriginalGpuGraph<'ctx, R>>,
    event: Option<OriginalGpuEvent<'ctx>>,
    split: bool,
    groups: [usize; 8],
    commit_pending: bool,
    window_ready: bool,
    active: bool,
    failed: bool,
    windows: u64,
    commits: u64,
    resource_keys: Option<(usize, usize)>,
    completed_generation: Option<u64>,
    completed_ids: [i32; 8],
    registration: Option<diag::Registration>,
    released: bool,
    profile: OriginalVerifyProfile,
    test_stall: u64,
}

#[path = "original_verify_schedule/commit_sync_forced.rs"]
mod commit_sync_forced;
#[allow(unused_imports)]
use commit_sync_forced::commit_sync_forced;
#[path = "original_verify_schedule/original_verifier.rs"]
mod original_verifier;
#[path = "original_verify_schedule/verifier_commit_window_lifecycle.rs"]
mod verifier_commit_window_lifecycle;
#[path = "original_verify_schedule/verifier_logits_diagnostics_close.rs"]
mod verifier_logits_diagnostics_close;
#[path = "original_verify_schedule/verifier_park_rearm.rs"]
mod verifier_park_rearm;
#[path = "original_verify_schedule/window_phases.rs"]
mod window_phases;
