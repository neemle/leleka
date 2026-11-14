//! Shared-expert workspace: groups bring-up, composition, and append/teardown, which share the workspace struct.
//! Each part keeps one lifecycle responsibility.

use super::{
    Admission, Arguments, Command, Context, DenseFormat, DeviceBuffer, Error, Kernels, OPERATIONS, Operation, Pair,
    ProjectionDims, ProjectionKind, ProjectionScratch, ProjectionStyle, RESERVE, Result, SIZES, SharedExpertWeights,
    SharedExpertWorkspace, SharedTailCompletion, TOTAL, admission, append_finite, append_projection, combine, ffi,
    first_refusal, qwen_ffi, registered, staging, status_spans,
};

mod shared_expert_workspace_append_close;
mod shared_expert_workspace_bring_up;
mod shared_expert_workspace_compose;
mod shared_phases;
