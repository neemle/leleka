//! Artifact-bound selected experts and one independent shared expert.
#![allow(dead_code)]
use super::bound_expert::BoundExpert;
use super::contract::{Error, LayerId, Result, Stage, TokenLayer};
use super::gr::ResidualReady;
use super::moe_route::RoutedExperts;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
use super::moe_weight_cache::SourceMatrix;
use super::moe_weight_cache::{CachedMoeMatrix, MoeWeightCache};
#[allow(unused_imports)]
use super::moe_weight_cache::{MmqChunkRequest, SharedTailRow};
use super::session::QwenStepTxn;
use crate::model_binding::kar_expert_source::{KarExpertSource, KarSourceError};
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, GrRole, InputBindingError, ModelBinding, MoeExpertBlock, MoeExpertSelection, MoeExpertWeights,
    MoeMatrixKind, MoeMatrixRole,
};
use leleka_cuda_driver::{
    Context, DenseFormat, DeviceBuffer, Error as DriverError, ProjectionKind, ProjectionSpec, Q5KProjectionShape,
    Q6KProjectionShape, RoutedFormat, RoutedGateUpQ8,
};
use std::{cell::Cell, rc::Rc};
#[path = "moe_down.rs"]
mod moe_down;
use moe_down::{CompletedCpuRow, DownScope, DownSelection, PackedDown, RetainedDown, TransportBuffer};
#[path = "moe_group_chunk.rs"]
mod grouped;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) use grouped::LoadedArms;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) use grouped::NativePromptFinish;
pub(in crate::qwen_forward) use grouped::{ChunkFfnLayer, PreparedMoeRow};
const N: usize = 2560;
const FF: usize = 640;
const K: usize = 10;
#[cfg(test)]
const TILE: usize = 64;
// Largest complete matrix is shared Down Q8_0 (1740800B). Including the
// original activation, hidden, output and projection scratch/status requires
// at most 1764564B above previously resident allocations on the legacy path.
// Cached Down packing adds at most 102400B + one 10240B retained Down;
// resident matrices remain separately charged and the 2MiB gate is unchanged.
const DEVICE_PEAK: usize = 2 * 1024 * 1024;
pub(super) struct ExpertReady {
    binding: BindingIdentity,
    identity: TokenLayer,
    values: Box<[f32]>,
}
pub(crate) struct MoeExpertStage;
// Provenance cannot be supplied by a downstream caller: one fresh origin is
// created only inside the already validated current execution step.
struct DownOrigin {
    binding: BindingIdentity,
    identity: TokenLayer,
}
struct ActualDown<'ctx> {
    origin: Rc<DownOrigin>,
    selection: MoeExpertSelection,
    output: RetainedDown<'ctx>,
}
// A genuine validated row mints this packet origin once. Grouped copies can
// publish slot coverage only while this exact row/binding remains current.
struct ActualSlotPacket<'ctx> {
    origin: Rc<DownOrigin>,
    packet: moe_down::ResidentPackedDown<'ctx>,
}
#[cfg(test)]
#[path = "moe_activation_reuse_gpu.rs"]
mod moe_activation_reuse_gpu;
#[cfg(test)]
mod tests;

mod expert_step;
pub(in crate::qwen_forward) use expert_step::ExpertRowRequest;
#[allow(unused_imports)]
use expert_step::StepCuda;
#[allow(unused_imports)]
use expert_step::execute_cuda;
#[allow(unused_imports)]
use expert_step::execute_cuda_kar;
#[allow(unused_imports)]
use expert_step::kar_error;
mod cached_expert_run;
#[allow(unused_imports)]
use cached_expert_run::execute_cuda_cached;
#[allow(unused_imports)]
use cached_expert_run::finish_with_parts;
mod scoped_expert_mlp;
#[allow(unused_imports)]
use scoped_expert_mlp::DownProvenance;
#[allow(unused_imports)]
use scoped_expert_mlp::cached_gate_up_scoped;
#[allow(unused_imports)]
use scoped_expert_mlp::cached_mlp_down;
mod expert_mlp_values;
#[allow(unused_imports)]
use expert_mlp_values::expert_mlp;
#[allow(unused_imports)]
use expert_mlp_values::finish_cached_mlp;
#[allow(unused_imports)]
use expert_mlp_values::project_cached_gate_up;
#[allow(unused_imports)]
use expert_mlp_values::project_retained_gate_up;
mod expert_matrix_projection;
#[allow(unused_imports)]
use expert_matrix_projection::admit_budget;
#[cfg(test)]
#[allow(unused_imports)]
use expert_matrix_projection::collect_rows;
#[allow(unused_imports)]
use expert_matrix_projection::dual_format_kind;
#[allow(unused_imports)]
use expert_matrix_projection::dual_routed_format;
#[allow(unused_imports)]
use expert_matrix_projection::launch_cached_prepared;
#[allow(unused_imports)]
use expert_matrix_projection::launch_cached_projection;
#[allow(unused_imports)]
use expert_matrix_projection::launch_projection;
#[allow(unused_imports)]
use expert_matrix_projection::project_matrix;
#[allow(unused_imports)]
use expert_matrix_projection::{DeclaredMatrix, ExpertActivation, ExpertMatrix, MatrixDims};
mod validate_values_fn;
#[allow(unused_imports)]
use validate_values_fn::binding_error;
#[allow(unused_imports)]
use validate_values_fn::download_f32;
#[allow(unused_imports)]
use validate_values_fn::driver_error;
#[allow(unused_imports)]
use validate_values_fn::upload_bytes;
#[allow(unused_imports)]
use validate_values_fn::upload_f32;
#[allow(unused_imports)]
use validate_values_fn::validate_values;
