//! Artifact-bound selected experts and one independent shared expert.
#![allow(dead_code)]
use super::contract::{Error, LayerId, Result, Stage, TokenLayer};
use super::gr::ResidualReady;
use super::moe_route::RoutedExperts;
use super::moe_weight_cache::{CachedMoeMatrix, MoeWeightCache};
use super::session::QwenStepTxn;
use crate::model_binding::kar_expert_source::{KarExpertSource, KarSourceError};
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, GrRole, InputBindingError, ModelBinding, MoeExpertBlock, MoeExpertSelection,
    MoeExpertWeights, MoeMatrixKind, MoeMatrixRole,
};
use leleka_cuda_driver::{
    Context, DenseFormat, DeviceBuffer, Error as DriverError, ProjectionKind, ProjectionSpec,
    Q5KProjectionShape, Q6KProjectionShape, RoutedFormat, RoutedGateUpQ8,
};
use std::{cell::Cell, rc::Rc};
#[path = "moe_down.rs"]
mod moe_down;
use moe_down::{DownScope, DownSelection, PackedDown, RetainedDown, TransportBuffer};
#[path = "moe_group_chunk.rs"]
mod grouped;
pub(in crate::qwen_forward) use grouped::PreparedMoeRow;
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
impl ExpertReady {
    pub(super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(super) fn output(&self) -> &[f32] {
        &self.values
    }
    pub(super) fn validate_origin(&self, binding: &BindingIdentity) -> Result<()> {
        if !self.binding.matches(binding) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&self.values, N)
    }
    fn from_completed(
        binding: BindingIdentity,
        identity: TokenLayer,
        values: Box<[f32]>,
    ) -> Result<Self> {
        validate_values(&values, N)?;
        Ok(Self {
            binding,
            identity,
            values,
        })
    }
}
pub(crate) struct MoeExpertStage;
impl MoeExpertStage {
    pub(super) fn execute(
        binding: &ModelBinding,
        layer: LayerId,
        route: RoutedExperts,
        input: &ResidualReady,
        txn: &mut QwenStepTxn,
        mut cache: Option<&mut MoeWeightCache<'_>>,
    ) -> Result<ExpertReady> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::Moe,
        );
        txn.validate_binding(&binding.identity())?;
        route.validate_binding(&binding.identity())?;
        route.validate_for(txn.token(), txn.position(), layer)?;
        input.validate_origin(&binding.identity(), GrRole::Ffn(layer.get()))?;
        input
            .identity()
            .validate(txn.token(), txn.position(), layer)?;
        if input.identity() != route.identity() || layer.get() >= binding.layer_count() {
            return Err(Error::IdentityMismatch);
        }
        txn.validate_input(txn.token(), txn.position())?;
        validate_values(input.mixed(), N)?;
        let context = txn.cuda_context()?;
        if let Some(cache) = cache.as_deref_mut() {
            cache.prepare_step(binding, context)?;
        }
        admit_budget(context.allocated_bytes(), context.budget_bytes())?;
        let ids = std::array::from_fn(|i| route.experts()[i].get());
        // All seven descriptors and all ten IDs admitted before CUDA work.
        let weights = binding
            .moe_expert_weights(layer.get(), ids)
            .map_err(binding_error)?;
        if !weights.matches(&binding.identity(), layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        let activation = upload_f32(context, input.mixed())?;
        // One immutable, step-local owner only on the explicitly selected
        // cache path. It never enters the weight cache or recurrence state.
        let (result, prepared_close) = if let Some(kar) = binding.kar_expert_source() {
            // Routed experts come from the KAR archive and never touch the MMQ
            // weight cache. The serving backend always owns a cache and hands
            // it to every step, so a present cache cannot be a reason to
            // refuse: it is simply not consulted for any expert here (the
            // shared expert takes the uncached path inside the KAR branch).
            (
                execute_cuda_kar(
                    context,
                    binding,
                    &weights,
                    &activation,
                    &route,
                    input.mixed(),
                    (layer.get(), kar),
                ),
                Ok(()),
            )
        } else if cache.is_some() {
            match context.prepare_routed_gate_up_q8(&activation) {
                Ok(prepared) => {
                    let result = execute_cuda(
                        context,
                        binding,
                        &weights,
                        &activation,
                        &route,
                        cache,
                        Some(&prepared),
                    );
                    // Always attempt owner close before releasing its borrowed
                    // activation, including a projection/readback failure.
                    let closed = prepared.close().map_err(driver_error);
                    (result, closed)
                }
                Err(error) => (Err(driver_error(error)), Ok(())),
            }
        } else {
            (
                execute_cuda(context, binding, &weights, &activation, &route, None, None),
                Ok(()),
            )
        };
        let activation_close = activation.release().map_err(driver_error);
        let values = result?;
        prepared_close?;
        activation_close?;
        ExpertReady::from_completed(binding.identity(), route.identity(), values)
    }
}
fn execute_cuda(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    activation: &DeviceBuffer<'_>,
    route: &RoutedExperts,
    mut cache: Option<&mut MoeWeightCache<'_>>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
) -> Result<Box<[f32]>> {
    if let Some(cache) = cache.as_deref_mut() {
        return execute_cuda_cached(
            context, binding, weights, activation, route, cache, prepared,
        );
    }
    let mut parts = Vec::new();
    parts
        .try_reserve_exact(K * N)
        .map_err(|_| Error::InputAllocation)?;
    for slot in 0..K {
        let output = expert_mlp(
            context,
            binding,
            weights,
            MoeExpertSelection::Routed { slot },
            activation,
            cache.as_deref_mut(),
            prepared,
        )?;
        validate_values(&output, N)?;
        parts.extend_from_slice(&output);
    }
    finish_with_parts(context, binding, weights, activation, route, &parts, cache)
}
/// Routed experts from the KAR source, then the unchanged shared expert and
/// combine. Every routed output is checked finite before it is combined.
fn execute_cuda_kar(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    activation: &DeviceBuffer<'_>,
    route: &RoutedExperts,
    host_input: &[f32],
    (layer, kar): (u32, &KarExpertSource),
) -> Result<Box<[f32]>> {
    let mut parts = Vec::new();
    parts
        .try_reserve_exact(K * N)
        .map_err(|_| Error::InputAllocation)?;
    for slot in 0..K {
        let expert = route.experts()[slot].get();
        let output = kar
            .routed_mlp(context, layer, expert, host_input)
            .map_err(kar_error)?;
        validate_values(&output, N)?;
        parts.extend_from_slice(&output);
    }
    finish_with_parts(context, binding, weights, activation, route, &parts, None)
}
fn kar_error(error: KarSourceError) -> Error {
    match error {
        KarSourceError::HostAllocation | KarSourceError::Budget => Error::InputAllocation,
        KarSourceError::Read => Error::InputRead,
        KarSourceError::NonFinite => Error::NonFinite,
        KarSourceError::Unsupported => Error::Unsupported(Stage::MoeExpert),
        KarSourceError::Layout(_) | KarSourceError::Level(_) | KarSourceError::Config(_) => {
            Error::InvalidExpert
        }
        KarSourceError::Open | KarSourceError::Verify => Error::IdentityMismatch,
        KarSourceError::Device(_) => Error::CudaExecution,
    }
}
/// Shared expert, router-weighted combine and readback over already computed
/// routed expert outputs (`parts` is K*N values in router slot order).
fn finish_with_parts(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    activation: &DeviceBuffer<'_>,
    route: &RoutedExperts,
    parts: &[f32],
    mut cache: Option<&mut MoeWeightCache<'_>>,
) -> Result<Box<[f32]>> {
    let shared = expert_mlp(
        context,
        binding,
        weights,
        MoeExpertSelection::Shared,
        activation,
        cache.as_deref_mut(),
        None,
    )?;
    let shared_input = upload_f32(context, &shared)?;
    let owned_scalar;
    let scalar_weights = match cache {
        Some(cache) => {
            owned_scalar = None;
            cache.shared_scalar(binding, weights)?
        }
        None => {
            let bytes = binding.moe_shared_scalar(weights).map_err(binding_error)?;
            owned_scalar = Some(upload_bytes(context, &bytes)?);
            owned_scalar.as_ref().ok_or(Error::IdentityMismatch)?
        }
    };
    let mut scalar = context.allocate(4).map_err(driver_error)?;
    context
        .moe_shared_scalar_f32_bf16(activation, scalar_weights, &mut scalar)
        .map_err(driver_error)?;
    let scalar_value = download_f32(&scalar, 1)?;
    if !(0.0..=1.0).contains(&scalar_value[0]) {
        return Err(Error::NonFinite);
    }
    let mut scaled = context.allocate(N * 4).map_err(driver_error)?;
    context
        .moe_shared_scale_f32(&shared_input, &scalar, &mut scaled)
        .map_err(driver_error)?;
    download_f32(&scaled, N)?;
    if let Some(buffer) = owned_scalar {
        buffer.release().map_err(driver_error)?;
    }
    for buffer in [scalar, shared_input] {
        buffer.release().map_err(driver_error)?;
    }
    let parts = upload_f32(context, &parts)?;
    let route_values: [f32; K] = std::array::from_fn(|i| route.weights()[i].get());
    let route_weights = upload_f32(context, &route_values)?;
    let mut output = context.allocate(N * 4).map_err(driver_error)?;
    // Source default DOUBLE accumulation; shared already scalar-scaled.
    context
        .moe_combine_f64(&parts, &route_weights, &scaled, &mut output)
        .map_err(driver_error)?;
    let result = download_f32(&output, N)?;
    for buffer in [output, route_weights, parts, scaled] {
        buffer.release().map_err(driver_error)?;
    }
    Ok(result)
}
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
impl<'ctx> ActualSlotPacket<'ctx> {
    fn validate(&self, origin: &Rc<DownOrigin>, binding: &ModelBinding,
        identity: TokenLayer) -> Result<()> {
        if !Rc::ptr_eq(&self.origin, origin)
            || !self.origin.binding.matches(&binding.identity())
            || self.origin.identity != identity
        { return Err(Error::IdentityMismatch); }
        Ok(())
    }
}
impl<'ctx> ActualDown<'ctx> {
    fn take(
        self,
        origin: &Rc<DownOrigin>,
        binding: &ModelBinding,
        identity: TokenLayer,
        selection: MoeExpertSelection,
    ) -> Result<RetainedDown<'ctx>> {
        if !Rc::ptr_eq(&self.origin, origin)
            || !self.origin.binding.matches(&binding.identity())
            || self.origin.identity != identity
            || self.selection != selection
        {
            return Err(Error::IdentityMismatch);
        }
        validate_values(self.output.values(), N)?;
        Ok(self.output)
    }
}
#[allow(clippy::too_many_arguments)]
fn execute_cuda_cached(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    activation: &DeviceBuffer<'_>,
    route: &RoutedExperts,
    cache: &mut MoeWeightCache<'_>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
) -> Result<Box<[f32]>> {
    cache.validate(binding, context)?;
    route.validate_binding(&binding.identity())?;
    if !weights.matches(&binding.identity(), route.identity().layer().get()) {
        return Err(Error::IdentityMismatch);
    }
    let origin = Rc::new(DownOrigin {
        binding: binding.identity(),
        identity: route.identity(),
    });
    let failed = Rc::new(Cell::new(false));
    let scope = DownScope::new(context, Rc::clone(&failed));
    let mut parts = None;
    let mut shared = None;
    let mut scalar = None;
    let mut scaled = None;
    let mut route_weights = None;
    let result = (|| {
        // Charge the single destination before any cache miss/eviction, so
        // the existing Context-aware room policy accounts for its lifetime.
        parts = Some(PackedDown::new(&scope)?);
        for slot in 0..K {
            let selection = MoeExpertSelection::Routed { slot };
            let down = cached_mlp_down(
                context, binding, weights, selection, activation, cache, prepared, &scope, &origin,
            )?;
            parts.as_mut().ok_or(Error::IdentityMismatch)?.pack(
                &scope,
                down.take(&origin, binding, route.identity(), selection)?,
            )?;
        }
        let selection = MoeExpertSelection::Shared;
        shared = Some(
            cached_mlp_down(
                context, binding, weights, selection, activation, cache, None, &scope, &origin,
            )?
            .take(&origin, binding, route.identity(), selection)?,
        );
        let scalar_weights = cache.shared_scalar(binding, weights)?;
        scalar = Some(scope.shared_scalar(activation, scalar_weights)?);
        scaled = Some(
            shared
                .take()
                .ok_or(Error::IdentityMismatch)?
                .scale(&scope, scalar.as_ref().ok_or(Error::IdentityMismatch)?)?,
        );
        scalar.take().ok_or(Error::IdentityMismatch)?.close()?;
        let route_values: [f32; K] = std::array::from_fn(|i| route.weights()[i].get());
        route_weights = Some(scope.upload(&route_values)?);
        parts.as_ref().ok_or(Error::IdentityMismatch)?.combine(
            &scope,
            route_weights
                .as_ref()
                .ok_or(Error::IdentityMismatch)?
                .buffer()?,
            scaled.as_ref().ok_or(Error::IdentityMismatch)?,
        )
    })();
    scope.record(&result);
    // Attempt every partial owner explicitly before selecting a primary.
    let shared_close = shared.map_or(Ok(()), |owner| owner.close());
    let scalar_close = scalar.map_or(Ok(()), |owner| owner.close());
    let weights_close = route_weights.map_or(Ok(()), |owner| owner.close());
    let parts_close = parts.map_or(Ok(()), |owner| owner.close());
    let scaled_close = scaled.map_or(Ok(()), |owner| owner.close());
    // Preserve the primary numeric error while fencing future cache use.
    if failed.get() {
        cache.note_transport_failure();
    }
    let values = result?;
    shared_close?;
    scalar_close?;
    weights_close?;
    parts_close?;
    scaled_close?;
    Ok(values)
}
#[allow(clippy::too_many_arguments)]
fn cached_mlp_down<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    activation: &DeviceBuffer<'_>,
    cache: &mut MoeWeightCache<'_>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
    scope: &DownScope<'ctx>,
    origin: &Rc<DownOrigin>,
) -> Result<ActualDown<'ctx>> {
    if !origin.binding.matches(&binding.identity())
        || !weights.matches(&binding.identity(), origin.identity.layer().get())
    {
        return Err(Error::IdentityMismatch);
    }
    let gate = cached_gate_up_scoped(
        context,
        binding,
        weights,
        selection,
        MoeMatrixRole::Gate,
        activation,
        cache,
        prepared,
        scope,
    )?;
    let up = match cached_gate_up_scoped(
        context,
        binding,
        weights,
        selection,
        MoeMatrixRole::Up,
        activation,
        cache,
        prepared,
        scope,
    ) {
        Ok(up) => up,
        Err(primary) => {
            let _ = gate.close();
            return Err(primary);
        }
    };
    let mut hidden = match scope.allocate(FF * 4) {
        Ok(hidden) => hidden,
        Err(primary) => {
            let _ = gate.close();
            let _ = up.close();
            return Err(primary);
        }
    };
    let result = (|| {
        let swiglu = context
            .moe_swiglu_f32(gate.buffer()?, up.buffer()?, hidden.buffer_mut()?)
            .map_err(driver_error);
        scope.record(&swiglu);
        swiglu?;
        let readback = download_f32(hidden.buffer()?, FF);
        scope.record(&readback);
        readback?;
        cache.validate(binding, context)?;
        let (columns, rows) = weights
            .shape(selection, MoeMatrixRole::Down)
            .map_err(binding_error)?;
        let kind = weights
            .kind(selection, MoeMatrixRole::Down)
            .map_err(binding_error)?;
        if columns != FF || rows != N {
            return Err(Error::InvalidDimension);
        }
        let matrix = cache.matrix(binding, weights, selection, MoeMatrixRole::Down)?;
        let numeric_selection = match selection {
            MoeExpertSelection::Routed { slot } => DownSelection::Routed(slot),
            MoeExpertSelection::Shared => DownSelection::Shared,
        };
        scope.project(numeric_selection, |output| {
            launch_cached_projection(
                context,
                kind,
                matrix,
                hidden.buffer()?,
                output,
                rows,
                columns,
            )
        })
    })();
    scope.record(&result);
    let gate_close = gate.close();
    let up_close = up.close();
    let hidden_close = hidden.close();
    let output = result?;
    gate_close?;
    up_close?;
    hidden_close?;
    Ok(ActualDown {
        origin: Rc::clone(origin),
        selection,
        output,
    })
}
#[allow(clippy::too_many_arguments)]
fn cached_gate_up_scoped<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    role: MoeMatrixRole,
    activation: &DeviceBuffer<'_>,
    cache: &mut MoeWeightCache<'_>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
    scope: &DownScope<'ctx>,
) -> Result<TransportBuffer<'ctx>> {
    let (columns, rows) = weights.shape(selection, role).map_err(binding_error)?;
    let kind = weights.kind(selection, role).map_err(binding_error)?;
    if !matches!(role, MoeMatrixRole::Gate | MoeMatrixRole::Up) || rows != FF || columns != N {
        return Err(Error::InvalidDimension);
    }
    cache.validate(binding, context)?;
    let matrix = cache.matrix(binding, weights, selection, role)?;
    let mut output = scope.allocate(FF * 4)?;
    let result = (|| {
        if let Some(prepared) = prepared {
            if !matches!(selection, MoeExpertSelection::Routed { .. }) {
                return Err(Error::InvalidDimension);
            }
            let format = match kind {
                MoeMatrixKind::Iq3Xxs => RoutedFormat::IQ3_XXS,
                MoeMatrixKind::Iq3S => RoutedFormat::IQ3_S,
                MoeMatrixKind::Iq2S => RoutedFormat::IQ2_S,
                MoeMatrixKind::RoutedIq4Xs => RoutedFormat::IQ4_XS,
                _ => return Err(Error::Unsupported(Stage::MoeExpert)),
            };
            launch_cached_prepared(context, matrix, prepared, output.buffer_mut()?, format)?;
        } else {
            launch_cached_projection(
                context,
                kind,
                matrix,
                activation,
                output.buffer_mut()?,
                rows,
                columns,
            )?;
        }
        download_f32(output.buffer()?, FF).map(|_| ())
    })();
    scope.record(&result);
    if let Err(primary) = result {
        let _ = output.close();
        return Err(primary);
    }
    Ok(output)
}
fn expert_mlp(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    activation: &DeviceBuffer<'_>,
    mut cache: Option<&mut MoeWeightCache<'_>>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
) -> Result<Box<[f32]>> {
    if let Some(cache) = cache.as_deref_mut() {
        let gate = project_cached_gate_up(
            context,
            binding,
            weights,
            selection,
            MoeMatrixRole::Gate,
            activation,
            cache,
            prepared,
        )?;
        let up = match project_cached_gate_up(
            context,
            binding,
            weights,
            selection,
            MoeMatrixRole::Up,
            activation,
            cache,
            prepared,
        ) {
            Ok(up) => up,
            Err(primary) => {
                let _ = gate.release();
                return Err(primary);
            }
        };
        return finish_cached_mlp(context, gate, up, |hidden| {
            project_matrix(
                context,
                binding,
                weights,
                selection,
                MoeMatrixRole::Down,
                hidden,
                Some(cache),
                None,
            )
        });
    }
    // Genuine uncached diagnostic: keep its original download/reupload chain.
    let gate = project_matrix(
        context,
        binding,
        weights,
        selection,
        MoeMatrixRole::Gate,
        activation,
        cache.as_deref_mut(),
        prepared,
    )?;
    let up = project_matrix(
        context,
        binding,
        weights,
        selection,
        MoeMatrixRole::Up,
        activation,
        cache.as_deref_mut(),
        prepared,
    )?;
    let gate = upload_f32(context, &gate)?;
    let up = upload_f32(context, &up)?;
    let mut hidden = context.allocate(FF * 4).map_err(driver_error)?;
    context
        .moe_swiglu_f32(&gate, &up, &mut hidden)
        .map_err(driver_error)?;
    download_f32(&hidden, FF)?;
    gate.release().map_err(driver_error)?;
    up.release().map_err(driver_error)?;
    let result = project_matrix(
        context,
        binding,
        weights,
        selection,
        MoeMatrixRole::Down,
        &hidden,
        cache,
        None,
    );
    let release = hidden.release().map_err(driver_error);
    match result {
        Err(error) => Err(error),
        Ok(values) => {
            release?;
            Ok(values)
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn project_cached_gate_up<'ctx>(
    context: &'ctx Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    role: MoeMatrixRole,
    activation: &DeviceBuffer<'_>,
    cache: &mut MoeWeightCache<'_>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
) -> Result<DeviceBuffer<'ctx>> {
    let (columns, rows) = weights.shape(selection, role).map_err(binding_error)?;
    let kind = weights.kind(selection, role).map_err(binding_error)?;
    if !matches!(role, MoeMatrixRole::Gate | MoeMatrixRole::Up) || rows != FF || columns != N {
        return Err(Error::InvalidDimension);
    }
    cache.validate(binding, context)?;
    let matrix = cache.matrix(binding, weights, selection, role)?;
    project_retained_gate_up(context, |output| {
        if let Some(prepared) = prepared {
            if !matches!(selection, MoeExpertSelection::Routed { .. }) {
                return Err(Error::InvalidDimension);
            }
            let format = match kind {
                MoeMatrixKind::Iq3Xxs => RoutedFormat::IQ3_XXS,
                MoeMatrixKind::Iq3S => RoutedFormat::IQ3_S,
                MoeMatrixKind::Iq2S => RoutedFormat::IQ2_S,
                MoeMatrixKind::RoutedIq4Xs => RoutedFormat::IQ4_XS,
                _ => return Err(Error::Unsupported(Stage::MoeExpert)),
            };
            launch_cached_prepared(context, matrix, prepared, output, format)
        } else {
            launch_cached_projection(context, kind, matrix, activation, output, rows, columns)
        }
    })
}
// Fixed 640-value projection lifecycle shared by the cached artifact path and
// its real-driver component fixture. Readback admission precedes the next op.
fn project_retained_gate_up<'ctx>(
    context: &'ctx Context<'_>,
    project: impl FnOnce(&mut DeviceBuffer<'ctx>) -> Result<()>,
) -> Result<DeviceBuffer<'ctx>> {
    let mut output = context.allocate(FF * 4).map_err(driver_error)?;
    let result = project(&mut output).and_then(|()| download_f32(&output, FF).map(|_| ()));
    match result {
        Ok(()) => Ok(output),
        Err(primary) => {
            let _ = output.release();
            Err(primary)
        }
    }
}
fn finish_cached_mlp(
    context: &Context<'_>,
    gate: DeviceBuffer<'_>,
    up: DeviceBuffer<'_>,
    down: impl FnOnce(&DeviceBuffer<'_>) -> Result<Box<[f32]>>,
) -> Result<Box<[f32]>> {
    let mut hidden = match context.allocate(FF * 4).map_err(driver_error) {
        Ok(hidden) => hidden,
        Err(primary) => {
            let _ = gate.release();
            let _ = up.release();
            return Err(primary);
        }
    };
    let result = (|| {
        // Original arithmetic, including valid saturated negative-gate zero.
        context
            .moe_swiglu_f32(&gate, &up, &mut hidden)
            .map_err(driver_error)?;
        download_f32(&hidden, FF)?;
        down(&hidden)
    })();
    // Attempt every owned release after the last use; primary work/readback
    // failure wins, and any cleanup failure withholds a completed candidate.
    let gate_close = gate.release().map_err(driver_error);
    let up_close = up.release().map_err(driver_error);
    let hidden_close = hidden.release().map_err(driver_error);
    let values = result?;
    gate_close?;
    up_close?;
    hidden_close?;
    Ok(values)
}
#[allow(clippy::too_many_arguments)]
fn project_matrix(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    role: MoeMatrixRole,
    activation: &DeviceBuffer<'_>,
    cache: Option<&mut MoeWeightCache<'_>>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
) -> Result<Box<[f32]>> {
    let (columns, rows) = weights.shape(selection, role).map_err(binding_error)?;
    let expected_kind = weights.kind(selection, role).map_err(binding_error)?;
    if ![FF, N].contains(&rows) {
        return Err(Error::InvalidDimension);
    }
    let owned;
    let matrix = match cache {
        Some(cache) => {
            owned = None;
            cache.validate(binding, context)?;
            cache.matrix(binding, weights, selection, role)?
        }
        None => {
            let block: MoeExpertBlock = binding
                .moe_expert_block(weights, selection, role, 0, rows)
                .map_err(binding_error)?;
            if block.kind() != expected_kind || block.columns() != columns || block.rows() != rows {
                return Err(Error::InvalidDimension);
            }
            owned = Some(upload_bytes(context, block.bytes())?);
            CachedMoeMatrix::Raw(owned.as_ref().ok_or(Error::IdentityMismatch)?)
        }
    };
    let output_bytes = rows.checked_mul(4).ok_or(Error::Overflow)?;
    let mut output = context.allocate(output_bytes).map_err(driver_error)?;
    let result = (|| {
        if let Some(prepared) = prepared {
            if !matches!(selection, MoeExpertSelection::Routed { .. })
                || !matches!(role, MoeMatrixRole::Gate | MoeMatrixRole::Up)
                || rows != FF
                || columns != N
            {
                return Err(Error::InvalidDimension);
            }
            let format = match expected_kind {
                MoeMatrixKind::Iq3Xxs => RoutedFormat::IQ3_XXS,
                MoeMatrixKind::Iq3S => RoutedFormat::IQ3_S,
                MoeMatrixKind::Iq2S => RoutedFormat::IQ2_S,
                MoeMatrixKind::RoutedIq4Xs => RoutedFormat::IQ4_XS,
                _ => return Err(Error::Unsupported(Stage::MoeExpert)),
            };
            launch_cached_prepared(context, matrix, prepared, &mut output, format)?;
        } else {
            launch_cached_projection(
                context,
                expected_kind,
                matrix,
                activation,
                &mut output,
                rows,
                columns,
            )?;
        }
        download_f32(&output, rows)
    })();
    let output_close = output.release().map_err(driver_error);
    let matrix_close = match owned {
        Some(matrix) => matrix.release().map_err(driver_error),
        None => Ok(()),
    };
    let values = result?;
    output_close?;
    matrix_close?;
    Ok(values)
}
// Retained legacy 64-row transport reference for its original refusal tests.
// Production projects the complete matrix above, without host projection/math.
#[cfg(test)]
fn collect_rows(
    rows: usize,
    mut read: impl FnMut(usize, usize) -> Result<Box<[f32]>>,
) -> Result<Box<[f32]>> {
    if ![FF, N].contains(&rows) {
        return Err(Error::InvalidDimension);
    }
    let mut candidate = Vec::new();
    candidate
        .try_reserve_exact(rows)
        .map_err(|_| Error::InputAllocation)?;
    for first in (0..rows).step_by(TILE) {
        let count = TILE.min(rows - first);
        let values = read(first, count)?;
        validate_values(&values, count)?;
        candidate.extend_from_slice(&values);
    }
    Ok(candidate.into_boxed_slice())
}
fn dual_format_kind(format: leleka_cuda_driver::MmqFormat) -> (MoeMatrixKind, usize, usize) {
    use leleka_cuda_driver::MmqFormat as F;
    match format {
        F::Iq3XxsGateUp => (MoeMatrixKind::Iq3Xxs, FF, N),
        F::Iq2SGateUp => (MoeMatrixKind::Iq2S, FF, N),
        F::Iq3SGateUp => (MoeMatrixKind::Iq3S, FF, N),
        F::Iq4XsGateUp => (MoeMatrixKind::RoutedIq4Xs, FF, N),
        F::Iq4NlGateUp => (MoeMatrixKind::RoutedIq4Nl, FF, N),
        F::Iq4NlDown => (MoeMatrixKind::RoutedIq4Nl, N, FF),
        F::Q2Down => (MoeMatrixKind::Q2_0, N, FF),
    }
}
fn dual_routed_format(format: leleka_cuda_driver::MmqFormat) -> RoutedFormat {
    use leleka_cuda_driver::MmqFormat as F;
    match format {
        F::Iq3XxsGateUp => RoutedFormat::IQ3_XXS,
        F::Iq2SGateUp => RoutedFormat::IQ2_S,
        F::Iq3SGateUp => RoutedFormat::IQ3_S,
        F::Iq4XsGateUp => RoutedFormat::IQ4_XS,
        F::Iq4NlGateUp => RoutedFormat::IQ4_NL,
        F::Iq4NlDown => RoutedFormat::IQ4_NL,
        F::Q2Down => RoutedFormat::Q2_0,
    }
}
#[allow(clippy::too_many_arguments)]
fn launch_cached_projection(
    context: &Context<'_>,
    kind: MoeMatrixKind,
    matrix: CachedMoeMatrix<'_, '_>,
    activation: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
    rows: usize,
    columns: usize,
) -> Result<()> {
    match matrix {
        CachedMoeMatrix::Raw(raw) => {
            launch_projection(context, kind, raw, activation, output, rows, columns)
        }
        CachedMoeMatrix::Dual(format, owner) => {
            if dual_format_kind(format) != (kind, rows, columns) {
                return Err(Error::IdentityMismatch);
            }
            owner.native_q8_1(activation, output).map_err(driver_error)
        }
    }
}
fn launch_cached_prepared(
    context: &Context<'_>,
    matrix: CachedMoeMatrix<'_, '_>,
    prepared: &RoutedGateUpQ8<'_>,
    output: &mut DeviceBuffer<'_>,
    format: RoutedFormat,
) -> Result<()> {
    match matrix {
        CachedMoeMatrix::Raw(raw) => context
            .project_routed_gate_up_prepared(raw, prepared, output, format)
            .map_err(driver_error),
        CachedMoeMatrix::Dual(actual, owner) => {
            if dual_routed_format(actual) != format
                || !matches!(
                    actual,
                    leleka_cuda_driver::MmqFormat::Iq3XxsGateUp
                        | leleka_cuda_driver::MmqFormat::Iq2SGateUp
                        | leleka_cuda_driver::MmqFormat::Iq3SGateUp
                        | leleka_cuda_driver::MmqFormat::Iq4XsGateUp
                        | leleka_cuda_driver::MmqFormat::Iq4NlGateUp
                )
            {
                return Err(Error::IdentityMismatch);
            }
            owner
                .native_gate_up_prepared(prepared, output)
                .map_err(driver_error)
        }
    }
}
fn launch_projection(
    context: &Context<'_>,
    kind: MoeMatrixKind,
    matrix: &DeviceBuffer<'_>,
    activation: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
    rows: usize,
    columns: usize,
) -> Result<()> {
    use MoeMatrixKind as K;
    let projection = match kind {
        K::Q5K => {
            return context
                .q5_k_q8_1(
                    matrix,
                    activation,
                    output,
                    Q5KProjectionShape { rows, columns },
                )
                .map_err(driver_error);
        }
        K::Q6K => {
            return context
                .q6_k_q8_1(
                    matrix,
                    activation,
                    output,
                    Q6KProjectionShape { rows, columns },
                )
                .map_err(driver_error);
        }
        K::Q4K => ProjectionKind::Dense(DenseFormat::Q4_K),
        K::DenseIq4Xs => ProjectionKind::Dense(DenseFormat::IQ4_XS),
        K::Q8_0 => ProjectionKind::Dense(DenseFormat::Q8_0),
        K::DenseIq4Nl => ProjectionKind::Dense(DenseFormat::IQ4_NL),
        K::Iq3Xxs => ProjectionKind::Routed(RoutedFormat::IQ3_XXS),
        K::Iq3S => ProjectionKind::Routed(RoutedFormat::IQ3_S),
        K::Iq2S => ProjectionKind::Routed(RoutedFormat::IQ2_S),
        K::RoutedIq4Xs => ProjectionKind::Routed(RoutedFormat::IQ4_XS),
        K::RoutedIq4Nl => ProjectionKind::Routed(RoutedFormat::IQ4_NL),
        K::Q2_0 => ProjectionKind::Routed(RoutedFormat::Q2_0),
    };
    context
        .project_q8_1(
            matrix,
            activation,
            output,
            ProjectionSpec {
                kind: projection,
                rows,
                columns,
            },
        )
        .map_err(driver_error)
}
fn admit_budget(allocated: usize, budget: usize) -> Result<()> {
    if allocated.checked_add(DEVICE_PEAK).ok_or(Error::Overflow)? > budget {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
fn validate_values(values: &[f32], expected: usize) -> Result<()> {
    if values.len() != expected {
        return Err(Error::InvalidDimension);
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}
fn upload_bytes<'ctx>(context: &'ctx Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'ctx>> {
    let mut buffer = context.allocate(bytes.len()).map_err(driver_error)?;
    buffer.copy_from(bytes).map_err(driver_error)?;
    Ok(buffer)
}
fn upload_f32<'ctx>(context: &'ctx Context<'_>, values: &[f32]) -> Result<DeviceBuffer<'ctx>> {
    validate_values(values, values.len())?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?)
        .map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    upload_bytes(context, &bytes)
}
fn download_f32(buffer: &DeviceBuffer<'_>, count: usize) -> Result<Box<[f32]>> {
    let mut bytes = Vec::new();
    let byte_count = count.checked_mul(4).ok_or(Error::Overflow)?;
    bytes
        .try_reserve_exact(byte_count)
        .map_err(|_| Error::InputAllocation)?;
    bytes.resize(byte_count, 0);
    buffer.copy_to(&mut bytes).map_err(driver_error)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    values.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word)),
    );
    validate_values(&values, count)?;
    Ok(values.into_boxed_slice())
}
fn binding_error(error: InputBindingError) -> Error {
    match error {
        InputBindingError::Allocation => Error::InputAllocation,
        InputBindingError::Read | InputBindingError::Busy => Error::InputRead,
        InputBindingError::NonFinite => Error::NonFinite,
        InputBindingError::UnsupportedKind => Error::Unsupported(Stage::Binding),
        _ => Error::InvalidDimension,
    }
}
fn driver_error(error: DriverError) -> Error {if crate::bringup_trace_enabled()||std::env::var_os("LELEKA_TRACE_DRIVER_ERRORS").is_some(){eprintln!("driver error: {error:?}");}
    match error {
        DriverError::UnsupportedQwenOperation
        | DriverError::UnsupportedProjection
        | DriverError::Disabled
        | DriverError::UnsupportedPlatform
        | DriverError::LibraryUnavailable => Error::Unsupported(Stage::MoeExpert),
        DriverError::BudgetExceeded | DriverError::HostAllocation => Error::InputAllocation,
        DriverError::ContextMismatch => Error::IdentityMismatch,
        DriverError::InvalidQwenShape
        | DriverError::InvalidProjectionShape
        | DriverError::InvalidQ5KProjectionShape
        | DriverError::InvalidQ6KProjectionShape
        | DriverError::InvalidSize
        | DriverError::ShapeMismatch { .. } => Error::InvalidDimension,
        _ => Error::CudaExecution,
    }
}
#[cfg(test)]
#[path = "moe_activation_reuse_gpu.rs"]
mod moe_activation_reuse_gpu;
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn completed_tiles_keep_all_rows_and_late_failure_withholds_candidate() {
        let values = collect_rows(N, |first, count| {
            Ok((first..first + count)
                .map(|i| i as f32)
                .collect::<Vec<_>>()
                .into_boxed_slice())
        })
        .unwrap();
        assert_eq!(values[0], 0.0);
        assert_eq!(values[639], 639.0);
        assert_eq!(values[2559], 2559.0);
        for error in [
            Error::InputRead,
            Error::InputAllocation,
            Error::CudaExecution,
        ] {
            let mut calls = 0;
            let result = collect_rows(N, |first, count| {
                calls += 1;
                if first == 2496 {
                    Err(error)
                } else {
                    Ok(vec![1.0; count].into_boxed_slice())
                }
            });
            assert_eq!(result, Err(error));
            assert_eq!(calls, 40);
        }
        assert_eq!(
            collect_rows(639, |_, _| unreachable!()),
            Err(Error::InvalidDimension)
        );
    }
    #[test]
    fn nonfinite_last_expert_output_refuses_and_signedzero_is_retained() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let result = collect_rows(N, |first, count| {
                let mut values = vec![-0.0; count];
                if first == 2496 {
                    values[63] = bad;
                }
                Ok(values.into_boxed_slice())
            });
            assert_eq!(result, Err(Error::NonFinite));
        }
        let zeros = collect_rows(FF, |_, count| Ok(vec![-0.0; count].into_boxed_slice())).unwrap();
        assert!(zeros.iter().all(|v| v.to_bits() == 0x80000000));
        assert_eq!(admit_budget(1, DEVICE_PEAK + 1), Ok(()));
        assert_eq!(admit_budget(1, DEVICE_PEAK), Err(Error::InputAllocation));
        assert_eq!(admit_budget(usize::MAX, usize::MAX), Err(Error::Overflow));
    }
}
