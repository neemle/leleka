//! Fixed GR admission seam. CUDA math candidates live in gr_fixed.ptx; the
//! stage stays closed until qualified dispatch and intermediate validation land.
#![allow(dead_code)]

use super::contract::{Dimension, Error, LayerId, Result, Stage, TokenLayer};
use super::dense_weight_cache::DenseWeightCache;
use super::input::PleReady;
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, GrRole, GrWeights, InputBindingError, ModelBinding,
};
use leleka_cuda_driver::{Context, DeviceBuffer, Error as DriverError};
use std::{
    cell::{Cell, RefMut},
    rc::Rc,
};

// Complete worst-case device charge: both BF16 matrices, norm and residual,
// every disjoint intermediate, injection matrix, and four injection scalars.
const READ_DEVICE_BYTES: usize =
    2 * 10240 * 320 * 2 + 5 * 10240 * 4 + 2 * 320 * 4 + 2560 * 4 + 4 * 10240 * 2 + 4 * 4;

// Closed diagnostic labels contain no tensor, request or artifact data.
#[derive(Debug)]
enum GrPhase {
    Inputs,
    Weights,
    Norm,
    Down,
    Silu,
    Up,
    GateProducts,
    GateMixed,
    InjectProjection,
}

fn diagnose<T>(phase: GrPhase, result: Result<T>) -> Result<T> {
    result.inspect_err(|error| {
        use std::io::Write;
        // Preserve the real error even when stderr is unavailable.
        let _ = writeln!(
            std::io::stderr().lock(),
            "leleka-gr phase={phase:?} error={error:?}"
        );
    })
}

/// Only the three fixed failure sites below use existing finite readbacks.
/// This emits two aggregate extrema, never elements or extra CUDA readbacks.
fn diagnose_extrema<T>(phase: GrPhase, result: Result<T>, finite_input: &[f32]) -> Result<T> {
    result.inspect_err(|error| {
        use std::io::Write;
        let min = finite_input.iter().copied().fold(f32::INFINITY, f32::min);
        let max = finite_input
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let _ = writeln!(
            std::io::stderr().lock(),
            "leleka-gr phase={phase:?} error={error:?} input_min={min} input_max={max}"
        );
    })
}

struct ReadCandidate {
    mixed: Box<[f32]>,
    inject: Option<[f32; 4]>,
}

// One eagerly charged actor-owned slot. It is immutable while leased to a
// GR read and is fully overwritten before the next lease can use its bytes.
pub(super) struct GrScratch<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    residual: Option<DeviceBuffer<'ctx>>,
    failed: Rc<Cell<bool>>,
}
impl<'ctx> GrScratch<'ctx> {
    pub(super) fn new(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        Self::new_identity(binding.identity(), context, failed)
    }
    fn new_identity(
        binding: BindingIdentity,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        admit_budget(context, 40960 + 128 * 1024 * 1024)?;
        let residual = context.allocate(40960).map_err(driver_error)?;
        Ok(Self {
            binding,
            context,
            residual: Some(residual),
            failed,
        })
    }
    fn buffer(&self, context: &Context<'_>) -> Result<&DeviceBuffer<'ctx>> {
        if !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        let buffer = self.residual.as_ref().ok_or(Error::CudaExecution)?;
        if buffer.len() != 40960 {
            return Err(Error::InvalidDimension);
        }
        Ok(buffer)
    }
    fn write(
        &mut self,
        binding: &BindingIdentity,
        context: &Context<'_>,
        streams: &[f32],
    ) -> Result<()> {
        if !self.binding.matches(binding) {
            return Err(Error::IdentityMismatch);
        }
        self.buffer(context)?;
        validate_streams(streams)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(40960)
            .map_err(|_| Error::InputAllocation)?;
        for value in streams {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let result = self
            .residual
            .as_mut()
            .ok_or(Error::CudaExecution)?
            .copy_from(&bytes)
            .map_err(driver_error);
        if result.is_err() {
            self.failed.set(true);
        }
        result
    }
    pub(super) fn close(mut self) -> Result<()> {
        let prior = if self.failed.get() {
            Err(Error::CudaExecution)
        } else {
            Ok(())
        };
        let result = self
            .residual
            .take()
            .map_or(Ok(()), |buffer| buffer.release().map_err(driver_error));
        if result.is_err() {
            self.failed.set(true);
        }
        prior?;
        result
    }
}

// The host capability stays unchanged for every downstream stage. The private
// exclusive lease couples its exact original bytes to one matching injection.
pub(super) struct GrRead<'cache, 'ctx> {
    ready: ResidualReady,
    scratch: Option<RefMut<'cache, GrScratch<'ctx>>>,
    injected: bool,
}
impl GrRead<'_, '_> {
    pub(super) fn ready(&self) -> &ResidualReady {
        &self.ready
    }
    pub(super) fn finish(self, result: Result<InjectedResidual>) -> Result<InjectedResidual> {
        if result.is_ok() && !self.injected {
            return Err(Error::IdentityMismatch);
        }
        if let Some(scratch) = &self.scratch
            && result
                .as_ref()
                .is_err_and(|error| *error == Error::CudaExecution)
        {
            scratch.failed.set(true);
        }
        // Ending the exclusive lease releases no allocation. The eager slot
        // remains charged until actor close, including failed/poisoned cases.
        result
    }
}

pub(super) struct ResidualReady {
    identity: TokenLayer,
    binding: BindingIdentity,
    role: GrRole,
    streams: Box<[f32]>,
    mixed: Box<[f32]>,
    inject: [f32; 4],
}

impl ResidualReady {
    pub(super) fn validate_origin(&self, binding: &BindingIdentity, role: GrRole) -> Result<()> {
        if !self.binding.matches(binding) || self.role != role {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(super) fn streams(&self) -> &[f32] {
        &self.streams
    }
    pub(super) fn mixed(&self) -> &[f32] {
        &self.mixed
    }
}

pub(super) struct InjectedResidual {
    identity: TokenLayer,
    binding: BindingIdentity,
    role: GrRole,
    streams: Box<[f32]>,
}
impl InjectedResidual {
    fn from_candidates(
        identity: TokenLayer,
        binding: BindingIdentity,
        role: GrRole,
        streams: Box<[f32]>,
    ) -> Result<Self> {
        if !matches!(role, GrRole::Attention(layer) | GrRole::Ffn(layer) if layer == identity.layer().get())
        {
            return Err(Error::IdentityMismatch);
        }
        validate_streams(&streams)?;
        Ok(Self {
            identity,
            binding,
            role,
            streams,
        })
    }
    pub(super) fn validate_origin(&self, binding: &BindingIdentity, role: GrRole) -> Result<()> {
        if !self.binding.matches(binding) || self.role != role {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(super) fn streams(&self) -> &[f32] {
        &self.streams
    }
}

pub(crate) struct GrStage;

impl GrStage {
    pub(super) fn apply<'cache, 'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        txn: &mut QwenStepTxn,
        cache: Option<&'cache DenseWeightCache<'ctx>>,
    ) -> Result<GrRead<'cache, 'ctx>> {
        txn.validate_binding(&binding.identity())?;
        validate_layer(layer, binding.layer_count())?;
        let input = txn.input()?;
        txn.validate_input(input.token(), input.position())?;
        txn.validate_binding(input.binding_identity())?;
        // This entry consumes the initial embedding capability. Later layers
        // must consume an injected residual from their preceding FFN stage.
        if layer.get() != 0 {
            return Err(Error::IdentityMismatch);
        }
        let identity = TokenLayer::new(input.token(), input.position(), layer);
        Self::read(
            binding,
            GrRole::Attention(layer.get()),
            identity,
            input.streams().values(),
            txn,
            cache,
        )
    }

    pub(super) fn read_ffn<'cache, 'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
        cache: Option<&'cache DenseWeightCache<'ctx>>,
    ) -> Result<GrRead<'cache, 'ctx>> {
        residual.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        residual
            .identity
            .validate(txn.token(), txn.position(), layer)?;
        Self::read(
            binding,
            GrRole::Ffn(layer.get()),
            residual.identity,
            residual.streams(),
            txn,
            cache,
        )
    }

    pub(super) fn read_attention<'cache, 'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
        cache: Option<&'cache DenseWeightCache<'ctx>>,
    ) -> Result<GrRead<'cache, 'ctx>> {
        validate_layer(layer, binding.layer_count())?;
        // Layer one must consume the PLE producer's updated streams. Using
        // the previous FFN residual here would silently omit the PLE block.
        if layer.get() == 1 {
            return Err(Error::IdentityMismatch);
        }
        let previous = layer.get().checked_sub(1).ok_or(Error::IdentityMismatch)?;
        residual.validate_origin(&binding.identity(), GrRole::Ffn(previous))?;
        let previous_layer = LayerId::new(
            u64::from(previous),
            Dimension::new(u64::from(binding.layer_count()))?,
        )?;
        residual
            .identity
            .validate(txn.token(), txn.position(), previous_layer)?;
        Self::read(
            binding,
            GrRole::Attention(layer.get()),
            TokenLayer::new(txn.token(), txn.position(), layer),
            residual.streams(),
            txn,
            cache,
        )
    }

    pub(super) fn read_attention_after_ple<'cache, 'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        ple: &PleReady,
        txn: &mut QwenStepTxn,
        cache: Option<&'cache DenseWeightCache<'ctx>>,
    ) -> Result<GrRead<'cache, 'ctx>> {
        txn.validate_binding(&binding.identity())?;
        validate_layer(layer, binding.layer_count())?;
        if layer.get() != 1 {
            return Err(Error::IdentityMismatch);
        }
        ple.validate_origin(&binding.identity())?;
        ple.identity()
            .validate(txn.token(), txn.position(), layer)?;
        Self::read(
            binding,
            GrRole::Attention(1),
            ple.identity(),
            ple.streams(),
            txn,
            cache,
        )
    }

    fn read<'cache, 'ctx>(
        binding: &ModelBinding,
        role: GrRole,
        identity: TokenLayer,
        streams: &[f32],
        txn: &mut QwenStepTxn,
        cache: Option<&'cache DenseWeightCache<'ctx>>,
    ) -> Result<GrRead<'cache, 'ctx>> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(identity.token(), identity.position())?;
        validate_layer(identity.layer(), binding.layer_count())?;
        diagnose(GrPhase::Inputs, validate_streams(streams))?;
        let context = txn.cuda_context()?;
        admit_budget(context, READ_DEVICE_BYTES)?;
        let resident = cache.map(|c| c.gr(binding, role)).transpose()?;
        let weights = if let Some(r) = resident {
            r.weights.clone()
        } else {
            std::rc::Rc::new(diagnose(
                GrPhase::Weights,
                binding.gr_weights(role).map_err(binding_error),
            )?)
        };
        if !weights.matches(&binding.identity(), role) {
            return Err(Error::IdentityMismatch);
        }
        let gpu = cache
            .zip(resident)
            .map(|(c, r)| c.gr_buffers(r))
            .transpose()?;
        let mut scratch = cache.map(|c| c.gr_scratch(binding, context)).transpose()?;
        let candidate = if let Some(slot) = scratch.as_mut() {
            slot.write(&binding.identity(), context, streams)?;
            read_cached_cuda(
                context,
                weights.epsilon(),
                weights.inject().is_some(),
                slot,
                gpu.ok_or(Error::IdentityMismatch)?,
            )?
        } else {
            read_cuda(context, &weights, streams, false, gpu)?
        };
        let inject = candidate.inject.ok_or(Error::InvalidDimension)?;
        let mut saved = Vec::new();
        saved
            .try_reserve_exact(streams.len())
            .map_err(|_| Error::InputAllocation)?;
        saved.extend_from_slice(streams);
        Ok(GrRead {
            ready: ResidualReady {
                identity,
                binding: binding.identity(),
                role,
                streams: saved.into_boxed_slice(),
                mixed: candidate.mixed,
                inject,
            },
            scratch,
            injected: false,
        })
    }

    pub(super) fn final_mix(
        binding: &ModelBinding,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<Box<[f32]>> {
        txn.validate_binding(&binding.identity())?;
        let last = binding
            .layer_count()
            .checked_sub(1)
            .ok_or(Error::InvalidDimension)?;
        residual.validate_origin(&binding.identity(), GrRole::Ffn(last))?;
        validate_layer(residual.identity.layer(), binding.layer_count())?;
        residual
            .identity
            .validate(txn.token(), txn.position(), residual.identity.layer())?;
        diagnose(GrPhase::Inputs, validate_streams(residual.streams()))?;
        let context = txn.cuda_context()?;
        admit_budget(context, READ_DEVICE_BYTES)?;
        let resident = cache.map(|c| c.gr(binding, GrRole::Final)).transpose()?;
        let weights = if let Some(r) = resident {
            r.weights.clone()
        } else {
            std::rc::Rc::new(diagnose(
                GrPhase::Weights,
                binding.gr_weights(GrRole::Final).map_err(binding_error),
            )?)
        };
        if !weights.matches(&binding.identity(), GrRole::Final) || weights.inject().is_some() {
            return Err(Error::IdentityMismatch);
        }
        let gpu = cache
            .zip(resident)
            .map(|(c, r)| c.gr_buffers(r))
            .transpose()?;
        let candidate = read_cuda(context, &weights, residual.streams(), true, gpu)?;
        if candidate.inject.is_some() {
            return Err(Error::IdentityMismatch);
        }
        Ok(candidate.mixed)
    }

    pub(super) fn inject(
        binding: &ModelBinding,
        owner: &mut GrRead<'_, '_>,
        block_out: &[f32],
        block_identity: TokenLayer,
        txn: &mut QwenStepTxn,
    ) -> Result<InjectedResidual> {
        if owner.injected {
            return Err(Error::IdentityMismatch);
        }
        let read = &owner.ready;
        txn.validate_binding(&binding.identity())?;
        if !read.binding.matches(&binding.identity())
            || !matches!(read.role, GrRole::Attention(layer) | GrRole::Ffn(layer) if layer == read.identity.layer().get())
        {
            return Err(Error::IdentityMismatch);
        }
        read.identity
            .validate(txn.token(), txn.position(), read.identity.layer())?;
        if block_identity != read.identity {
            return Err(Error::IdentityMismatch);
        }
        validate_values(block_out, 2560)?;
        validate_streams(&read.streams)?;
        validate_values(&read.inject, 4)?;
        let context = txn.cuda_context()?;
        owner.injected = true;
        if let Some(scratch) = owner.scratch.as_ref() {
            if !scratch.binding.matches(&read.binding) {
                return Err(Error::IdentityMismatch);
            }
            scratch.buffer(context)?;
            let read = &owner.ready;
            let values = inject_cached_cuda(context, scratch, block_out, &read.inject)?;
            return InjectedResidual::from_candidates(
                read.identity,
                read.binding.clone(),
                read.role,
                values,
            );
        }
        admit_budget(context, 2 * 40960 + 10240 + 16)?;
        let residual = upload_f32(context, &read.streams)?;
        let output = upload_f32(context, block_out)?;
        let inject = upload_f32(context, &read.inject)?;
        let mut candidate = context.allocate(40960).map_err(driver_error)?;
        context
            .gr_inject_residual_f32(&residual, &output, &inject, &mut candidate)
            .map_err(driver_error)?;
        let values = download_f32(&candidate, 10240)?;
        for buffer in [candidate, inject, output, residual] {
            buffer.release().map_err(driver_error)?;
        }
        InjectedResidual::from_candidates(read.identity, read.binding.clone(), read.role, values)
    }
}

fn read_cuda(
    context: &Context<'_>,
    weights: &GrWeights,
    streams: &[f32],
    final_mix: bool,
    resident: Option<[Option<&DeviceBuffer<'_>>; 4]>,
) -> Result<ReadCandidate> {
    let residual = upload_f32(context, streams)?;
    let gamma_owned = if resident.is_none() {
        Some(upload_f32(context, weights.norm())?)
    } else {
        None
    };
    let down_owned = if resident.is_none() {
        Some(upload_bf16(context, weights.down())?)
    } else {
        None
    };
    let up_owned = if resident.is_none() {
        Some(upload_bf16(context, weights.up())?)
    } else {
        None
    };
    let gamma = resident
        .and_then(|v| v[0])
        .or(gamma_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let down_weights = resident
        .and_then(|v| v[1])
        .or(down_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let up_weights = resident
        .and_then(|v| v[2])
        .or(up_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let mut xn = context.allocate(40960).map_err(driver_error)?;
    let mut down = context.allocate(1280).map_err(driver_error)?;
    let mut activated = context.allocate(1280).map_err(driver_error)?;
    let mut gates = context.allocate(40960).map_err(driver_error)?;
    let mut products = context.allocate(40960).map_err(driver_error)?;
    let mut mixed = context.allocate(10240).map_err(driver_error)?;
    diagnose(
        GrPhase::Norm,
        context
            .gr_norm_f32(&residual, gamma, weights.epsilon(), &mut xn)
            .map_err(driver_error),
    )?;
    let xn_values = diagnose(GrPhase::Norm, download_f32(&xn, 10240))?;
    diagnose(
        GrPhase::Down,
        context
            .gr_down_projection_bf16_f32(down_weights, &xn, &mut down)
            .map_err(driver_error),
    )?;
    let down_values = diagnose(GrPhase::Down, download_f32(&down, 320))?;
    diagnose_extrema(
        GrPhase::Silu,
        context
            .gr_down_silu_hc_f32(&down, &mut activated)
            .map_err(driver_error),
        &down_values,
    )?;
    diagnose_extrema(GrPhase::Silu, download_f32(&activated, 320), &down_values)?;
    drop(down_values);
    diagnose(
        GrPhase::Up,
        context
            .gr_up_projection_bf16_f32(up_weights, &activated, &mut gates)
            .map_err(driver_error),
    )?;
    let gate_values = diagnose(GrPhase::Up, download_f32(&gates, 10240))?;
    if final_mix {
        diagnose_extrema(
            GrPhase::GateProducts,
            context
                .gr_gate_mean_final_unfused_f32(&xn, &gates, &mut products, &mut mixed)
                .map_err(driver_error),
            &gate_values,
        )?;
    } else {
        diagnose_extrema(
            GrPhase::GateProducts,
            context
                .gr_gate_mean_layer_fused_f32(&xn, &gates, &mut products, &mut mixed)
                .map_err(driver_error),
            &gate_values,
        )?;
    }
    diagnose_extrema(
        GrPhase::GateProducts,
        download_f32(&products, 10240),
        &gate_values,
    )?;
    drop(gate_values);
    let mixed_values = diagnose(GrPhase::GateMixed, download_f32(&mixed, 2560))?;
    let inject_values = if let Some(values) = weights.inject() {
        if final_mix {
            return Err(Error::IdentityMismatch);
        }
        let owned = if resident.is_none() {
            Some(upload_bf16(context, values)?)
        } else {
            None
        };
        let matrix = resident
            .and_then(|v| v[3])
            .or(owned.as_ref())
            .ok_or(Error::IdentityMismatch)?;
        let mut output = context.allocate(16).map_err(driver_error)?;
        diagnose_extrema(
            GrPhase::InjectProjection,
            context
                .gr_inject_projection_bf16_f32(matrix, &xn, &mut output)
                .map_err(driver_error),
            &xn_values,
        )?;
        let values = diagnose_extrema(
            GrPhase::InjectProjection,
            download_f32(&output, 4),
            &xn_values,
        )?;
        let result = Some(
            values
                .as_ref()
                .try_into()
                .map_err(|_| Error::InvalidDimension)?,
        );
        output.release().map_err(driver_error)?;
        if let Some(v) = owned {
            v.release().map_err(driver_error)?;
        }
        result
    } else {
        None
    };
    drop(xn_values);
    // Successful publication includes confirmed explicit resource teardown.
    for buffer in [mixed, products, gates, activated, down, xn, residual] {
        buffer.release().map_err(driver_error)?;
    }
    for v in [gamma_owned, down_owned, up_owned].into_iter().flatten() {
        v.release().map_err(driver_error)?;
    }
    Ok(ReadCandidate {
        mixed: mixed_values,
        inject: inject_values,
    })
}

fn read_cached_cuda(
    context: &Context<'_>,
    epsilon: f32,
    inject_present: bool,
    scratch: &GrScratch<'_>,
    resident: [Option<&DeviceBuffer<'_>>; 4],
) -> Result<ReadCandidate> {
    let gamma = resident[0].ok_or(Error::IdentityMismatch)?;
    let down_weights = resident[1].ok_or(Error::IdentityMismatch)?;
    let up_weights = resident[2].ok_or(Error::IdentityMismatch)?;
    let (mut xn, mut down, mut activated, mut gates, mut products, mut mixed, mut output) =
        (None, None, None, None, None, None, None);
    let result: Result<ReadCandidate> = (|| {
        xn = Some(context.allocate(40960).map_err(driver_error)?);
        down = Some(context.allocate(1280).map_err(driver_error)?);
        activated = Some(context.allocate(1280).map_err(driver_error)?);
        gates = Some(context.allocate(40960).map_err(driver_error)?);
        products = Some(context.allocate(40960).map_err(driver_error)?);
        mixed = Some(context.allocate(10240).map_err(driver_error)?);
        diagnose(
            GrPhase::Norm,
            context
                .gr_norm_f32(
                    scratch.buffer(context)?,
                    gamma,
                    epsilon,
                    xn.as_mut().ok_or(Error::CudaExecution)?,
                )
                .map_err(driver_error),
        )?;
        let xn_values = diagnose(
            GrPhase::Norm,
            download_f32(xn.as_ref().ok_or(Error::CudaExecution)?, 10240),
        )?;
        diagnose(
            GrPhase::Down,
            context
                .gr_down_projection_bf16_f32(
                    down_weights,
                    xn.as_ref().ok_or(Error::CudaExecution)?,
                    down.as_mut().ok_or(Error::CudaExecution)?,
                )
                .map_err(driver_error),
        )?;
        let down_values = diagnose(
            GrPhase::Down,
            download_f32(down.as_ref().ok_or(Error::CudaExecution)?, 320),
        )?;
        diagnose_extrema(
            GrPhase::Silu,
            context
                .gr_down_silu_hc_f32(
                    down.as_ref().ok_or(Error::CudaExecution)?,
                    activated.as_mut().ok_or(Error::CudaExecution)?,
                )
                .map_err(driver_error),
            &down_values,
        )?;
        diagnose_extrema(
            GrPhase::Silu,
            download_f32(activated.as_ref().ok_or(Error::CudaExecution)?, 320),
            &down_values,
        )?;
        drop(down_values);
        diagnose(
            GrPhase::Up,
            context
                .gr_up_projection_bf16_f32(
                    up_weights,
                    activated.as_ref().ok_or(Error::CudaExecution)?,
                    gates.as_mut().ok_or(Error::CudaExecution)?,
                )
                .map_err(driver_error),
        )?;
        let gate_values = diagnose(
            GrPhase::Up,
            download_f32(gates.as_ref().ok_or(Error::CudaExecution)?, 10240),
        )?;
        diagnose_extrema(
            GrPhase::GateProducts,
            context
                .gr_gate_mean_layer_fused_f32(
                    xn.as_ref().ok_or(Error::CudaExecution)?,
                    gates.as_ref().ok_or(Error::CudaExecution)?,
                    products.as_mut().ok_or(Error::CudaExecution)?,
                    mixed.as_mut().ok_or(Error::CudaExecution)?,
                )
                .map_err(driver_error),
            &gate_values,
        )?;
        diagnose_extrema(
            GrPhase::GateProducts,
            download_f32(products.as_ref().ok_or(Error::CudaExecution)?, 10240),
            &gate_values,
        )?;
        drop(gate_values);
        let mixed_values = diagnose(
            GrPhase::GateMixed,
            download_f32(mixed.as_ref().ok_or(Error::CudaExecution)?, 2560),
        )?;
        let inject_values = if inject_present {
            let matrix = resident[3].ok_or(Error::IdentityMismatch)?;
            output = Some(context.allocate(16).map_err(driver_error)?);
            diagnose_extrema(
                GrPhase::InjectProjection,
                context
                    .gr_inject_projection_bf16_f32(
                        matrix,
                        xn.as_ref().ok_or(Error::CudaExecution)?,
                        output.as_mut().ok_or(Error::CudaExecution)?,
                    )
                    .map_err(driver_error),
                &xn_values,
            )?;
            let values = diagnose_extrema(
                GrPhase::InjectProjection,
                download_f32(output.as_ref().ok_or(Error::CudaExecution)?, 4),
                &xn_values,
            )?;
            Some(
                values
                    .as_ref()
                    .try_into()
                    .map_err(|_| Error::InvalidDimension)?,
            )
        } else {
            None
        };
        Ok(ReadCandidate {
            mixed: mixed_values,
            inject: inject_values,
        })
    })();
    let cleanup = release_all([output, mixed, products, gates, activated, down, xn]);
    if cleanup.is_err()
        || result
            .as_ref()
            .is_err_and(|error| *error == Error::CudaExecution)
    {
        scratch.failed.set(true);
    }
    let result = result?;
    cleanup?;
    Ok(result)
}

fn inject_cached_cuda(
    context: &Context<'_>,
    scratch: &GrScratch<'_>,
    block_out: &[f32],
    inject_values: &[f32; 4],
) -> Result<Box<[f32]>> {
    // The eager residual is already charged; account only new live buffers.
    admit_budget(context, 40960 + 10240 + 16)?;
    let (mut output, mut inject, mut candidate) = (None, None, None);
    let result: Result<Box<[f32]>> = (|| {
        output = Some(upload_cached_f32(context, block_out, &scratch.failed)?);
        inject = Some(upload_cached_f32(context, inject_values, &scratch.failed)?);
        candidate = Some(context.allocate(40960).map_err(driver_error)?);
        context
            .gr_inject_residual_f32(
                scratch.buffer(context)?,
                output.as_ref().ok_or(Error::CudaExecution)?,
                inject.as_ref().ok_or(Error::CudaExecution)?,
                candidate.as_mut().ok_or(Error::CudaExecution)?,
            )
            .map_err(driver_error)?;
        download_f32(candidate.as_ref().ok_or(Error::CudaExecution)?, 10240)
    })();
    let cleanup = release_all([candidate, inject, output]);
    if cleanup.is_err()
        || result
            .as_ref()
            .is_err_and(|error| *error == Error::CudaExecution)
    {
        scratch.failed.set(true);
    }
    let result = result?;
    cleanup?;
    Ok(result)
}

fn upload_cached_f32<'ctx>(
    context: &'ctx Context<'_>,
    values: &[f32],
    failed: &Cell<bool>,
) -> Result<DeviceBuffer<'ctx>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?)
        .map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut buffer = context.allocate(bytes.len()).map_err(driver_error)?;
    let copy = buffer.copy_from(&bytes).map_err(driver_error);
    if let Err(primary) = copy {
        failed.set(true);
        let _ = buffer.release();
        return Err(primary);
    }
    Ok(buffer)
}

fn release_all<const N: usize>(buffers: [Option<DeviceBuffer<'_>>; N]) -> Result<()> {
    let mut first = Ok(());
    for buffer in buffers.into_iter().flatten() {
        let result = buffer.release().map_err(driver_error);
        if first.is_ok() {
            first = result;
        }
    }
    first
}

fn admit_budget(context: &Context<'_>, required: usize) -> Result<()> {
    if context
        .allocated_bytes()
        .checked_add(required)
        .is_none_or(|total| total > context.budget_bytes())
    {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
fn upload_f32<'ctx>(context: &'ctx Context<'_>, values: &[f32]) -> Result<DeviceBuffer<'ctx>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?)
        .map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut buffer = context.allocate(bytes.len()).map_err(driver_error)?;
    buffer.copy_from(&bytes).map_err(driver_error)?;
    Ok(buffer)
}
fn upload_bf16<'ctx>(context: &'ctx Context<'_>, values: &[u16]) -> Result<DeviceBuffer<'ctx>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().checked_mul(2).ok_or(Error::Overflow)?)
        .map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut buffer = context.allocate(bytes.len()).map_err(driver_error)?;
    buffer.copy_from(&bytes).map_err(driver_error)?;
    Ok(buffer)
}
fn download_f32(buffer: &DeviceBuffer<'_>, count: usize) -> Result<Box<[f32]>> {
    let byte_count = count.checked_mul(4).ok_or(Error::Overflow)?;
    let mut bytes = Vec::new();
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
            .map(|chunk| f32::from_le_bytes(*chunk)),
    );
    validate_values(&values, count)?;
    Ok(values.into_boxed_slice())
}
fn driver_error(error: DriverError) -> Error {
    match error {
        DriverError::UnsupportedQwenOperation
        | DriverError::Disabled
        | DriverError::UnsupportedPlatform
        | DriverError::LibraryUnavailable => Error::Unsupported(Stage::Gr),
        DriverError::BudgetExceeded | DriverError::HostAllocation => Error::InputAllocation,
        DriverError::ContextMismatch => Error::IdentityMismatch,
        DriverError::InvalidQwenShape
        | DriverError::InvalidBf16ProjectionShape
        | DriverError::ShapeMismatch { .. }
        | DriverError::InvalidSize => Error::InvalidDimension,
        _ => Error::CudaExecution,
    }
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

fn validate_values(values: &[f32], count: usize) -> Result<()> {
    if values.len() != count {
        return Err(Error::InvalidDimension);
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

fn validate_layer(layer: LayerId, count: u32) -> Result<()> {
    let expected = LayerId::new(u64::from(layer.get()), Dimension::new(u64::from(count))?)?;
    if expected != layer {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
fn validate_streams(values: &[f32]) -> Result<()> {
    validate_values(values, 4 * 2560)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gr_preflight_keeps_all_inputs_unchanged_on_shape_or_numeric_refusal() {
        let mut values = vec![-0.0_f32; 4 * 2560];
        let before: Vec<_> = values.iter().map(|v| v.to_bits()).collect();
        assert_eq!(validate_streams(&values), Ok(()));
        assert_eq!(
            validate_streams(&values[..values.len() - 1]),
            Err(Error::InvalidDimension)
        );
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            before
        );
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            values[10239] = invalid;
            let before: Vec<_> = values.iter().map(|v| v.to_bits()).collect();
            assert_eq!(validate_streams(&values), Err(Error::NonFinite));
            assert_eq!(
                values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                before
            );
        }
    }

    #[test]
    fn gr_layer_identity_cannot_substitute_a_different_verified_extent() {
        let layer = LayerId::new(47, Dimension::new(48).unwrap()).unwrap();
        assert_eq!(validate_layer(layer, 48), Ok(()));
        assert_eq!(validate_layer(layer, 49), Err(Error::IdentityMismatch));
        assert_eq!(validate_layer(layer, 47), Err(Error::InvalidLayer));
        assert_eq!(validate_layer(layer, 0), Err(Error::InvalidDimension));
    }

    fn identity() -> TokenLayer {
        use super::super::contract::{Position, TokenId};
        TokenLayer::new(
            TokenId::new(0, Dimension::new(248_320).unwrap()).unwrap(),
            Position::new(0, Dimension::new(262_144).unwrap()).unwrap(),
            LayerId::new(0, Dimension::new(48).unwrap()).unwrap(),
        )
    }

    #[test]
    fn gr_candidate_quiet_nan_refuses_late_failure_without_stream_publication() {
        let caller = vec![-0.0_f32; 4 * 2560];
        let before: Vec<_> = caller.iter().map(|v| v.to_bits()).collect();
        let mut candidate = vec![1.0_f32; 4 * 2560];
        candidate[10239] = f32::from_bits(0x7fc0_0000);
        assert!(matches!(
            InjectedResidual::from_candidates(
                identity(),
                BindingIdentity::test_identity(),
                GrRole::Attention(0),
                candidate.into_boxed_slice()
            ),
            Err(Error::NonFinite)
        ));
        assert_eq!(
            caller.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            before
        );
        let accepted = InjectedResidual::from_candidates(
            identity(),
            BindingIdentity::test_identity(),
            GrRole::Attention(0),
            caller.into_boxed_slice(),
        )
        .unwrap();
        assert_eq!(
            accepted
                .streams()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            before
        );
        assert_eq!(accepted.identity(), identity());
    }

    #[test]
    fn gr_injected_capability_refuses_cross_model_or_wrong_stage_before_read() {
        let binding = BindingIdentity::test_identity();
        let other = BindingIdentity::test_identity();
        let residual = InjectedResidual::from_candidates(
            identity(),
            binding.clone(),
            GrRole::Attention(0),
            vec![-0.0; 10240].into_boxed_slice(),
        )
        .unwrap();
        assert_eq!(
            residual.validate_origin(&binding, GrRole::Attention(0)),
            Ok(())
        );
        for wrong in [GrRole::Ffn(0), GrRole::Attention(1), GrRole::Final] {
            assert_eq!(
                residual.validate_origin(&binding, wrong),
                Err(Error::IdentityMismatch)
            );
        }
        assert_eq!(
            residual.validate_origin(&other, GrRole::Attention(0)),
            Err(Error::IdentityMismatch)
        );
        for role in [GrRole::Attention(1), GrRole::Ffn(1), GrRole::Final] {
            assert!(matches!(
                InjectedResidual::from_candidates(
                    identity(),
                    binding.clone(),
                    role,
                    vec![0.0; 10240].into_boxed_slice()
                ),
                Err(Error::IdentityMismatch)
            ));
        }
        assert!(residual.streams().iter().all(|v| v.to_bits() == 0x80000000));
    }

    #[test]
    fn gr_candidate_norm_overflow_oracle_distinguishes_masked_finite_zero() {
        // Offline malformed-domain facts, not a per-request CPU norm/reference.
        let large = f32::from_bits(0x7f7f_ffff);
        let square = large.mul_add(large, 0.0);
        assert!(square.is_infinite());
        let masked_native = (1.0 / (square / 2560.0).sqrt()) * large;
        assert_eq!(masked_native.to_bits(), 0);
        assert_eq!(validate_streams(&vec![masked_native; 4 * 2560]), Ok(()));
        assert_eq!(
            validate_streams(&vec![f32::from_bits(0x7fc0_0000); 4 * 2560]),
            Err(Error::NonFinite)
        );
        assert!((1.0_f32 / 0.0_f32.sqrt()).is_infinite());
    }

    #[test]
    fn gr_candidate_postop_overflow_oracles_require_signal_not_masked_success() {
        // exp(100)>F32_MAX while sigmoid(-100) can hide that overflow as +0.
        let exponential = 100.0_f32.exp();
        assert!(exponential.is_infinite());
        assert_eq!((1.0_f32 / (1.0 + exponential)).to_bits(), 0);
        let product = f32::from_bits(0x7e96_7699); // 1e38, individually finite.
        assert!(product.is_finite());
        let sum = product + product + product + product;
        assert!(sum.is_infinite());
        for output in [f32::from_bits(0x7fc0_0000), sum, exponential] {
            assert_eq!(
                validate_streams(&vec![output; 4 * 2560]),
                Err(Error::NonFinite)
            );
        }
    }
}

#[cfg(test)]
#[path = "gr_residual_reuse_gpu.rs"]
mod gr_residual_reuse_gpu;
