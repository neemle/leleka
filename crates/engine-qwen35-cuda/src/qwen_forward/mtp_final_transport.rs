//! Closed MTP final chain. Every retained output keeps its original full readback.
use super::super::qsa_index::{download, validate_values};
use super::super::{
    contract::{Error, Result},
    mtp::preflight,
};
use super::{FINAL_PEAK, H, N, STREAMS, driver_error};
use leleka_cuda_driver::{Bf16ProjectionShape, Context, DeviceBuffer};
use std::{cell::Cell, rc::Rc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Streams,
    Block,
    Inject,
    Residual,
    Normalized,
    Down,
    Activated,
    Gates,
    Products,
    Mixed,
}
impl Role {
    fn count(self) -> usize {
        match self {
            Self::Block | Self::Mixed => N,
            Self::Inject => 4,
            Self::Down | Self::Activated => H,
            _ => STREAMS,
        }
    }
}
pub(super) struct Inputs<'a> {
    pub(super) streams: &'a [f32],
    pub(super) block: &'a [f32],
    pub(super) inject: &'a [f32],
}
pub(super) struct Candidate {
    pub(super) streams: Box<[f32]>,
    pub(super) mixed: Box<[f32]>,
}
struct Finite {
    role: Role,
    values: Box<[f32]>,
    invocation: Rc<()>,
}
#[cfg(test)]
type Observations = Vec<(Role, Box<[f32]>)>;
#[cfg(test)]
type ObservedOutput = (Candidate, Observations);

// Exactly ten role slots, all local to this one call. Outputs can only be minted
// by the actual fixed kernel and its matching full finite readback below.
struct Transport<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 10],
    invocation: Rc<()>,
    failed: Rc<Cell<bool>>,
    #[cfg(test)]
    observations: Option<Observations>,
}
impl<'ctx> Transport<'ctx> {
    fn new(context: &'ctx Context<'ctx>, failed: Rc<Cell<bool>>) -> Result<Self> {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        preflight(context, FINAL_PEAK)?;
        Ok(Self {
            context,
            buffers: std::array::from_fn(|_| None),
            invocation: Rc::new(()),
            failed,
            #[cfg(test)]
            observations: None,
        })
    }
    fn note<T>(&self, result: &Result<T>) {
        if matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
    }
    fn allocate(&mut self, role: Role) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        let slot = role as usize;
        if self.buffers[slot].is_some() {
            return Err(Error::IdentityMismatch);
        }
        let result = self.context.allocate(role.count() * 4).map_err(driver_error);
        self.note(&result);
        self.buffers[slot] = Some(result?);
        Ok(())
    }
    fn upload(&mut self, role: Role, values: &[f32]) -> Result<()> {
        if !matches!(role, Role::Streams | Role::Block | Role::Inject) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(values, role.count())?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(role.count() * 4).map_err(|_| Error::InputAllocation)?;
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        self.allocate(role)?;
        let result = self.buffers[role as usize]
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .copy_from(&bytes)
            .map_err(driver_error);
        self.note(&result);
        result
    }
    fn buffer(&self, role: Role) -> Result<&DeviceBuffer<'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        at(&self.buffers, role)
    }
    fn produce(
        &mut self,
        role: Role,
        operation: impl FnOnce(&[Option<DeviceBuffer<'ctx>>], &mut DeviceBuffer<'ctx>) -> Result<()>,
    ) -> Result<Finite> {
        self.allocate(role)?;
        let (inputs, output) = self.buffers.split_at_mut(role as usize);
        let result = operation(inputs, output[0].as_mut().ok_or(Error::IdentityMismatch)?)
            .and_then(|()| download(output[0].as_ref().ok_or(Error::IdentityMismatch)?, role.count()));
        self.note(&result);
        let values = result?;
        self.finite(role, values)
    }
    fn finite(&mut self, role: Role, values: Box<[f32]>) -> Result<Finite> {
        validate_values(&values, role.count())?;
        #[cfg(test)]
        if let Some(observations) = &mut self.observations {
            observations.try_reserve(1).map_err(|_| Error::InputAllocation)?;
            let mut copy = Vec::new();
            copy.try_reserve_exact(values.len()).map_err(|_| Error::InputAllocation)?;
            copy.extend_from_slice(&values);
            observations.push((role, copy.into_boxed_slice()));
        }
        Ok(Finite { role, values, invocation: Rc::clone(&self.invocation) })
    }
    fn validate(&self, finite: &Finite, role: Role) -> Result<()> {
        if finite.role != role || !Rc::ptr_eq(&finite.invocation, &self.invocation) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&finite.values, role.count())?;
        if self.buffer(role)?.len() != role.count() * 4 {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    fn release(&mut self, role: Role) -> Result<()> {
        let result = self.buffers[role as usize].take().map_or(Ok(()), |buffer| buffer.release().map_err(driver_error));
        if result.is_err() {
            self.failed.set(true);
        }
        result
    }
    fn release_all(&mut self, roles: &[Role]) -> Result<()> {
        let mut first = None;
        for &role in roles {
            if let Err(error) = self.release(role) {
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }
    fn close(&mut self) -> Result<()> {
        let mut first = self.failed.get().then_some(Error::CudaExecution);
        for buffer in &mut self.buffers {
            if let Some(buffer) = buffer.take()
                && let Err(error) = buffer.release().map_err(driver_error)
            {
                self.failed.set(true);
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }
    fn finish<T>(mut self, result: Result<T>) -> Result<T> {
        self.note(&result);
        let cleanup = self.close();
        let value = result?;
        cleanup?;
        Ok(value)
    }
}
impl Drop for Transport<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
fn at<'a, 'ctx>(buffers: &'a [Option<DeviceBuffer<'ctx>>], role: Role) -> Result<&'a DeviceBuffer<'ctx>> {
    buffers.get(role as usize).and_then(Option::as_ref).ok_or(Error::IdentityMismatch)
}

pub(super) fn compose(
    context: &Context<'_>,
    matrices: [&DeviceBuffer<'_>; 3],
    gamma: &[f32],
    inputs: Inputs<'_>,
    failed: Rc<Cell<bool>>,
) -> Result<Candidate> {
    validate_values(inputs.streams, STREAMS)?;
    validate_values(inputs.block, N)?;
    validate_values(inputs.inject, 4)?;
    let mut transport = Transport::new(context, failed)?;
    let result = compose_inner(&mut transport, matrices, gamma, inputs);
    transport.finish(result)
}
fn compose_inner(
    transport: &mut Transport<'_>,
    matrices: [&DeviceBuffer<'_>; 3],
    gamma: &[f32],
    inputs: Inputs<'_>,
) -> Result<Candidate> {
    let residual = stage_residual(transport, inputs)?;
    // Same host-gamma finite gate, after original injected-residual readback.
    validate_values(gamma, STREAMS)?;
    stage_normalized(transport, matrices[0])?;
    stage_down(transport, matrices[1])?;
    stage_activated(transport)?;
    stage_gates(transport, matrices[2])?;
    let mixed = stage_mixed(transport)?;
    Ok(Candidate { streams: residual.values, mixed })
}
fn stage_residual(transport: &mut Transport<'_>, inputs: Inputs<'_>) -> Result<Finite> {
    let context = transport.context;
    transport.upload(Role::Streams, inputs.streams)?;
    transport.upload(Role::Block, inputs.block)?;
    transport.upload(Role::Inject, inputs.inject)?;
    let result = transport.produce(Role::Residual, |values, out| {
        context
            .gr_inject_residual_f32(
                at(values, Role::Streams)?,
                at(values, Role::Block)?,
                at(values, Role::Inject)?,
                out,
            )
            .map_err(driver_error)
    });
    let cleanup = transport.release_all(&[Role::Streams, Role::Block, Role::Inject]);
    let residual = result?;
    cleanup?;
    transport.validate(&residual, Role::Residual)?;
    Ok(residual)
}
fn stage_normalized(transport: &mut Transport<'_>, norm: &DeviceBuffer<'_>) -> Result<()> {
    let context = transport.context;
    let normalized = transport.produce(Role::Normalized, |values, out| {
        context.gr_norm_f32(at(values, Role::Residual)?, norm, 1e-6, out).map_err(driver_error)
    });
    let cleanup = transport.release(Role::Residual);
    let normalized = normalized?;
    cleanup?;
    transport.validate(&normalized, Role::Normalized)
}
fn stage_down(transport: &mut Transport<'_>, matrix: &DeviceBuffer<'_>) -> Result<()> {
    let context = transport.context;
    let down = transport.produce(Role::Down, |values, out| {
        context
            .bf16_f32(matrix, at(values, Role::Normalized)?, out, Bf16ProjectionShape { rows: H, columns: STREAMS })
            .map_err(driver_error)
    })?;
    transport.validate(&down, Role::Down)
}
fn stage_activated(transport: &mut Transport<'_>) -> Result<()> {
    let context = transport.context;
    let activated = transport.produce(Role::Activated, |values, out| {
        context.gr_down_silu_hc_f32(at(values, Role::Down)?, out).map_err(driver_error)
    });
    let cleanup = transport.release(Role::Down);
    let activated = activated?;
    cleanup?;
    transport.validate(&activated, Role::Activated)
}
fn stage_gates(transport: &mut Transport<'_>, matrix: &DeviceBuffer<'_>) -> Result<()> {
    let context = transport.context;
    let gates = transport.produce(Role::Gates, |values, out| {
        context
            .bf16_f32(matrix, at(values, Role::Activated)?, out, Bf16ProjectionShape { rows: STREAMS, columns: H })
            .map_err(driver_error)
    });
    let cleanup = transport.release(Role::Activated);
    let gates = gates?;
    cleanup?;
    transport.validate(&gates, Role::Gates)
}
fn stage_mixed(transport: &mut Transport<'_>) -> Result<Box<[f32]>> {
    transport.allocate(Role::Products)?;
    transport.allocate(Role::Mixed)?;
    let result = gate_mean_readback(transport.context, &mut transport.buffers);
    transport.note(&result);
    let (products, mixed) = result?;
    let products = transport.finite(Role::Products, products)?;
    let mixed = transport.finite(Role::Mixed, mixed)?;
    transport.validate(&products, Role::Products)?;
    transport.validate(&mixed, Role::Mixed)?;
    Ok(mixed.values)
}
type GateMean = (Box<[f32]>, Box<[f32]>);
fn gate_mean_readback<'ctx>(context: &Context<'_>, buffers: &mut [Option<DeviceBuffer<'ctx>>; 10]) -> Result<GateMean> {
    let (inputs, output) = buffers.split_at_mut(Role::Products as usize);
    let (products, mixed) = output.split_at_mut(1);
    context
        .gr_gate_mean_final_unfused_f32(
            at(inputs, Role::Normalized)?,
            at(inputs, Role::Gates)?,
            products[0].as_mut().ok_or(Error::IdentityMismatch)?,
            mixed[0].as_mut().ok_or(Error::IdentityMismatch)?,
        )
        .map_err(driver_error)
        .and_then(|()| {
            let products = download(products[0].as_ref().ok_or(Error::IdentityMismatch)?, STREAMS)?;
            let mixed = download(mixed[0].as_ref().ok_or(Error::IdentityMismatch)?, N)?;
            Ok((products, mixed))
        })
}

#[cfg(test)]
fn compose_observed(
    context: &Context<'_>,
    matrices: [&DeviceBuffer<'_>; 3],
    gamma: &[f32],
    inputs: Inputs<'_>,
    failed: Rc<Cell<bool>>,
) -> Result<ObservedOutput> {
    validate_values(inputs.streams, STREAMS)?;
    validate_values(inputs.block, N)?;
    validate_values(inputs.inject, 4)?;
    let mut transport = Transport::new(context, failed)?;
    transport.observations = Some(Vec::new());
    let result = compose_inner(&mut transport, matrices, gamma, inputs);
    let observations = transport.observations.take().ok_or(Error::IdentityMismatch)?;
    let values = transport.finish(result)?;
    Ok((values, observations))
}
#[cfg(test)]
#[path = "mtp_final_transport_gpu.rs"]
mod mtp_final_transport_gpu;
