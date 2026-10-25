//! Closed current-invocation MTP expert transport; canonical host checks stay.
use super::{
    DEVICE_PEAK, Error, FF, K, N, Result, download, moe_driver_error, preflight, validate_route,
    validate_values,
};
use leleka_cuda_driver::{Context, DenseFormat, DeviceBuffer, ProjectionKind, ProjectionSpec};
use std::{cell::Cell, rc::Rc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    RoutedGu(usize, u32),
    RoutedHidden(usize, u32),
    RoutedDown(usize, u32),
    SharedGate,
    SharedUp,
    SharedHidden,
    SharedDown,
    Scalar,
    Scaled,
    Combined,
    #[cfg(test)]
    Packed,
}
#[cfg(test)]
type Observations = Vec<(Role, Box<[f32]>)>;
#[cfg(test)]
type ObservedOutput = (Box<[f32]>, Observations);
impl Role {
    fn count(self) -> usize {
        match self {
            Self::RoutedGu(..) => FF * 2,
            Self::RoutedHidden(..) | Self::SharedGate | Self::SharedUp | Self::SharedHidden => FF,
            Self::Scalar => 1,
            #[cfg(test)]
            Self::Packed => K * N,
            _ => N,
        }
    }
}
// An actual allocation and its sole full finite readback are joined by this
// private index, exact role and current invocation owner. No caller constructor.
struct Finite {
    index: usize,
    values: Box<[f32]>,
    role: Role,
    invocation: Rc<()>,
}
struct Transport<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: Vec<Option<DeviceBuffer<'ctx>>>,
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
        preflight(context, DEVICE_PEAK)?;
        Ok(Self {
            context,
            buffers: Vec::new(),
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
    fn allocate(&mut self, bytes: usize) -> Result<usize> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        self.buffers
            .try_reserve(1)
            .map_err(|_| Error::InputAllocation)?;
        let result = self.context.allocate(bytes).map_err(moe_driver_error);
        self.note(&result);
        let index = self.buffers.len();
        self.buffers.push(Some(result?));
        Ok(index)
    }
    fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        self.buffers
            .get(index)
            .and_then(Option::as_ref)
            .ok_or(Error::IdentityMismatch)
    }
    fn upload(&mut self, values: &[f32]) -> Result<usize> {
        validate_values(values, values.len())?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?)
            .map_err(|_| Error::InputAllocation)?;
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let index = self.allocate(bytes.len())?;
        let result = self.buffers[index]
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .copy_from(&bytes)
            .map_err(moe_driver_error);
        self.note(&result);
        result?;
        Ok(index)
    }
    fn produce(
        &mut self,
        role: Role,
        operation: impl FnOnce(&[Option<DeviceBuffer<'ctx>>], &mut DeviceBuffer<'ctx>) -> Result<()>,
    ) -> Result<Finite> {
        let index = self.allocate(role.count() * 4)?;
        let (inputs, output) = self.buffers.split_at_mut(index);
        let result = operation(inputs, output[0].as_mut().ok_or(Error::IdentityMismatch)?)
            .and_then(|()| {
                download(
                    output[0].as_ref().ok_or(Error::IdentityMismatch)?,
                    role.count(),
                )
            });
        self.note(&result);
        let values = result?;
        #[cfg(test)]
        self.observe(role, &values)?;
        Ok(Finite {
            index,
            values,
            role,
            invocation: Rc::clone(&self.invocation),
        })
    }
    #[cfg(test)]
    fn observe(&mut self, role: Role, values: &[f32]) -> Result<()> {
        if let Some(observations) = &mut self.observations {
            observations
                .try_reserve(1)
                .map_err(|_| Error::InputAllocation)?;
            let mut copied = Vec::new();
            copied
                .try_reserve_exact(values.len())
                .map_err(|_| Error::InputAllocation)?;
            copied.extend_from_slice(values);
            observations.push((role, copied.into_boxed_slice()));
        }
        Ok(())
    }
    fn validate(&self, value: &Finite, role: Role) -> Result<usize> {
        if !Rc::ptr_eq(&self.invocation, &value.invocation) || value.role != role {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&value.values, role.count())?;
        if self.buffer(value.index)?.len() != role.count() * 4 {
            return Err(Error::InvalidDimension);
        }
        Ok(value.index)
    }
    fn release(&mut self, index: usize) -> Result<()> {
        let buffer = self
            .buffers
            .get_mut(index)
            .ok_or(Error::IdentityMismatch)?
            .take();
        let result = buffer.map_or(Ok(()), |buffer| buffer.release().map_err(moe_driver_error));
        if result.is_err() {
            self.failed.set(true);
        }
        result
    }
    fn release_all(&mut self, indices: &[usize]) -> Result<()> {
        let mut first = None;
        for &index in indices {
            if let Err(error) = self.release(index) {
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }
    fn close(&mut self) -> Result<()> {
        let mut first = self.failed.get().then_some(Error::CudaExecution);
        for index in 0..self.buffers.len() {
            if let Err(error) = self.release(index) {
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
    // Exact original FP32-scale/half-away quantizers; caller inspects every
    // completed scale before any original grouped dot consumes the pair.
    fn quantize(&mut self, input: usize, hidden: bool) -> Result<(usize, usize)> {
        let q = self.allocate(if hidden { 680 } else { 2720 })?;
        let scales = self.allocate(if hidden { 80 } else { 320 })?;
        let (inputs, outputs) = self.buffers.split_at_mut(q);
        let (quant, scale) = outputs.split_at_mut(1);
        let result = if hidden {
            self.context.mtp_quantize_scaled_640(
                at(inputs, input)?,
                quant[0].as_mut().ok_or(Error::IdentityMismatch)?,
                scale[0].as_mut().ok_or(Error::IdentityMismatch)?,
            )
        } else {
            self.context.mtp_quantize_scaled_2560(
                at(inputs, input)?,
                quant[0].as_mut().ok_or(Error::IdentityMismatch)?,
                scale[0].as_mut().ok_or(Error::IdentityMismatch)?,
            )
        }
        .map_err(moe_driver_error)
        .and_then(|()| {
            download(at(&self.buffers, scales)?, if hidden { 20 } else { 80 }).map(|_| ())
        });
        self.note(&result);
        result?;
        Ok((q, scales))
    }
}
impl Drop for Transport<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
fn at<'a, 'ctx>(
    buffers: &'a [Option<DeviceBuffer<'ctx>>],
    index: usize,
) -> Result<&'a DeviceBuffer<'ctx>> {
    buffers
        .get(index)
        .and_then(Option::as_ref)
        .ok_or(Error::IdentityMismatch)
}
fn routed(
    transport: &mut Transport<'_>,
    bank: &DeviceBuffer<'_>,
    slot: usize,
    expert: u32,
    q: usize,
    scales: usize,
) -> Result<Finite> {
    if slot >= K || expert >= 512 {
        return Err(Error::InvalidExpert);
    }
    let context = transport.context;
    let gateup = transport.produce(Role::RoutedGu(slot, expert), |inputs, out| {
        context
            .mtp_s2_gate_up_full(bank, expert, at(inputs, q)?, at(inputs, scales)?, out)
            .map_err(moe_driver_error)
    })?;
    let gateup_index = transport.validate(&gateup, Role::RoutedGu(slot, expert))?;
    let hidden = transport.produce(Role::RoutedHidden(slot, expert), |inputs, out| {
        context
            .mtp_swiglu_640(at(inputs, gateup_index)?, out)
            .map_err(moe_driver_error)
    })?;
    transport.release(gateup_index)?;
    let hidden_index = transport.validate(&hidden, Role::RoutedHidden(slot, expert))?;
    let (q, scales) = transport.quantize(hidden_index, true)?;
    transport.release(hidden_index)?;
    let result = transport.produce(Role::RoutedDown(slot, expert), |inputs, out| {
        context
            .mtp_s2_down_full(bank, expert, at(inputs, q)?, at(inputs, scales)?, out)
            .map_err(moe_driver_error)
    });
    let cleanup = transport.release_all(&[q, scales]);
    let output = result?;
    cleanup?;
    Ok(output)
}
fn shared_project(
    transport: &mut Transport<'_>,
    role: Role,
    weights: &DeviceBuffer<'_>,
    input: usize,
) -> Result<Finite> {
    let (rows, columns) = match role {
        Role::SharedGate | Role::SharedUp => (FF, N),
        Role::SharedDown => (N, FF),
        _ => return Err(Error::IdentityMismatch),
    };
    let context = transport.context;
    preflight(context, rows * 4 + columns / 32 * 36 + 4)?;
    transport.produce(role, |inputs, out| {
        context
            .project_q8_1(
                weights,
                at(inputs, input)?,
                out,
                ProjectionSpec {
                    rows,
                    columns,
                    kind: ProjectionKind::Dense(DenseFormat::Q8_0),
                },
            )
            .map_err(moe_driver_error)
    })
}
fn shared(
    transport: &mut Transport<'_>,
    weights: [&DeviceBuffer<'_>; 4],
    input: usize,
) -> Result<Finite> {
    let gate = shared_project(transport, Role::SharedGate, weights[0], input)?;
    let up = shared_project(transport, Role::SharedUp, weights[1], input)?;
    let gate_index = transport.validate(&gate, Role::SharedGate)?;
    let up_index = transport.validate(&up, Role::SharedUp)?;
    let context = transport.context;
    let result = transport.produce(Role::SharedHidden, |inputs, out| {
        context
            .moe_swiglu_f32(at(inputs, gate_index)?, at(inputs, up_index)?, out)
            .map_err(moe_driver_error)
    });
    let cleanup = transport.release_all(&[gate_index, up_index]);
    let hidden = result?;
    cleanup?;
    let hidden_index = transport.validate(&hidden, Role::SharedHidden)?;
    let result = shared_project(transport, Role::SharedDown, weights[2], hidden_index);
    let cleanup = transport.release(hidden_index);
    let down = result?;
    cleanup?;
    let down_index = transport.validate(&down, Role::SharedDown)?;
    let scalar = transport.produce(Role::Scalar, |inputs, out| {
        context
            .moe_shared_scalar_f32_bf16(at(inputs, input)?, weights[3], out)
            .map_err(moe_driver_error)
    })?;
    if !(0.0..=1.0).contains(&scalar.values[0]) {
        return Err(Error::NonFinite);
    }
    let scalar_index = transport.validate(&scalar, Role::Scalar)?;
    let result = transport.produce(Role::Scaled, |inputs, out| {
        context
            .moe_shared_scale_f32(at(inputs, down_index)?, at(inputs, scalar_index)?, out)
            .map_err(moe_driver_error)
    });
    let cleanup = transport.release_all(&[down_index, scalar_index]);
    let scaled = result?;
    cleanup?;
    Ok(scaled)
}
struct Packed {
    index: usize,
    invocation: Rc<()>,
    ids: [u32; K],
    next: usize,
}
impl Packed {
    fn new(transport: &mut Transport<'_>, ids: [u32; K]) -> Result<Self> {
        for (slot, id) in ids.iter().enumerate() {
            if *id >= 512 || ids[..slot].contains(id) {
                return Err(Error::InvalidExpert);
            }
        }
        Ok(Self {
            index: transport.allocate(K * N * 4)?,
            invocation: Rc::clone(&transport.invocation),
            ids,
            next: 0,
        })
    }
    fn pack(&mut self, transport: &mut Transport<'_>, down: Finite) -> Result<()> {
        if self.next >= K || !Rc::ptr_eq(&self.invocation, &transport.invocation) {
            return Err(Error::IdentityMismatch);
        }
        let index = transport.validate(&down, Role::RoutedDown(self.next, self.ids[self.next]))?;
        if index <= self.index {
            return Err(Error::IdentityMismatch);
        }
        let (destination, source) = transport.buffers.split_at_mut(index);
        let result = transport
            .context
            .pack_moe_down_f32(
                source[0].as_ref().ok_or(Error::IdentityMismatch)?,
                destination[self.index]
                    .as_mut()
                    .ok_or(Error::IdentityMismatch)?,
                self.next as u32,
            )
            .map_err(moe_driver_error);
        transport.note(&result);
        let cleanup = transport.release(index);
        result?;
        cleanup?;
        self.next += 1;
        Ok(())
    }
    fn combine(
        &self,
        transport: &mut Transport<'_>,
        weights: usize,
        shared: &Finite,
    ) -> Result<Finite> {
        if self.next != K || !Rc::ptr_eq(&self.invocation, &transport.invocation) {
            return Err(Error::IdentityMismatch);
        }
        let shared = transport.validate(shared, Role::Scaled)?;
        #[cfg(test)]
        if transport.observations.is_some() {
            let result = download(transport.buffer(self.index)?, K * N);
            transport.note(&result);
            transport.observe(Role::Packed, &result?)?;
        }
        let context = transport.context;
        transport.produce(Role::Combined, |inputs, out| {
            context
                .moe_combine_f64(
                    at(inputs, self.index)?,
                    at(inputs, weights)?,
                    at(inputs, shared)?,
                    out,
                )
                .map_err(moe_driver_error)
        })
    }
}
pub(super) fn compose(
    context: &Context<'_>,
    bank: &DeviceBuffer<'_>,
    shared_weights: [&DeviceBuffer<'_>; 4],
    mixed: &[f32],
    ids: [u32; K],
    weights: [f32; K],
    failed: Rc<Cell<bool>>,
) -> Result<Box<[f32]>> {
    validate_values(mixed, N)?;
    let signed = ids.map(|id| i32::try_from(id).unwrap_or(-1));
    validate_route(signed, &weights)?;
    let mut transport = Transport::new(context, failed)?;
    let result = compose_inner(&mut transport, bank, shared_weights, mixed, ids, weights);
    transport.finish(result)
}
fn compose_inner(
    transport: &mut Transport<'_>,
    bank: &DeviceBuffer<'_>,
    shared_weights: [&DeviceBuffer<'_>; 4],
    mixed: &[f32],
    ids: [u32; K],
    weights: [f32; K],
) -> Result<Box<[f32]>> {
    let input = transport.upload(mixed)?;
    let mut packed = Packed::new(transport, ids)?;
    let (q, scales) = transport.quantize(input, false)?;
    for (slot, expert) in ids.into_iter().enumerate() {
        let down = routed(transport, bank, slot, expert, q, scales)?;
        packed.pack(transport, down)?;
    }
    transport.release_all(&[q, scales])?;
    let scaled = shared(transport, shared_weights, input)?;
    let route_weights = transport.upload(&weights)?;
    let combined = packed.combine(transport, route_weights, &scaled)?;
    transport.validate(&combined, Role::Combined)?;
    Ok(combined.values)
}
#[cfg(test)]
fn compose_observed(
    context: &Context<'_>,
    bank: &DeviceBuffer<'_>,
    shared_weights: [&DeviceBuffer<'_>; 4],
    mixed: &[f32],
    ids: [u32; K],
    weights: [f32; K],
    failed: Rc<Cell<bool>>,
) -> Result<ObservedOutput> {
    validate_values(mixed, N)?;
    validate_route(ids.map(|id| i32::try_from(id).unwrap_or(-1)), &weights)?;
    let mut transport = Transport::new(context, failed)?;
    transport.observations = Some(Vec::new());
    let result = compose_inner(&mut transport, bank, shared_weights, mixed, ids, weights);
    let observations = transport
        .observations
        .take()
        .ok_or(Error::IdentityMismatch)?;
    let values = transport.finish(result)?;
    Ok((values, observations))
}

#[cfg(test)]
#[path = "mtp_expert_transport_gpu.rs"]
mod mtp_expert_transport_gpu;

// Test-only old allocation path. No serving arithmetic or ownership changes.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) type FixedReference = (Box<[f32]>, Vec<(String, Box<[f32]>)>);
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn fixed_reference(
    context: &Context<'_>,
    bank: &DeviceBuffer<'_>,
    shared: [&DeviceBuffer<'_>; 4],
    mixed: &[f32],
    ids: [u32; K],
    weights: [f32; K],
) -> Result<FixedReference> {
    let (output, observed) = compose_observed(
        context,
        bank,
        shared,
        mixed,
        ids,
        weights,
        Rc::new(Cell::new(false)),
    )?;
    Ok((
        output,
        observed
            .into_iter()
            .map(|(role, values)| (format!("{role:?}"), values))
            .collect(),
    ))
}
