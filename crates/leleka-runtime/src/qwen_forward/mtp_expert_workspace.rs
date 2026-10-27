//! Explicit integer-cache fixed draft MoE storage; original arithmetic/fences stay.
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
    #[cfg(test)]
    InputScales,
    #[cfg(test)]
    HiddenScales,
}
#[cfg(test)]
type Observations = Vec<(Role, Box<[f32]>)>;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
type ObservedOutput = (Box<[f32]>, Observations);
impl Role {
    fn slot(self) -> Slot {
        match self {
            Self::RoutedGu(..) => Slot::RoutedGu,
            Self::RoutedHidden(..) => Slot::RoutedHidden,
            Self::RoutedDown(..) => Slot::RoutedDown,
            Self::SharedGate => Slot::SharedGate,
            Self::SharedUp => Slot::SharedUp,
            Self::SharedHidden => Slot::SharedHidden,
            Self::SharedDown => Slot::SharedDown,
            Self::Scalar => Slot::Scalar,
            Self::Scaled => Slot::Scaled,
            Self::Combined => Slot::Combined,
            #[cfg(test)]
            Self::Packed => Slot::Packet,
            #[cfg(test)]
            Self::InputScales => Slot::InputScales,
            #[cfg(test)]
            Self::HiddenScales => Slot::HiddenScales,
        }
    }
    fn count(self) -> usize {
        match self {
            Self::RoutedGu(..) => FF * 2,
            Self::RoutedHidden(..) | Self::SharedGate | Self::SharedUp | Self::SharedHidden => FF,
            Self::Scalar => 1,
            #[cfg(test)]
            Self::Packed => K * N,
            #[cfg(test)]
            Self::InputScales => 80,
            #[cfg(test)]
            Self::HiddenScales => 20,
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
struct Transport<'lease, 'ctx> {
    storage: &'lease mut FixedBuffers<'ctx>,
    slots: Vec<Slot>,
    context: &'ctx Context<'ctx>,
    buffers: Vec<Option<DeviceBuffer<'ctx>>>,
    invocation: Rc<()>,
    failed: Rc<Cell<bool>>,
    #[cfg(test)]
    observations: Option<Observations>,
}
impl<'lease, 'ctx> Transport<'lease, 'ctx> {
    fn new(storage: &'lease mut FixedBuffers<'ctx>, failed: Rc<Cell<bool>>) -> Result<Self> {
        let context = storage.context;
        storage.check()?;
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        preflight(context, DEVICE_PEAK)?;
        Ok(Self {
            storage,
            slots: Vec::new(),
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
    fn allocate(&mut self, slot: Slot) -> Result<usize> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        self.buffers
            .try_reserve(1)
            .map_err(|_| Error::InputAllocation)?;
        self.slots
            .try_reserve(1)
            .map_err(|_| Error::InputAllocation)?;
        let result = self.storage.take(slot);
        self.note(&result);
        let index = self.buffers.len();
        self.buffers.push(Some(result?));
        self.slots.push(slot);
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
    fn upload(&mut self, values: &[f32], slot: Slot) -> Result<usize> {
        validate_values(values, values.len())?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?)
            .map_err(|_| Error::InputAllocation)?;
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        if bytes.len() != slot.bytes() {
            return Err(Error::InvalidDimension);
        }
        let index = self.allocate(slot)?;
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
        let index = self.allocate(role.slot())?;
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
        let slot = *self.slots.get(index).ok_or(Error::IdentityMismatch)?;
        let result = buffer.map_or(Ok(()), |buffer| self.storage.put(slot, buffer));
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
        if self.failed.get() || self.context.is_poisoned() {
            self.storage.failed = true;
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
        let q = self.allocate(if hidden { Slot::HiddenQ } else { Slot::InputQ })?;
        let scales = self.allocate(if hidden {
            Slot::HiddenScales
        } else {
            Slot::InputScales
        })?;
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
            let values = download(at(&self.buffers, scales)?, if hidden { 20 } else { 80 })?;
            #[cfg(test)]
            self.observe(
                if hidden {
                    Role::HiddenScales
                } else {
                    Role::InputScales
                },
                &values,
            )?;
            let _ = values;
            Ok(())
        });
        self.note(&result);
        result?;
        Ok((q, scales))
    }
}
impl Drop for Transport<'_, '_> {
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
    transport: &mut Transport<'_, '_>,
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
    transport: &mut Transport<'_, '_>,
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
    transport: &mut Transport<'_, '_>,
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
    fn new(transport: &mut Transport<'_, '_>, ids: [u32; K]) -> Result<Self> {
        for (slot, id) in ids.iter().enumerate() {
            if *id >= 512 || ids[..slot].contains(id) {
                return Err(Error::InvalidExpert);
            }
        }
        Ok(Self {
            index: transport.allocate(Slot::Packet)?,
            invocation: Rc::clone(&transport.invocation),
            ids,
            next: 0,
        })
    }
    fn pack(&mut self, transport: &mut Transport<'_, '_>, down: Finite) -> Result<()> {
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
        transport: &mut Transport<'_, '_>,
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
#[allow(clippy::too_many_arguments)]
fn compose(
    storage: &mut FixedBuffers<'_>,
    bank: &DeviceBuffer<'_>,
    shared_weights: [&DeviceBuffer<'_>; 4],
    mixed: &[f32],
    ids: [u32; K],
    weights: [f32; K],
    failed: Rc<Cell<bool>>,
) -> Result<Box<[f32]>> {
    validate_values(mixed, N)?;
    validate_route(ids.map(|id| i32::try_from(id).unwrap_or(-1)), &weights)?;
    let mut transport = Transport::new(storage, failed)?;
    let result = compose_inner(&mut transport, bank, shared_weights, mixed, ids, weights);
    transport.finish(result)
}
fn compose_inner(
    transport: &mut Transport<'_, '_>,
    bank: &DeviceBuffer<'_>,
    shared_weights: [&DeviceBuffer<'_>; 4],
    mixed: &[f32],
    ids: [u32; K],
    weights: [f32; K],
) -> Result<Box<[f32]>> {
    let input = transport.upload(mixed, Slot::Input)?;
    let mut packed = Packed::new(transport, ids)?;
    let (q, scales) = transport.quantize(input, false)?;
    for (slot, expert) in ids.into_iter().enumerate() {
        let down = routed(transport, bank, slot, expert, q, scales)?;
        packed.pack(transport, down)?;
    }
    transport.release_all(&[q, scales])?;
    let scaled = shared(transport, shared_weights, input)?;
    let route_weights = transport.upload(&weights, Slot::Weights)?;
    let combined = packed.combine(transport, route_weights, &scaled)?;
    transport.validate(&combined, Role::Combined)?;
    Ok(combined.values)
}

use super::super::{mtp::MtpFrame, session::QwenSession};
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding};
const CHARGES: [usize; 17] = [
    10240, 102400, 2720, 320, 5120, 2560, 680, 80, 10240, 2560, 2560, 2560, 10240, 4, 10240, 40,
    10240,
];
pub(in crate::qwen_forward) const ALLOCATED_BYTES: usize = 172804;
#[derive(Clone, Copy)]
#[repr(usize)]
enum Slot {
    Input,
    Packet,
    InputQ,
    InputScales,
    RoutedGu,
    RoutedHidden,
    HiddenQ,
    HiddenScales,
    RoutedDown,
    SharedGate,
    SharedUp,
    SharedHidden,
    SharedDown,
    Scalar,
    Scaled,
    Weights,
    Combined,
}
impl Slot {
    fn bytes(self) -> usize {
        CHARGES[self as usize]
    }
}
// Numeric storage only. Production access requires the enclosing binding/cache
// owner plus real current MtpFrame; test code cannot manufacture those proofs.
struct FixedBuffers<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 17],
    failed: bool,
}
impl<'ctx> FixedBuffers<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        preflight(
            context,
            ALLOCATED_BYTES
                .checked_add(DEVICE_PEAK)
                .ok_or(Error::Overflow)?,
        )?;
        let mut storage = Self {
            context,
            buffers: std::array::from_fn(|_| None),
            failed: false,
        };
        for (index, charge) in CHARGES.into_iter().enumerate() {
            match context.allocate(charge).map_err(moe_driver_error) {
                Ok(buffer) => storage.buffers[index] = Some(buffer),
                Err(primary) => {
                    let _ = storage.close_inner();
                    return Err(primary);
                }
            }
        }
        Ok(storage)
    }
    fn check(&self) -> Result<()> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        for (buffer, charge) in self.buffers.iter().zip(CHARGES) {
            if buffer.as_ref().is_none_or(|b| b.len() != charge) {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    fn take(&mut self, slot: Slot) -> Result<DeviceBuffer<'ctx>> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        self.buffers[slot as usize]
            .take()
            .ok_or(Error::IdentityMismatch)
    }
    fn put(&mut self, slot: Slot, buffer: DeviceBuffer<'ctx>) -> Result<()> {
        if buffer.len() != slot.bytes() || self.buffers[slot as usize].is_some() {
            self.failed = true;
            let _ = buffer.release();
            return Err(Error::IdentityMismatch);
        }
        self.buffers[slot as usize] = Some(buffer);
        Ok(())
    }
    fn close_inner(&mut self) -> Result<()> {
        let mut first = (self.failed || self.context.is_poisoned()).then_some(Error::CudaExecution);
        self.failed = true;
        for slot in &mut self.buffers {
            if let Some(buffer) = slot.take()
                && let Err(error) = buffer.release().map_err(moe_driver_error)
            {
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }
}
impl Drop for FixedBuffers<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
pub(in crate::qwen_forward) struct MtpExpertWorkspace<'ctx> {
    binding: BindingIdentity,
    owner: Rc<()>,
    storage: FixedBuffers<'ctx>,
}
impl<'ctx> MtpExpertWorkspace<'ctx> {
    pub(in crate::qwen_forward) fn new(
        binding: BindingIdentity,
        owner: Rc<()>,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        Ok(Self {
            binding,
            owner,
            storage: FixedBuffers::new(context)?,
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn compose(
        &mut self,
        binding: &ModelBinding,
        owner: &Rc<()>,
        context: &Context<'_>,
        frame: &MtpFrame,
        session: &QwenSession<'_>,
        bank: &DeviceBuffer<'_>,
        shared: [&DeviceBuffer<'_>; 4],
        mixed: &[f32],
        ids: [u32; K],
        weights: [f32; K],
        failed: Rc<Cell<bool>>,
    ) -> Result<Box<[f32]>> {
        frame.validate(binding, session)?;
        if !self.binding.matches(&binding.identity())
            || !Rc::ptr_eq(&self.owner, owner)
            || !std::ptr::eq(self.storage.context, context)
            || !std::ptr::eq(context, session.mtp_context()?)
        {
            return Err(Error::IdentityMismatch);
        }
        self.storage.check()?;
        let result = compose(&mut self.storage, bank, shared, mixed, ids, weights, failed);
        result.and_then(|values| frame.validate(binding, session).map(|()| values))
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.storage.close_inner()
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod fixed_workspace_gpu {
    use super::super::mtp_expert_transport::fixed_reference;
    use super::*;
    use leleka_cuda_driver::Driver;
    const BANK_BYTES: usize = 707_788_800;
    const BLOB_BYTES: usize = 1_382_400;
    const IDS: [u32; K] = [511, 0, 257, 31, 7, 9, 255, 256, 3, 4];
    const ROUTE: [f32; K] = [
        0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.0625, 0.0625, 0.0625, 0.0625,
    ];

    fn exact(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            assert!(a.is_finite() && b.is_finite());
            assert_eq!(a.to_bits(), b.to_bits(), "word{i}");
        }
    }
    fn bytes<'ctx>(ctx: &'ctx Context<'ctx>, values: &[u8]) -> DeviceBuffer<'ctx> {
        let mut out = ctx.allocate(values.len()).unwrap();
        out.copy_from(values).unwrap();
        out
    }
    fn bank_fixture() -> Vec<u8> {
        let mut bank = vec![0; BANK_BYTES];
        let palette = [0xe4, 0x39, 0x4e, 0x93];
        for expert in IDS {
            let base = expert as usize * BLOB_BYTES;
            let blob = &mut bank[base..base + BLOB_BYTES];
            for (rows, columns, codes, scales, chunks) in [
                (1280, 640, 0, 1_228_800, 40),
                (2560, 160, 819_200, 1_331_200, 10),
            ] {
                for row in 0..rows {
                    for col in 0..columns {
                        blob[codes + row * columns + col] =
                            palette[(expert as usize + row * 3 + col * 5 + col / 8) % 4];
                    }
                    for chunk in 0..chunks {
                        // Literal half 2^-10, alternating sign with distinct rows.
                        let half = 0x1400u16
                            | if (row + chunk + expert as usize).is_multiple_of(2) {
                                0
                            } else {
                                0x8000
                            };
                        let at = scales + (row * chunks + chunk) * 2;
                        blob[at..at + 2].copy_from_slice(&half.to_le_bytes());
                    }
                }
            }
        }
        bank
    }
    fn matrix(rows: usize, columns: usize, half: u16, seed: usize) -> Vec<u8> {
        let mut result = Vec::with_capacity(rows * columns / 32 * 34);
        for row in 0..rows {
            for block in 0..columns / 32 {
                result.extend_from_slice(&half.to_le_bytes());
                for lane in 0..32 {
                    result.push((((row + 3 * (block * 32 + lane) + seed) % 11) as i8 - 5) as u8);
                }
            }
        }
        result
    }
    fn scalar_matrix() -> Vec<u8> {
        (0..N)
            .flat_map(|i| {
                let v = ((i % 7) as f32 - 3.) / 1024.;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect()
    }

    fn reference_scales(ctx: &Context<'_>, input: &[f32], hidden: bool) -> Box<[f32]> {
        let mut x = ctx.allocate(input.len() * 4).unwrap();
        let raw: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
        x.copy_from(&raw).unwrap();
        let mut q = ctx.allocate(if hidden { 680 } else { 2720 }).unwrap();
        let mut scales = ctx.allocate(if hidden { 80 } else { 320 }).unwrap();
        if hidden {
            ctx.mtp_quantize_scaled_640(&x, &mut q, &mut scales)
                .unwrap();
        } else {
            ctx.mtp_quantize_scaled_2560(&x, &mut q, &mut scales)
                .unwrap();
        }
        let values = download(&scales, if hidden { 20 } else { 80 }).unwrap();
        scales.release().unwrap();
        q.release().unwrap();
        x.release().unwrap();
        values
    }
    fn run_observed(
        storage: &mut FixedBuffers<'_>,
        bank: &DeviceBuffer<'_>,
        w: [&DeviceBuffer<'_>; 4],
        mixed: &[f32],
    ) -> Result<ObservedOutput> {
        let mut t = Transport::new(storage, Rc::new(Cell::new(false)))?;
        t.observations = Some(Vec::new());
        let result = compose_inner(&mut t, bank, w, mixed, IDS, ROUTE);
        let observed = t.observations.take().ok_or(Error::IdentityMismatch)?;
        t.finish(result.map(|output| (output, observed)))
    }
    #[test]
    #[ignore = "Root sole GPU: one new original-first fixed draft MoE storage proof"]
    fn original_first_fixed_draft_moe_repeat_abort_and_cleanup() {
        assert_eq!(
            std::env::var("LELEKA_STRA169_RUN_FIXED_DRAFT_MOE").as_deref(),
            Ok("yes")
        );
        let driver = Driver::load().unwrap();
        let device = driver.device(0).unwrap();
        let ctx = device.create_context(1024 * 1024 * 1024).unwrap();
        let mut corpus = bank_fixture();
        let mut bank = bytes(&ctx, &corpus);
        let gate = bytes(&ctx, &matrix(FF, N, 0x1400, 1));
        let up = bytes(&ctx, &matrix(FF, N, 0x1400, 3));
        let down = bytes(&ctx, &matrix(N, FF, 0x1400, 5));
        let scalar = bytes(&ctx, &scalar_matrix());
        let w = [&gate, &up, &down, &scalar];
        let base = ctx.allocated_bytes();
        let mut storage = FixedBuffers::new(&ctx).unwrap();
        assert_eq!(ctx.allocated_bytes(), base + ALLOCATED_BYTES);
        assert_eq!(CHARGES.into_iter().sum::<usize>(), ALLOCATED_BYTES);
        let mut words = 0usize;
        for pattern in 0..2 {
            let mixed: Vec<f32> = (0..N)
                .map(|i| ((i * 7 + pattern * 13) % 61) as f32 / 128. - 0.25)
                .collect();
            // Original allocation path and its direct unchanged quantizers FIRST.
            let (expected, original) = fixed_reference(&ctx, &bank, w, &mixed, IDS, ROUTE).unwrap();
            let mut scales = vec![reference_scales(&ctx, &mixed, false)];
            for (role, values) in &original {
                if role.starts_with("RoutedHidden(") {
                    scales.push(reference_scales(&ctx, values, true));
                }
            }
            assert_eq!(original.len(), 38);
            assert_eq!(scales.len(), 11);
            // Dirty every retained current slot; packet must be fully overwritten.
            for b in storage.buffers.iter_mut().flatten() {
                b.copy_from(&vec![0xff; b.len()]).unwrap();
            }
            let (actual, observed) = run_observed(&mut storage, &bank, w, &mixed).unwrap();
            assert_eq!(observed.len(), 49);
            let mut scalepos = 0;
            let mut productpos = 0;
            for (role, values) in &observed {
                if matches!(role, Role::InputScales | Role::HiddenScales) {
                    exact(&scales[scalepos], values);
                    scalepos += 1;
                } else {
                    let (oldrole, oldvalues) = &original[productpos];
                    assert_eq!(*oldrole, format!("{role:?}"));
                    exact(oldvalues, values);
                    productpos += 1;
                }
                words += values.len();
            }
            assert_eq!(scalepos, 11);
            assert_eq!(productpos, 38);
            exact(&expected, &actual);
            words += actual.len();
            assert_eq!(ctx.allocated_bytes(), base + ALLOCATED_BYTES);
        }
        let mixed: Vec<f32> = (0..N).map(|i| (i % 23) as f32 / 256.).collect();
        // Abort after actual Gate/Up readback; no device result can escape.
        {
            let mut t = Transport::new(&mut storage, Rc::new(Cell::new(false))).unwrap();
            let input = t.upload(&mixed, Slot::Input).unwrap();
            let (q, scales) = t.quantize(input, false).unwrap();
            let gu = t
                .produce(Role::RoutedGu(0, IDS[0]), |inputs, out| {
                    ctx.mtp_s2_gate_up_full(&bank, IDS[0], at(inputs, q)?, at(inputs, scales)?, out)
                        .map_err(moe_driver_error)
                })
                .unwrap();
            assert_eq!(
                t.validate(&gu, Role::RoutedGu(1, IDS[1])).err(),
                Some(Error::IdentityMismatch)
            );
            t.release(gu.index).unwrap();
            assert_eq!(
                t.validate(&gu, Role::RoutedGu(0, IDS[0])).err(),
                Some(Error::IdentityMismatch)
            );
            assert_eq!(
                t.finish::<()>(Err(Error::IdentityMismatch)),
                Err(Error::IdentityMismatch)
            );
        }
        storage.check().unwrap();
        // Late actual expert GU nonfinite: both original and fixed must refuse.
        let at = IDS[9] as usize * BLOB_BYTES + 1_228_800 + (1279 * 40 + 39) * 2;
        let saved: [u8; 2] = corpus[at..at + 2].try_into().unwrap();
        corpus[at..at + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
        bank.copy_from(&corpus).unwrap();
        assert_eq!(
            fixed_reference(&ctx, &bank, w, &mixed, IDS, ROUTE).err(),
            Some(Error::NonFinite)
        );
        assert_eq!(
            compose(
                &mut storage,
                &bank,
                w,
                &mixed,
                IDS,
                ROUTE,
                Rc::new(Cell::new(false))
            )
            .err(),
            Some(Error::NonFinite)
        );
        storage.check().unwrap();
        corpus[at..at + 2].copy_from_slice(&saved);
        bank.copy_from(&corpus).unwrap();
        let (expected, _) = fixed_reference(&ctx, &bank, w, &mixed, IDS, ROUTE).unwrap();
        let actual = compose(
            &mut storage,
            &bank,
            w,
            &mixed,
            IDS,
            ROUTE,
            Rc::new(Cell::new(false)),
        )
        .unwrap();
        exact(&expected, &actual);
        words += actual.len();
        let mut bad = mixed.clone();
        bad[N - 1] = f32::NAN;
        assert_eq!(
            compose(
                &mut storage,
                &bank,
                w,
                &bad,
                IDS,
                ROUTE,
                Rc::new(Cell::new(false))
            )
            .err(),
            Some(Error::NonFinite)
        );
        assert_eq!(
            compose(
                &mut storage,
                &bank,
                w,
                &mixed,
                IDS,
                ROUTE,
                Rc::new(Cell::new(true))
            )
            .err(),
            Some(Error::CudaExecution)
        );
        storage.close_inner().unwrap();
        drop(storage);
        scalar.release().unwrap();
        down.release().unwrap();
        up.release().unwrap();
        gate.release().unwrap();
        bank.release().unwrap();
        assert_eq!(ctx.allocated_bytes(), 0);
        ctx.close().unwrap();
        assert_eq!(words, 168242);
        eprintln!(
            "FIXED-DRAFT-MOE words={words} guards=6 allocated=0 production_frame_model_proof=false"
        );
    }
}
