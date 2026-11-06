//! Five fixed transport roles, leased by the actual current FFN source.
use super::contract::{Error, Result, TokenLayer};
use super::gr::ResidualReady;
use super::moe_route::{map_driver_error, validate_activation, validate_logits};
use crate::model_binding::qwen4exp_input::{BindingIdentity, GrRole};
use leleka_cuda_driver::{Bf16ProjectionShape, Context, DeviceBuffer};
use std::{
    cell::{Cell, RefMut},
    rc::Rc,
};

const EXTENTS: [usize; 5] = [10240, 2048, 2048, 40, 40];
const MATRIX_BYTES: usize = 512 * 2560 * 2;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
const RESERVE: usize = 128 * 1024 * 1024;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) const ROUTER_BYTES: usize = 14416;

// Numeric storage has no model certificate. Only the outer authenticated loan
// can expose its products to the model. The test child can compare real buffers.
struct RouterBuffers<'ctx> {
    context: &'ctx Context<'ctx>,
    slots: [Option<DeviceBuffer<'ctx>>; 5],
    failed: Rc<Cell<bool>>,
}
impl<'ctx> RouterBuffers<'ctx> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn new(context: &'ctx Context<'ctx>, failed: Rc<Cell<bool>>) -> Result<Self> {
        if failed.get() || context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        let needed = ROUTER_BYTES.checked_add(RESERVE).ok_or(Error::Overflow)?;
        if context
            .allocated_bytes()
            .checked_add(needed)
            .is_none_or(|n| n > context.budget_bytes())
        {
            return Err(Error::InputAllocation);
        }
        let (free, _) = context.memory_info().map_err(|error| {
            failed.set(true);
            map_driver_error(error)
        })?;
        if free < needed {
            return Err(Error::InputAllocation);
        }
        let mut result = Self {
            context,
            slots: std::array::from_fn(|_| None),
            failed,
        };
        for (index, bytes) in EXTENTS.into_iter().enumerate() {
            match context.allocate(bytes) {
                Ok(buffer) => result.slots[index] = Some(buffer),
                Err(error) => {
                    if context.is_poisoned() {
                        result.failed.set(true);
                    }
                    let primary = map_driver_error(error);
                    let _ = result.close();
                    return Err(primary);
                }
            }
        }
        Ok(result)
    }
    fn check(&self) -> Result<()> {
        if self.failed.get() || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        if self
            .slots
            .iter()
            .zip(EXTENTS)
            .any(|(b, n)| b.as_ref().is_none_or(|b| b.len() != n))
        {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    fn project(&mut self, matrix: &DeviceBuffer<'_>, activation: &[f32]) -> Result<[f32; 512]> {
        self.check()?;
        validate_activation(activation)?;
        if matrix.len() != MATRIX_BYTES {
            return Err(Error::InvalidDimension);
        }
        let mut input_bytes = [0u8; 10240];
        for (bytes, value) in input_bytes
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(activation)
        {
            *bytes = value.to_bits().to_le_bytes();
        }
        let operation = (|| -> Result<[f32; 512]> {
            let [input, output, _, _, _] = &mut self.slots;
            let input = input.as_mut().ok_or(Error::IdentityMismatch)?;
            let output = output.as_mut().ok_or(Error::IdentityMismatch)?;
            input.copy_from(&input_bytes).map_err(map_driver_error)?;
            self.context
                .bf16_f32(
                    matrix,
                    input,
                    output,
                    Bf16ProjectionShape {
                        rows: 512,
                        columns: 2560,
                    },
                )
                .map_err(map_driver_error)?;
            let mut bytes = [0u8; 2048];
            output.copy_to(&mut bytes).map_err(map_driver_error)?;
            Ok(std::array::from_fn(|i| {
                f32::from_le_bytes(
                    bytes[i * 4..i * 4 + 4]
                        .try_into()
                        .expect("fixed router output"),
                )
            }))
        })();
        if operation.as_ref().err() == Some(&Error::CudaExecution) || self.context.is_poisoned() {
            self.failed.set(true);
        }
        let values = operation?;
        // Numerical refusal leaves reusable buffers healthy; the next call fully
        // overwrites every producer role before it reads that role.
        validate_logits(&values)?;
        Ok(values)
    }
    fn route(&mut self, values: &[f32; 512]) -> Result<([i32; 10], [f32; 10])> {
        self.check()?;
        validate_logits(values)?;
        let mut logits_bytes = [0u8; 2048];
        for (bytes, value) in logits_bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            *bytes = value.to_ne_bytes();
        }
        let operation = (|| -> Result<([i32; 10], [f32; 10])> {
            let [_, _, input, ids, weights] = &mut self.slots;
            let input = input.as_mut().ok_or(Error::IdentityMismatch)?;
            let ids = ids.as_mut().ok_or(Error::IdentityMismatch)?;
            let weights = weights.as_mut().ok_or(Error::IdentityMismatch)?;
            input.copy_from(&logits_bytes).map_err(map_driver_error)?;
            self.context
                .qwen_route_top10(input, ids, weights)
                .map_err(map_driver_error)?;
            let mut ids_bytes = [0u8; 40];
            let mut weights_bytes = [0u8; 40];
            ids.copy_to(&mut ids_bytes).map_err(map_driver_error)?;
            weights
                .copy_to(&mut weights_bytes)
                .map_err(map_driver_error)?;
            Ok((
                std::array::from_fn(|i| {
                    i32::from_ne_bytes(
                        ids_bytes[i * 4..i * 4 + 4]
                            .try_into()
                            .expect("fixed ID extent"),
                    )
                }),
                std::array::from_fn(|i| {
                    f32::from_ne_bytes(
                        weights_bytes[i * 4..i * 4 + 4]
                            .try_into()
                            .expect("fixed weight extent"),
                    )
                }),
            ))
        })();
        if operation.as_ref().err() == Some(&Error::CudaExecution) || self.context.is_poisoned() {
            self.failed.set(true);
        }
        operation
    }
    fn drain(&mut self) -> Result<()> {
        let mut primary = self.failed.get().then_some(Error::CudaExecution);
        for slot in self.slots.iter_mut().rev() {
            if let Some(buffer) = slot.take()
                && let Err(error) = buffer.release()
            {
                self.failed.set(true);
                primary.get_or_insert(map_driver_error(error));
            }
        }
        primary.map_or(Ok(()), Err)
    }
    fn close(mut self) -> Result<()> {
        self.drain()
    }
}
impl Drop for RouterBuffers<'_> {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}

pub(super) struct RouterScratch<'ctx> {
    binding: BindingIdentity,
    buffers: RouterBuffers<'ctx>,
    generation: u64,
    completed: u64,
}
pub(super) struct RouterLease<'loan, 'ctx> {
    slot: RefMut<'loan, RouterScratch<'ctx>>,
    matrix: &'loan DeviceBuffer<'ctx>,
    source: &'loan ResidualReady,
    identity: TokenLayer,
    generation: u64,
    next_completed: u64,
    projected: Option<[f32; 512]>,
    routed: bool,
}
impl<'ctx> RouterScratch<'ctx> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn new(
        binding: BindingIdentity,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        Ok(Self {
            binding,
            buffers: RouterBuffers::new(context, failed)?,
            generation: 0,
            completed: 0,
        })
    }
    pub(super) fn lease<'loan>(
        mut slot: RefMut<'loan, Self>,
        binding: &BindingIdentity,
        context: &Context<'_>,
        source: &'loan ResidualReady,
        matrix: &'loan DeviceBuffer<'ctx>,
    ) -> Result<RouterLease<'loan, 'ctx>> {
        slot.buffers.check()?;
        if !slot.binding.matches(binding) || !std::ptr::eq(slot.buffers.context, context) {
            return Err(Error::IdentityMismatch);
        }
        let identity = source.identity();
        if identity.layer().get() >= 48 {
            return Err(Error::InvalidLayer);
        }
        source.validate_origin(binding, GrRole::Ffn(identity.layer().get()))?;
        validate_activation(source.mixed())?;
        if matrix.len() != MATRIX_BYTES {
            return Err(Error::InvalidDimension);
        }
        let generation = slot.generation.checked_add(1).ok_or(Error::Overflow)?;
        let next_completed = slot.completed.checked_add(1).ok_or(Error::Overflow)?;
        slot.generation = generation;
        Ok(RouterLease {
            slot,
            matrix,
            source,
            identity,
            generation,
            next_completed,
            projected: None,
            routed: false,
        })
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn completed(&self) -> u64 {
        self.completed
    }
    pub(super) fn close(self) -> Result<()> {
        self.buffers.close()
    }
}
impl RouterLease<'_, '_> {
    fn check(&self) -> Result<()> {
        self.slot.buffers.check()?;
        if self.slot.generation != self.generation || self.source.identity() != self.identity {
            return Err(Error::IdentityMismatch);
        }
        self.source
            .validate_origin(&self.slot.binding, GrRole::Ffn(self.identity.layer().get()))
    }
    pub(super) fn project(&mut self) -> Result<[f32; 512]> {
        self.check()?;
        if self.projected.is_some() || self.routed {
            return Err(Error::IdentityMismatch);
        }
        let values = self
            .slot
            .buffers
            .project(self.matrix, self.source.mixed())?;
        self.projected = Some(values);
        Ok(values)
    }
    pub(super) fn route(&mut self, values: &[f32; 512]) -> Result<([i32; 10], [f32; 10])> {
        self.check()?;
        if self.routed
            || self.projected.as_ref().is_none_or(|old| {
                old.iter()
                    .zip(values)
                    .any(|(a, b)| a.to_bits() != b.to_bits())
            })
        {
            return Err(Error::IdentityMismatch);
        }
        let result = self.slot.buffers.route(values)?;
        self.routed = true;
        Ok(result)
    }
    pub(super) fn complete(&mut self) -> Result<()> {
        self.check()?;
        if !self.routed || self.slot.completed.checked_add(1) != Some(self.next_completed) {
            return Err(Error::IdentityMismatch);
        }
        self.slot.completed = self.next_completed;
        Ok(())
    }
}

#[cfg(test)]
#[path = "router_scratch_gpu.rs"]
mod gpu;
