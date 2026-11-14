//! The roles of the fixed draft MoE workspace (which routed or shared stage a buffer serves, its slot and element
//! count) and the per-invocation `Transport` that leases buffers from it: upload, produce, finite readback, release.
//! Also runs the original FP32-scale quantizers, whose completed scales are inspected before any grouped dot uses
//! them.

use super::{
    Cell, DEVICE_PEAK, DeviceBuffer, Error, FF, Finite, FixedBuffers, N, Rc, Result, Role, Slot, Transport, at,
    download, moe_driver_error, preflight, validate_values,
};
#[cfg(test)]
use super::K;

impl Role {
    pub(super) fn slot(self) -> Slot {
        match self {
            Self::RoutedGu(..) => Slot::RoutedGu,
            Self::RoutedHidden(..) => Slot::RoutedHidden,
            Self::RoutedDown(..) => Slot::RoutedDown,
            Self::SharedGate => Slot::SharedGate,
            Self::SharedUp => Slot::SharedUp,
            Self::SharedHidden => Slot::SharedHidden,
            Self::SharedDown => Slot::SharedDown,
            other => other.output_slot(),
        }
    }
    // The roles that are neither routed nor a shared expert projection.
    fn output_slot(self) -> Slot {
        match self {
            Self::Scalar => Slot::Scalar,
            Self::Scaled => Slot::Scaled,
            Self::Combined => Slot::Combined,
            #[cfg(test)]
            Self::Packed => Slot::Packet,
            #[cfg(test)]
            Self::InputScales => Slot::InputScales,
            #[cfg(test)]
            Self::HiddenScales => Slot::HiddenScales,
            Self::RoutedGu(..)
            | Self::RoutedHidden(..)
            | Self::RoutedDown(..)
            | Self::SharedGate
            | Self::SharedUp
            | Self::SharedHidden
            | Self::SharedDown => unreachable!("routed and shared roles map in slot"),
        }
    }
    pub(super) fn count(self) -> usize {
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
impl<'lease, 'ctx> Transport<'lease, 'ctx> {
    pub(super) fn new(storage: &'lease mut FixedBuffers<'ctx>, failed: Rc<Cell<bool>>) -> Result<Self> {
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
    pub(super) fn note<T>(&self, result: &Result<T>) {
        if matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
    }
    pub(super) fn allocate(&mut self, slot: Slot) -> Result<usize> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        self.slots.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        let result = self.storage.take(slot);
        self.note(&result);
        let index = self.buffers.len();
        self.buffers.push(Some(result?));
        self.slots.push(slot);
        Ok(index)
    }
    pub(super) fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        self.buffers.get(index).and_then(Option::as_ref).ok_or(Error::IdentityMismatch)
    }
    pub(super) fn upload(&mut self, values: &[f32], slot: Slot) -> Result<usize> {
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
        let result =
            self.buffers[index].as_mut().ok_or(Error::IdentityMismatch)?.copy_from(&bytes).map_err(moe_driver_error);
        self.note(&result);
        result?;
        Ok(index)
    }
    pub(super) fn produce(
        &mut self,
        role: Role,
        operation: impl FnOnce(&[Option<DeviceBuffer<'ctx>>], &mut DeviceBuffer<'ctx>) -> Result<()>,
    ) -> Result<Finite> {
        let index = self.allocate(role.slot())?;
        let (inputs, output) = self.buffers.split_at_mut(index);
        let result = operation(inputs, output[0].as_mut().ok_or(Error::IdentityMismatch)?)
            .and_then(|()| download(output[0].as_ref().ok_or(Error::IdentityMismatch)?, role.count()));
        self.note(&result);
        let values = result?;
        #[cfg(test)]
        self.observe(role, &values)?;
        Ok(Finite { index, values, role, invocation: Rc::clone(&self.invocation) })
    }
    #[cfg(test)]
    pub(super) fn observe(&mut self, role: Role, values: &[f32]) -> Result<()> {
        if let Some(observations) = &mut self.observations {
            observations.try_reserve(1).map_err(|_| Error::InputAllocation)?;
            let mut copied = Vec::new();
            copied.try_reserve_exact(values.len()).map_err(|_| Error::InputAllocation)?;
            copied.extend_from_slice(values);
            observations.push((role, copied.into_boxed_slice()));
        }
        Ok(())
    }
    pub(super) fn validate(&self, value: &Finite, role: Role) -> Result<usize> {
        if !Rc::ptr_eq(&self.invocation, &value.invocation) || value.role != role {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&value.values, role.count())?;
        if self.buffer(value.index)?.len() != role.count() * 4 {
            return Err(Error::InvalidDimension);
        }
        Ok(value.index)
    }
    pub(super) fn release(&mut self, index: usize) -> Result<()> {
        let buffer = self.buffers.get_mut(index).ok_or(Error::IdentityMismatch)?.take();
        let slot = *self.slots.get(index).ok_or(Error::IdentityMismatch)?;
        let result = buffer.map_or(Ok(()), |buffer| self.storage.put(slot, buffer));
        if result.is_err() {
            self.failed.set(true);
        }
        result
    }
    pub(super) fn release_all(&mut self, indices: &[usize]) -> Result<()> {
        let mut first = None;
        for &index in indices {
            if let Err(error) = self.release(index) {
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }
    pub(super) fn close(&mut self) -> Result<()> {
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
    pub(super) fn finish<T>(mut self, result: Result<T>) -> Result<T> {
        self.note(&result);
        let cleanup = self.close();
        let value = result?;
        cleanup?;
        Ok(value)
    }
    // Exact original FP32-scale/half-away quantizers; caller inspects every
    // completed scale before any original grouped dot consumes the pair.
    pub(super) fn quantize(&mut self, input: usize, hidden: bool) -> Result<(usize, usize)> {
        let q = self.allocate(if hidden { Slot::HiddenQ } else { Slot::InputQ })?;
        let scales = self.allocate(if hidden { Slot::HiddenScales } else { Slot::InputScales })?;
        let launched = self.launch_quantize(input, q, hidden)?;
        let result = launched.map_err(moe_driver_error).and_then(|()| self.read_scales(scales, hidden));
        self.note(&result);
        result?;
        Ok((q, scales))
    }
    // Operand lookups fail before the launch; only the launch's own driver error is returned inside.
    fn launch_quantize(
        &mut self,
        input: usize,
        q: usize,
        hidden: bool,
    ) -> Result<std::result::Result<(), leleka_cuda_driver::Error>> {
        let (inputs, outputs) = self.buffers.split_at_mut(q);
        let (quant, scale) = outputs.split_at_mut(1);
        let operands = (
            at(inputs, input)?,
            quant[0].as_mut().ok_or(Error::IdentityMismatch)?,
            scale[0].as_mut().ok_or(Error::IdentityMismatch)?,
        );
        Ok(if hidden {
            self.context.mtp_quantize_scaled_640(operands.0, operands.1, operands.2)
        } else {
            self.context.mtp_quantize_scaled_2560(operands.0, operands.1, operands.2)
        })
    }
    fn read_scales(&mut self, scales: usize, hidden: bool) -> Result<()> {
        let values = download(at(&self.buffers, scales)?, if hidden { 20 } else { 80 })?;
        #[cfg(test)]
        self.observe(if hidden { Role::HiddenScales } else { Role::InputScales }, &values)?;
        let _ = values;
        Ok(())
    }
}
