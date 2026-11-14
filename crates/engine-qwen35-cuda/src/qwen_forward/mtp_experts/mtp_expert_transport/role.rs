//! The per-invocation `Transport` of the MTP expert stage: allocates, uploads, produces and reads back device buffers
//! for one invocation, plus the routed expert Down and hidden steps. A product is accepted only with its exact role
//! and current invocation owner; every buffer is released on close or drop, and the original quantizers run with
//! their scales inspected before any dot.

use super::{
    Cell, Context, DEVICE_PEAK, DeviceBuffer, Error, FF, Finite, K, N, Rc, Result, Role, Transport, download,
    moe_driver_error, preflight, validate_values,
};

impl Role {
    pub(super) fn count(self) -> usize {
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
impl<'ctx> Transport<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>, failed: Rc<Cell<bool>>) -> Result<Self> {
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
    pub(super) fn note<T>(&self, result: &Result<T>) {
        if matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
    }
    pub(super) fn allocate(&mut self, bytes: usize) -> Result<usize> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        let result = self.context.allocate(bytes).map_err(moe_driver_error);
        self.note(&result);
        let index = self.buffers.len();
        self.buffers.push(Some(result?));
        Ok(index)
    }
    pub(super) fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        self.buffers.get(index).and_then(Option::as_ref).ok_or(Error::IdentityMismatch)
    }
    pub(super) fn upload(&mut self, values: &[f32]) -> Result<usize> {
        validate_values(values, values.len())?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?)
            .map_err(|_| Error::InputAllocation)?;
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let index = self.allocate(bytes.len())?;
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
        let index = self.allocate(role.count() * 4)?;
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
        let result = buffer.map_or(Ok(()), |buffer| buffer.release().map_err(moe_driver_error));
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
        let (q_bytes, scale_bytes, scale_words) = quantizer_extents(hidden);
        let q = self.allocate(q_bytes)?;
        let scales = self.allocate(scale_bytes)?;
        let (inputs, outputs) = self.buffers.split_at_mut(q);
        let (quant, scale) = outputs.split_at_mut(1);
        let result = quantize_launch(
            self.context,
            hidden,
            (
                at(inputs, input)?,
                quant[0].as_mut().ok_or(Error::IdentityMismatch)?,
                scale[0].as_mut().ok_or(Error::IdentityMismatch)?,
            ),
        )
        .map_err(moe_driver_error)
        .and_then(|()| download(at(&self.buffers, scales)?, scale_words).map(|_| ()));
        self.note(&result);
        result?;
        Ok((q, scales))
    }
}
/// Quantized bytes, scale bytes and scale words read back, of the hidden (640) or the input (2560) quantizer.
fn quantizer_extents(hidden: bool) -> (usize, usize, usize) {
    if hidden { (680, 80, 20) } else { (2720, 320, 80) }
}
fn quantize_launch(
    context: &Context<'_>,
    hidden: bool,
    (input, quant, scale): (&DeviceBuffer<'_>, &mut DeviceBuffer<'_>, &mut DeviceBuffer<'_>),
) -> std::result::Result<(), leleka_cuda_driver::Error> {
    if hidden {
        context.mtp_quantize_scaled_640(input, quant, scale)
    } else {
        context.mtp_quantize_scaled_2560(input, quant, scale)
    }
}
impl Drop for Transport<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
pub(super) fn at<'a, 'ctx>(buffers: &'a [Option<DeviceBuffer<'ctx>>], index: usize) -> Result<&'a DeviceBuffer<'ctx>> {
    buffers.get(index).and_then(Option::as_ref).ok_or(Error::IdentityMismatch)
}
fn routed_hidden(
    transport: &mut Transport<'_>,
    bank: &DeviceBuffer<'_>,
    (slot, expert): (usize, u32),
    (q, scales): (usize, usize),
) -> Result<usize> {
    let context = transport.context;
    let gateup = transport.produce(Role::RoutedGu(slot, expert), |inputs, out| {
        let input = leleka_cuda_driver::MtpQuantizedInput { values: at(inputs, q)?, scales: at(inputs, scales)? };
        context
            .mtp_s2_gate_up_full(leleka_cuda_driver::MtpS2SelectedExpert { bank, expert }, input, out)
            .map_err(moe_driver_error)
    })?;
    let gateup_index = transport.validate(&gateup, Role::RoutedGu(slot, expert))?;
    let hidden = transport.produce(Role::RoutedHidden(slot, expert), |inputs, out| {
        context.mtp_swiglu_640(at(inputs, gateup_index)?, out).map_err(moe_driver_error)
    })?;
    transport.release(gateup_index)?;
    transport.validate(&hidden, Role::RoutedHidden(slot, expert))
}
fn routed_down(
    transport: &mut Transport<'_>,
    bank: &DeviceBuffer<'_>,
    (slot, expert): (usize, u32),
    hidden_index: usize,
) -> Result<Finite> {
    let context = transport.context;
    let (q, scales) = transport.quantize(hidden_index, true)?;
    transport.release(hidden_index)?;
    let result = transport.produce(Role::RoutedDown(slot, expert), |inputs, out| {
        let input = leleka_cuda_driver::MtpQuantizedInput { values: at(inputs, q)?, scales: at(inputs, scales)? };
        context
            .mtp_s2_down_full(leleka_cuda_driver::MtpS2SelectedExpert { bank, expert }, input, out)
            .map_err(moe_driver_error)
    });
    let cleanup = transport.release_all(&[q, scales]);
    let output = result?;
    cleanup?;
    Ok(output)
}
/// One routed expert of a token: the slot it fills in the route and its expert id.
#[derive(Clone, Copy)]
pub(super) struct RoutedExpert {
    pub(super) slot: usize,
    pub(super) expert: u32,
}

pub(super) fn routed(
    transport: &mut Transport<'_>,
    bank: &DeviceBuffer<'_>,
    selected: RoutedExpert,
    q: usize,
    scales: usize,
) -> Result<Finite> {
    let RoutedExpert { slot, expert } = selected;
    if slot >= K || expert >= 512 {
        return Err(Error::InvalidExpert);
    }
    let hidden_index = routed_hidden(transport, bank, (slot, expert), (q, scales))?;
    routed_down(transport, bank, (slot, expert), hidden_index)
}
