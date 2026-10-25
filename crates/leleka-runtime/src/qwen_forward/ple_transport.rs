//! Invocation-local PLE transport. Key and Value use selected native F32-input MMVF.
use super::{
    Bf16ProjectionShape, Context, DeviceBuffer, Error, PLE_HC, PLE_HISTORY, PleCandidate, Result,
    ple_budget, ple_download, ple_driver_error, ple_values,
};
use std::{cell::Cell, rc::Rc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Key,
    Value,
    KeyNorm,
    QueryNorm,
    Gate,
    Gated,
    Normalized,
    Conv,
    History,
    Streams,
}
impl Role {
    fn count(self) -> usize {
        match self {
            Self::Value => 2560,
            Self::Gate => 4,
            Self::History => PLE_HISTORY,
            _ => PLE_HC,
        }
    }
}
#[cfg(test)]
type Observations = Vec<(Role, Box<[f32]>)>;
#[cfg(test)]
type ObservedOutput = (PleCandidate, Observations);

// Only a producer's own full finite readback can mint this certificate.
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
        ple_budget(context)?;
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
        let result = self.context.allocate(bytes).map_err(ple_driver_error);
        self.note(&result);
        let index = self.buffers.len();
        self.buffers.push(Some(result?));
        Ok(index)
    }
    fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        at(&self.buffers, index)
    }
    fn upload(&mut self, values: &[f32]) -> Result<usize> {
        ple_values(values, values.len())?;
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
            .map_err(ple_driver_error);
        self.note(&result);
        result?;
        Ok(index)
    }
    fn certify(&mut self, index: usize, role: Role) -> Result<Finite> {
        let output = self.buffer(index)?;
        if output.len() != role.count() * 4 {
            return Err(Error::InvalidDimension);
        }
        let result = ple_download(output, role.count());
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
    fn produce(
        &mut self,
        role: Role,
        operation: impl FnOnce(&[Option<DeviceBuffer<'ctx>>], &mut DeviceBuffer<'ctx>) -> Result<()>,
    ) -> Result<Finite> {
        let index = self.allocate(role.count() * 4)?;
        let (inputs, output) = self.buffers.split_at_mut(index);
        let result = operation(inputs, output[0].as_mut().ok_or(Error::IdentityMismatch)?);
        self.note(&result);
        result?;
        self.certify(index, role)
    }
    fn validate(&self, value: &Finite, role: Role) -> Result<usize> {
        if !Rc::ptr_eq(&self.invocation, &value.invocation) || value.role != role {
            return Err(Error::IdentityMismatch);
        }
        ple_values(&value.values, role.count())?;
        if self.buffer(value.index)?.len() != role.count() * 4 {
            return Err(Error::InvalidDimension);
        }
        Ok(value.index)
    }
    #[cfg(test)]
    fn observe(&mut self, role: Role, values: &[f32]) -> Result<()> {
        if let Some(observations) = &mut self.observations {
            observations
                .try_reserve(1)
                .map_err(|_| Error::InputAllocation)?;
            let mut copy = Vec::new();
            copy.try_reserve_exact(values.len())
                .map_err(|_| Error::InputAllocation)?;
            copy.extend_from_slice(values);
            observations.push((role, copy.into_boxed_slice()));
        }
        Ok(())
    }
    fn release(&mut self, index: usize) -> Result<()> {
        let buffer = self
            .buffers
            .get_mut(index)
            .ok_or(Error::IdentityMismatch)?
            .take();
        let result = buffer.map_or(Ok(()), |buffer| buffer.release().map_err(ple_driver_error));
        if result.is_err() {
            self.failed.set(true);
        }
        result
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

#[allow(clippy::too_many_arguments)]
pub(super) fn compose(
    context: &Context<'_>,
    key_matrix: &DeviceBuffer<'_>,
    value_matrix: &DeviceBuffer<'_>,
    aux: [&DeviceBuffer<'_>; 4],
    embedding: &[f32],
    streams: &[f32],
    history: &[f32],
    failed: Rc<Cell<bool>>,
) -> Result<PleCandidate> {
    admit(key_matrix, value_matrix, &aux, embedding, streams, history)?;
    let mut transport = Transport::new(context, failed)?;
    let result = compose_inner(
        &mut transport,
        key_matrix,
        value_matrix,
        aux,
        embedding,
        streams,
        history,
    );
    transport.finish(result)
}
fn admit(
    key: &DeviceBuffer<'_>,
    value: &DeviceBuffer<'_>,
    aux: &[&DeviceBuffer<'_>; 4],
    embedding: &[f32],
    streams: &[f32],
    history: &[f32],
) -> Result<()> {
    ple_values(embedding, 2560)?;
    ple_values(streams, PLE_HC)?;
    ple_values(history, PLE_HISTORY)?;
    if key.len() != 52_428_800
        || value.len() != 13_107_200
        || aux.iter().take(3).any(|buffer| buffer.len() != PLE_HC * 4)
        || aux[3].len() != 4 * PLE_HC * 2
    {
        return Err(Error::InvalidDimension);
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
fn compose_inner(
    transport: &mut Transport<'_>,
    key_matrix: &DeviceBuffer<'_>,
    value_matrix: &DeviceBuffer<'_>,
    aux: [&DeviceBuffer<'_>; 4],
    embedding: &[f32],
    streams: &[f32],
    history: &[f32],
) -> Result<PleCandidate> {
    let context = transport.context;
    let emb = transport.upload(embedding)?;
    let raw_key = transport.produce(Role::Key, |inputs, output| {
        context
            .bf16_f32(
                key_matrix,
                at(inputs, emb)?,
                output,
                Bf16ProjectionShape {
                    rows: PLE_HC,
                    columns: 2560,
                },
            )
            .map_err(ple_driver_error)
    })?;
    let value = transport.produce(Role::Value, |inputs, output| {
        context
            .bf16_f32(
                value_matrix,
                at(inputs, emb)?,
                output,
                Bf16ProjectionShape {
                    rows: 2560,
                    columns: 2560,
                },
            )
            .map_err(ple_driver_error)
    })?;
    let value_index = transport.validate(&value, Role::Value)?;
    transport.release(emb)?;
    let residual = transport.upload(streams)?;
    let prior = transport.upload(history)?;
    let raw_key_index = transport.validate(&raw_key, Role::Key)?;
    let key = transport.produce(Role::KeyNorm, |inputs, output| {
        context
            .ple_grouped_norm_f32(at(inputs, raw_key_index)?, aux[0], output)
            .map_err(ple_driver_error)
    })?;
    let query = transport.produce(Role::QueryNorm, |inputs, output| {
        context
            .ple_grouped_norm_f32(at(inputs, residual)?, aux[1], output)
            .map_err(ple_driver_error)
    })?;
    let key_index = transport.validate(&key, Role::KeyNorm)?;
    let query_index = transport.validate(&query, Role::QueryNorm)?;
    let gate = transport.produce(Role::Gate, |inputs, output| {
        context
            .ple_signed_gate_f32(at(inputs, key_index)?, at(inputs, query_index)?, output)
            .map_err(ple_driver_error)
    })?;
    let gate_index = transport.validate(&gate, Role::Gate)?;
    let gated = transport.produce(Role::Gated, |inputs, output| {
        context
            .ple_broadcast_f32(at(inputs, value_index)?, at(inputs, gate_index)?, output)
            .map_err(ple_driver_error)
    })?;
    let gated_index = transport.validate(&gated, Role::Gated)?;
    let normalized = transport.produce(Role::Normalized, |inputs, output| {
        context
            .ple_grouped_norm_f32(at(inputs, gated_index)?, aux[2], output)
            .map_err(ple_driver_error)
    })?;
    let normalized_index = transport.validate(&normalized, Role::Normalized)?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if super::super::oracle_capture::enabled() {
        super::super::oracle_capture::stage_f32(1, "ple_normalized", &normalized.values)?;
    }
    // One kernel produces two disjoint outputs; both must receive their own
    // full finite readback in the original conv-then-history order.
    let conv = transport.allocate(PLE_HC * 4)?;
    let next = transport.allocate(PLE_HISTORY * 4)?;
    let (inputs, outputs) = transport.buffers.split_at_mut(conv);
    let (conv_output, next_output) = outputs.split_at_mut(1);
    let result = context
        .ple_conv_history_f32(
            at(inputs, prior)?,
            at(inputs, normalized_index)?,
            aux[3],
            conv_output[0].as_mut().ok_or(Error::IdentityMismatch)?,
            next_output[0].as_mut().ok_or(Error::IdentityMismatch)?,
        )
        .map_err(ple_driver_error);
    transport.note(&result);
    result?;
    let conv = transport.certify(conv, Role::Conv)?;
    let next = transport.certify(next, Role::History)?;
    let conv_index = transport.validate(&conv, Role::Conv)?;
    let result = transport.produce(Role::Streams, |inputs, output| {
        context
            .ple_residual_f32(
                at(inputs, residual)?,
                at(inputs, gated_index)?,
                at(inputs, conv_index)?,
                output,
            )
            .map_err(ple_driver_error)
    })?;
    transport.validate(&next, Role::History)?;
    transport.validate(&result, Role::Streams)?;
    Ok(PleCandidate {
        streams: result.values,
        history: next.values,
    })
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn compose_observed(
    context: &Context<'_>,
    key_matrix: &DeviceBuffer<'_>,
    value_matrix: &DeviceBuffer<'_>,
    aux: [&DeviceBuffer<'_>; 4],
    embedding: &[f32],
    streams: &[f32],
    history: &[f32],
    failed: Rc<Cell<bool>>,
) -> Result<ObservedOutput> {
    admit(key_matrix, value_matrix, &aux, embedding, streams, history)?;
    let mut transport = Transport::new(context, failed)?;
    transport.observations = Some(Vec::new());
    let result = compose_inner(
        &mut transport,
        key_matrix,
        value_matrix,
        aux,
        embedding,
        streams,
        history,
    );
    let observations = transport
        .observations
        .take()
        .ok_or(Error::IdentityMismatch)?;
    let output = transport.finish(result)?;
    Ok((output, observations))
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "ple_key_retained_gpu.rs"]
mod ple_key_retained_gpu;

/// Explicit selected producer only. The caller retains the real PleOwner,
/// current TokenLayer, prior and exact cache weight lineage before/after this call.
#[allow(clippy::too_many_arguments)]
pub(super) fn compose_queued(
    queue: &mut leleka_cuda_driver::PleClosedQueue<'_>,
    context: &Context<'_>,
    key_matrix: &DeviceBuffer<'_>,
    value_matrix: &DeviceBuffer<'_>,
    aux: [&DeviceBuffer<'_>; 4],
    embedding: &[f32],
    streams: &[f32],
    history: &[f32],
    failed: Rc<Cell<bool>>,
) -> Result<PleCandidate> {
    admit(key_matrix, value_matrix, &aux, embedding, streams, history)?;
    if failed.get() { return Err(Error::CudaExecution); }
    let result = (|| {
        queue.validate_context(context).map_err(ple_driver_error)?;
        let completion = queue.compose(leleka_cuda_driver::PleClosedWeights {
            key: key_matrix, value: value_matrix, aux,
        }, embedding, streams, history).map_err(ple_driver_error)?;
        let (streams, history) = completion.into_parts().map_err(|_| Error::NonFinite)?;
        ple_values(&streams, PLE_HC)?;
        ple_values(&history, PLE_HISTORY)?;
        Ok(PleCandidate { streams, history })
    })();
    if matches!(result, Err(Error::CudaExecution)) || queue.is_failed() { failed.set(true); }
    result
}
