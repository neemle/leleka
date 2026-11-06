//! Moved out of the parent module by STRA-338: impl Role, impl Transport, impl Drop_for_Transport, fn at, fn compose, fn admit.

#[allow(unused_imports)]
use super::*;

impl Role {
    pub(super) fn count(self) -> usize {
        match self {
            Self::Value => 2560,
            Self::Gate => 4,
            Self::History => PLE_HISTORY,
            _ => PLE_HC,
        }
    }
}
impl<'ctx> Transport<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>, failed: Rc<Cell<bool>>) -> Result<Self> {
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
    pub(super) fn note<T>(&self, result: &Result<T>) {
        if matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
    }
    pub(super) fn allocate(&mut self, bytes: usize) -> Result<usize> {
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
    pub(super) fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        at(&self.buffers, index)
    }
    pub(super) fn upload(&mut self, values: &[f32]) -> Result<usize> {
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
    pub(super) fn certify(&mut self, index: usize, role: Role) -> Result<Finite> {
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
    pub(super) fn produce(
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
    pub(super) fn validate(&self, value: &Finite, role: Role) -> Result<usize> {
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
    pub(super) fn observe(&mut self, role: Role, values: &[f32]) -> Result<()> {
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
    pub(super) fn release(&mut self, index: usize) -> Result<()> {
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
}
impl Drop for Transport<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
pub(super) fn at<'a, 'ctx>(
    buffers: &'a [Option<DeviceBuffer<'ctx>>],
    index: usize,
) -> Result<&'a DeviceBuffer<'ctx>> {
    buffers
        .get(index)
        .and_then(Option::as_ref)
        .ok_or(Error::IdentityMismatch)
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn compose(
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
pub(super) fn admit(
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
