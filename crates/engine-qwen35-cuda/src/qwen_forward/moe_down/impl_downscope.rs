//! Moved out of the parent module by STRA-338: impl DownScope.

#[allow(unused_imports)]
use super::*;

impl<'ctx> DownScope<'ctx> {
    pub(in super::super) fn new(context: &'ctx Context<'ctx>, failed: Rc<Cell<bool>>) -> Self {
        Self {
            context,
            epoch: Rc::new(()),
            failed,
            routed_finite: None,
            routed_workspace: None,
        }
    }
    pub(in super::super) fn with_routed_finite(mut self, owner: Rc<RoutedFiniteOwner<'ctx>>) -> Result<Self> {
        if !owner.matches_context(self.context) { return Err(Error::IdentityMismatch); }
        if owner.is_failed() { return Err(Error::CudaExecution); }
        self.routed_finite = Some(owner);
        Ok(self)
    }
    pub(in super::super) fn with_routed_workspace(mut self, owner: Rc<RoutedWorkspaceOwner<'ctx>>) -> Result<Self> {
        if !owner.matches_context(self.context) { return Err(Error::IdentityMismatch); }
        if owner.is_failed() { return Err(Error::CudaExecution); }
        self.routed_workspace = Some(owner);
        Ok(self)
    }
    pub(in super::super) fn with_workspace<T>(
        &self,
        execute: impl FnOnce(&mut RoutedGroupWorkspace<'ctx>) -> Result<T>,
    ) -> Result<T> {
        self.check()?;
        let result = self.routed_workspace.as_ref().ok_or(Error::IdentityMismatch)?
            .with_workspace(execute);
        self.record(&result);
        result
    }
    pub(in super::super) fn finite_stage(&self, source: &DeviceBuffer<'_>, stage: RoutedFiniteStage, columns: usize) -> Result<()> {
        self.check()?;
        let result = match &self.routed_finite {
            Some(owner) => owner.check_stage(source, stage, columns),
            None => {
                let width = match stage { RoutedFiniteStage::Gate | RoutedFiniteStage::Up | RoutedFiniteStage::Hidden => super::super::FF, RoutedFiniteStage::Down => N };
                download_f32(source, columns.checked_mul(width).ok_or(Error::Overflow)?).map(|_| ())
            }
        };
        self.record(&result);
        result
    }
    pub(super) fn check(&self) -> Result<()> {
        if self.failed.get() || self.routed_finite.as_ref().is_some_and(|owner| owner.is_failed())
            || self.routed_workspace.as_ref().is_some_and(|owner| owner.is_failed()) {
            Err(Error::CudaExecution)
        } else {
            Ok(())
        }
    }
    pub(in super::super) fn record<T>(&self, result: &Result<T>) {
        if matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
    }
    pub(in super::super) fn allocate(&self, bytes: usize) -> Result<TransportBuffer<'ctx>> {
        self.check()?;
        let result = self.context.allocate(bytes).map_err(driver_error);
        self.record(&result);
        Ok(TransportBuffer {
            buffer: Some(result?),
            failed: Rc::clone(&self.failed),
        })
    }
    pub(in super::super) fn upload(&self, values: &[f32]) -> Result<TransportBuffer<'ctx>> {
        validate_values(values, values.len())?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?)
            .map_err(|_| Error::InputAllocation)?;
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let mut output = self.allocate(bytes.len())?;
        let result = output.buffer_mut()?.copy_from(&bytes).map_err(driver_error);
        self.record(&result);
        if let Err(primary) = result {
            let _ = output.close();
            return Err(primary);
        }
        Ok(output)
    }
    /// The producer writes the allocation we create; only its own readback
    /// admits the next consumer. The callback is private to this stage.
    pub(in super::super) fn project(
        &self,
        selection: DownSelection,
        project: impl FnOnce(&mut DeviceBuffer<'ctx>) -> Result<()>,
    ) -> Result<RetainedDown<'ctx>> {
        self.check()?;
        if matches!(selection, DownSelection::Routed(slot) if slot >= K) {
            return Err(Error::InvalidExpert);
        }
        let mut output = self.allocate(N * 4)?;
        let result = project(output.buffer_mut()?).and_then(|()| download_f32(output.buffer()?, N));
        self.record(&result);
        let values = match result {
            Ok(values) => values,
            Err(primary) => {
                let _ = output.close();
                return Err(primary);
            }
        };
        Ok(RetainedDown {
            output,
            values,
            epoch: Rc::clone(&self.epoch),
            context: self.context,
            selection,
        })
    }
    /// Closed CPU completion handoff. Host values retain the real CPU result
    /// association; only the completed upload and full device finite producer
    /// admit the destination to the original ordered packet consumer.
    pub(in super::super) fn upload_cpu_completed_row(
        &self,
        binding: &crate::model_binding::qwen4exp_input::ModelBinding,
        keys: &[crate::model_binding::qwen4exp_input::MoeWeightDescriptor; 3],
        selection: DownSelection,
        completed: &super::super::super::cpu_expert_miss::CpuMissRows,
        row: usize,
    ) -> Result<RetainedDown<'ctx>> {
        self.check()?;
        if !matches!(selection, DownSelection::Routed(slot) if slot < K)
            || !completed.matches(binding, keys)
        {
            return Err(Error::IdentityMismatch);
        }
        let start = row.checked_mul(N).ok_or(Error::Overflow)?;
        let end = start.checked_add(N).ok_or(Error::Overflow)?;
        let source = completed.values().get(start..end).ok_or(Error::IdentityMismatch)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(N * 4).map_err(|_| Error::InputAllocation)?;
        for value in source { bytes.extend_from_slice(&value.to_le_bytes()); }
        // An owner without the selected full-device guard keeps the original
        // completed upload/full readback path; host values are no certificate.
        if self.routed_finite.is_none() {
            return self.project(selection, |buffer| buffer.copy_from(&bytes).map_err(driver_error));
        }
        let mut output = self.allocate(N * 4)?;
        let result = (|| {
            output.buffer_mut()?.copy_from(&bytes).map_err(driver_error)?;
            self.finite_stage(output.buffer()?, RoutedFiniteStage::Down, 1)?;
            let mut values = Vec::new();
            values.try_reserve_exact(N).map_err(|_| Error::InputAllocation)?;
            values.extend_from_slice(source);
            Ok(values.into_boxed_slice())
        })();
        self.record(&result);
        let values = match result {
            Ok(values) => values,
            Err(primary) => {
                let _ = output.close();
                return Err(primary);
            }
        };
        Ok(RetainedDown {
            output,
            values,
            epoch: Rc::clone(&self.epoch),
            context: self.context,
            selection,
        })
    }
    /// Closed real grouped producer: validate its own bulk readback before
    /// splitting actual columns into the original selected Down owners.
    pub(in super::super) fn project_columns<F: FnMut() -> bool>(
        &self,
        selections: &[DownSelection],
        project: impl FnOnce(&mut DeviceBuffer<'ctx>, &mut F) -> Result<()>,
        cancelled: &mut F,
    ) -> Result<Vec<RetainedDown<'ctx>>> {
        self.check()?;
        if !(1..=64).contains(&selections.len())
            || selections
                .iter()
                .any(|s| !matches!(s, DownSelection::Routed(slot) if *slot < K))
        {
            return Err(Error::InvalidExpert);
        }
        let mut grouped = self.allocate(selections.len() * N * 4)?;
        let result = (|| {
            project(grouped.buffer_mut()?, cancelled)?;
            let values = download_f32(grouped.buffer()?, selections.len() * N)?;
            let mut outputs = Vec::new();
            outputs
                .try_reserve_exact(selections.len())
                .map_err(|_| Error::InputAllocation)?;
            for (index, selection) in selections.iter().copied().enumerate() {
                if cancelled() {
                    return Err(Error::Unsupported(super::super::Stage::Executor));
                }
                let mut output = self.allocate(N * 4)?;
                let copy = self
                    .context
                    .copy_routed_down_column(
                        grouped.buffer()?,
                        selections.len(),
                        index,
                        output.buffer_mut()?,
                    )
                    .map_err(driver_error);
                self.record(&copy);
                if let Err(primary) = copy {
                    let _ = output.close();
                    return Err(primary);
                }
                let mut actual = Vec::new();
                actual
                    .try_reserve_exact(N)
                    .map_err(|_| Error::InputAllocation)?;
                actual.extend_from_slice(&values[index * N..(index + 1) * N]);
                outputs.push(RetainedDown {
                    output,
                    values: actual.into_boxed_slice(),
                    epoch: Rc::clone(&self.epoch),
                    context: self.context,
                    selection,
                });
            }
            Ok(outputs)
        })();
        self.record(&result);
        let cleanup = grouped.close();
        result.and_then(|values| cleanup.map(|()| values))
    }
    /// Same completed native producer/full finite readback, retaining its one
    /// genuine grouped allocation through a private packet-copy callback.
    pub(in super::super) fn project_columns_direct<F: FnMut() -> bool>(
        &self,
        selections: &[DownSelection],
        project: impl FnOnce(&mut DeviceBuffer<'ctx>, &mut F) -> Result<()>,
        copy: impl FnOnce(&DeviceBuffer<'ctx>, &mut F) -> Result<()>,
        cancelled: &mut F,
    ) -> Result<()> {
        self.check()?;
        if !(1..=64).contains(&selections.len()) || selections.iter()
            .any(|s| !matches!(s, DownSelection::Routed(slot) if *slot < K))
        { return Err(Error::InvalidExpert); }
        let mut grouped = self.allocate(selections.len() * N * 4)?;
        let result = (|| {
            project(grouped.buffer_mut()?, cancelled)?;
            // Complete original Down finite boundary precedes packet mutation.
            self.finite_stage(grouped.buffer()?, RoutedFiniteStage::Down, selections.len())?;
            if cancelled() { return Err(Error::Unsupported(super::super::Stage::Executor)); }
            copy(grouped.buffer()?, cancelled)
        })();
        self.record(&result);
        let cleanup = grouped.close();
        result.and(cleanup)
    }
    pub(in super::super) fn shared_scalar(
        &self,
        activation: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
    ) -> Result<RetainedScalar<'ctx>> {
        let mut output = self.allocate(4)?;
        let result = self
            .context
            .moe_shared_scalar_f32_bf16(activation, weights, output.buffer_mut()?)
            .map_err(driver_error)
            .and_then(|()| download_f32(output.buffer()?, 1));
        self.record(&result);
        let values = match result {
            Ok(values) => values,
            Err(primary) => {
                let _ = output.close();
                return Err(primary);
            }
        };
        if !(0.0..=1.0).contains(&values[0]) {
            let _ = output.close();
            return Err(Error::NonFinite);
        }
        Ok(RetainedScalar {
            output,
            epoch: Rc::clone(&self.epoch),
            context: self.context,
        })
    }
}
