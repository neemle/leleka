//! Step-local actual Down outputs; no host/device pair constructor.
use super::{Error, K, N, Result, download_f32, driver_error, validate_values};
use leleka_cuda_driver::{Context, DeviceBuffer, RoutedFiniteStage, RoutedGroupWorkspace};
use super::super::moe_weight_cache::{RoutedFiniteOwner, RoutedWorkspaceOwner};
use std::{cell::Cell, rc::Rc};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DownSelection {
    Routed(usize),
    Shared,
}
pub(super) struct DownScope<'ctx> {
    context: &'ctx Context<'ctx>,
    epoch: Rc<()>,
    failed: Rc<Cell<bool>>,
    routed_finite: Option<Rc<RoutedFiniteOwner<'ctx>>>,
    routed_workspace: Option<Rc<RoutedWorkspaceOwner<'ctx>>>,
}
impl<'ctx> DownScope<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>, failed: Rc<Cell<bool>>) -> Self {
        Self {
            context,
            epoch: Rc::new(()),
            failed,
            routed_finite: None,
            routed_workspace: None,
        }
    }
    pub(super) fn with_routed_finite(mut self, owner: Rc<RoutedFiniteOwner<'ctx>>) -> Result<Self> {
        if !owner.matches_context(self.context) { return Err(Error::IdentityMismatch); }
        if owner.is_failed() { return Err(Error::CudaExecution); }
        self.routed_finite = Some(owner);
        Ok(self)
    }
    pub(super) fn with_routed_workspace(mut self, owner: Rc<RoutedWorkspaceOwner<'ctx>>) -> Result<Self> {
        if !owner.matches_context(self.context) { return Err(Error::IdentityMismatch); }
        if owner.is_failed() { return Err(Error::CudaExecution); }
        self.routed_workspace = Some(owner);
        Ok(self)
    }
    pub(super) fn with_workspace<T>(
        &self,
        execute: impl FnOnce(&mut RoutedGroupWorkspace<'ctx>) -> Result<T>,
    ) -> Result<T> {
        self.check()?;
        let result = self.routed_workspace.as_ref().ok_or(Error::IdentityMismatch)?
            .with_workspace(execute);
        self.record(&result);
        result
    }
    pub(super) fn finite_stage(&self, source: &DeviceBuffer<'_>, stage: RoutedFiniteStage, columns: usize) -> Result<()> {
        self.check()?;
        let result = match &self.routed_finite {
            Some(owner) => owner.check_stage(source, stage, columns),
            None => {
                let width = match stage { RoutedFiniteStage::Gate | RoutedFiniteStage::Up | RoutedFiniteStage::Hidden => super::FF, RoutedFiniteStage::Down => N };
                download_f32(source, columns.checked_mul(width).ok_or(Error::Overflow)?).map(|_| ())
            }
        };
        self.record(&result);
        result
    }
    fn check(&self) -> Result<()> {
        if self.failed.get() || self.routed_finite.as_ref().is_some_and(|owner| owner.is_failed())
            || self.routed_workspace.as_ref().is_some_and(|owner| owner.is_failed()) {
            Err(Error::CudaExecution)
        } else {
            Ok(())
        }
    }
    pub(super) fn record<T>(&self, result: &Result<T>) {
        if matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
    }
    pub(super) fn allocate(&self, bytes: usize) -> Result<TransportBuffer<'ctx>> {
        self.check()?;
        let result = self.context.allocate(bytes).map_err(driver_error);
        self.record(&result);
        Ok(TransportBuffer {
            buffer: Some(result?),
            failed: Rc::clone(&self.failed),
        })
    }
    pub(super) fn upload(&self, values: &[f32]) -> Result<TransportBuffer<'ctx>> {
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
    pub(super) fn project(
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
    pub(super) fn upload_cpu_completed_row(
        &self,
        binding: &crate::model_binding::qwen4exp_input::ModelBinding,
        keys: &[crate::model_binding::qwen4exp_input::MoeWeightDescriptor; 3],
        selection: DownSelection,
        completed: &super::super::cpu_expert_miss::CpuMissRows,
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
    pub(super) fn project_columns<F: FnMut() -> bool>(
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
                    return Err(Error::Unsupported(super::Stage::Executor));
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
    pub(super) fn project_columns_direct<F: FnMut() -> bool>(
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
            if cancelled() { return Err(Error::Unsupported(super::Stage::Executor)); }
            copy(grouped.buffer()?, cancelled)
        })();
        self.record(&result);
        let cleanup = grouped.close();
        result.and(cleanup)
    }
    pub(super) fn shared_scalar(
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
pub(super) struct RetainedScalar<'ctx> {
    output: TransportBuffer<'ctx>,
    epoch: Rc<()>,
    context: &'ctx Context<'ctx>,
}
impl RetainedScalar<'_> {
    pub(super) fn close(self) -> Result<()> {
        self.output.close()
    }
}
pub(super) struct TransportBuffer<'ctx> {
    buffer: Option<DeviceBuffer<'ctx>>,
    failed: Rc<Cell<bool>>,
}
impl<'ctx> TransportBuffer<'ctx> {
    pub(super) fn buffer(&self) -> Result<&DeviceBuffer<'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        self.buffer.as_ref().ok_or(Error::IdentityMismatch)
    }
    pub(super) fn buffer_mut(&mut self) -> Result<&mut DeviceBuffer<'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        self.buffer.as_mut().ok_or(Error::IdentityMismatch)
    }
    pub(super) fn close(mut self) -> Result<()> {
        let primary = self.failed.get().then_some(Error::CudaExecution);
        let release = self.release();
        primary.map_or(release, Err)
    }
    fn release(&mut self) -> Result<()> {
        let result = self
            .buffer
            .take()
            .map_or(Ok(()), |buffer| buffer.release().map_err(driver_error));
        if result.is_err() {
            self.failed.set(true);
        }
        result
    }
}
impl Drop for TransportBuffer<'_> {
    fn drop(&mut self) {
        let _ = self.release();
    }
}
pub(super) struct RetainedDown<'ctx> {
    output: TransportBuffer<'ctx>,
    values: Box<[f32]>,
    epoch: Rc<()>,
    context: &'ctx Context<'ctx>,
    selection: DownSelection,
}
impl<'ctx> RetainedDown<'ctx> {
    /// Borrow only this genuine completed row after original epoch/context,
    /// selection and full finite validation; no mutable or replacement owner.
    pub(super) fn with_completed<T>(
        &self, scope: &DownScope<'ctx>, selection: DownSelection,
        consume: impl FnOnce(&DeviceBuffer<'ctx>) -> Result<T>,
    ) -> Result<T> {
        self.validate(scope, selection)?;
        let result = consume(self.output.buffer()?);
        scope.record(&result);
        result
    }

    pub(super) fn values(&self) -> &[f32] {
        &self.values
    }
    fn validate(&self, scope: &DownScope<'_>, selection: DownSelection) -> Result<()> {
        scope.check()?;
        if !Rc::ptr_eq(&self.epoch, &scope.epoch)
            || !std::ptr::eq(self.context, scope.context)
            || self.selection != selection
        {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&self.values, N)
    }
    pub(super) fn close(self) -> Result<()> {
        self.output.close()
    }
    pub(super) fn scale(
        self,
        scope: &DownScope<'ctx>,
        scalar: &RetainedScalar<'_>,
    ) -> Result<ScaledDown<'ctx>> {
        self.validate(scope, DownSelection::Shared)?;
        if !Rc::ptr_eq(&scalar.epoch, &scope.epoch) || !std::ptr::eq(scalar.context, scope.context)
        {
            return Err(Error::IdentityMismatch);
        }
        let mut output = scope.allocate(N * 4)?;
        let result = scope
            .context
            .moe_shared_scale_f32(
                self.output.buffer()?,
                scalar.output.buffer()?,
                output.buffer_mut()?,
            )
            .map_err(driver_error)
            .and_then(|()| download_f32(output.buffer()?, N));
        scope.record(&result);
        let cleanup = self.close();
        if let Err(primary) = result {
            let _ = output.close();
            return Err(primary);
        }
        if let Err(primary) = cleanup {
            let _ = output.close();
            return Err(primary);
        }
        Ok(ScaledDown {
            output,
            epoch: Rc::clone(&scope.epoch),
            context: scope.context,
        })
    }
}
pub(super) struct ScaledDown<'ctx> {
    output: TransportBuffer<'ctx>,
    epoch: Rc<()>,
    context: &'ctx Context<'ctx>,
}
impl ScaledDown<'_> {
    pub(super) fn close(self) -> Result<()> {
        self.output.close()
    }
}
pub(super) struct PackedDown<'ctx> {
    output: TransportBuffer<'ctx>,
    epoch: Rc<()>,
    context: &'ctx Context<'ctx>,
    next: usize,
}
impl<'ctx> PackedDown<'ctx> {
    pub(super) fn new(scope: &DownScope<'ctx>) -> Result<Self> {
        Ok(Self {
            output: scope.allocate(K * N * 4)?,
            epoch: Rc::clone(&scope.epoch),
            context: scope.context,
            next: 0,
        })
    }
    pub(super) fn pack(&mut self, scope: &DownScope<'_>, down: RetainedDown<'_>) -> Result<()> {
        let result = (|| {
            if !Rc::ptr_eq(&self.epoch, &scope.epoch)
                || !std::ptr::eq(self.context, scope.context)
                || self.next >= K
            {
                return Err(Error::IdentityMismatch);
            }
            down.validate(scope, DownSelection::Routed(self.next))?;
            scope
                .context
                .pack_moe_down_f32(
                    down.output.buffer()?,
                    self.output.buffer_mut()?,
                    self.next as u32,
                )
                .map_err(driver_error)
        })();
        scope.record(&result);
        let cleanup = down.close();
        result?;
        cleanup?;
        self.next += 1;
        Ok(())
    }
    /// Only the real complete invocation packet is borrowed; no mutable view,
    /// caller-supplied coverage or replacement epoch can enter the callback.
    pub(super) fn with_completed<T>(
        &self,
        scope: &DownScope<'ctx>,
        execute: impl FnOnce(&DeviceBuffer<'ctx>) -> Result<T>,
    ) -> Result<T> {
        scope.check()?;
        if self.next != K
            || !Rc::ptr_eq(&self.epoch, &scope.epoch)
            || !std::ptr::eq(self.context, scope.context)
        {
            return Err(Error::IdentityMismatch);
        }
        let result = execute(self.output.buffer()?);
        scope.record(&result);
        result
    }
    pub(super) fn combine(
        &self,
        scope: &DownScope<'ctx>,
        weights: &DeviceBuffer<'_>,
        scaled: &ScaledDown<'_>,
    ) -> Result<Box<[f32]>> {
        scope.check()?;
        if self.next != K
            || !Rc::ptr_eq(&self.epoch, &scope.epoch)
            || !Rc::ptr_eq(&scaled.epoch, &scope.epoch)
            || !std::ptr::eq(self.context, scope.context)
            || !std::ptr::eq(scaled.context, scope.context)
        {
            return Err(Error::IdentityMismatch);
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if super::super::oracle_capture::enabled() {
            super::super::oracle_capture::stage_current(
                "routed_parts",
                &download_f32(self.output.buffer()?, K * N)?,
            )?;
            super::super::oracle_capture::stage_current(
                "shared_scaled",
                &download_f32(scaled.output.buffer()?, N)?,
            )?;
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if crate::qwen_forward::layer0_mmq_observation::enabled() {
            crate::qwen_forward::layer0_mmq_observation::packed_shared(
                &download_f32(self.output.buffer()?, K * N)?,
                &download_f32(scaled.output.buffer()?, N)?,
            )?;
        }
        let mut output = scope.allocate(N * 4)?;
        let result = scope
            .context
            .moe_combine_f64(
                self.output.buffer()?,
                weights,
                scaled.output.buffer()?,
                output.buffer_mut()?,
            )
            .map_err(driver_error)
            .and_then(|()| download_f32(output.buffer()?, N));
        scope.record(&result);
        let cleanup = output.close();
        let values = result?;
        cleanup?;
        Ok(values)
    }
    pub(super) fn close(self) -> Result<()> {
        self.output.close()
    }
}

/// Private resident destination. Only the closed chunk producer can supply a
/// copy callback; no host/device pair or caller-supplied finite bit is accepted.
pub(super) struct ResidentPackedDown<'ctx> {
    output: TransportBuffer<'ctx>,
    epoch: Rc<()>,
    context: &'ctx Context<'ctx>,
    coverage: u16,
    refused: bool,
}
impl<'ctx> ResidentPackedDown<'ctx> {
    pub(super) fn new(scope: &DownScope<'ctx>) -> Result<Self> {
        Ok(Self {
            output: scope.allocate(K * N * 4)?,
            epoch: Rc::clone(&scope.epoch),
            context: scope.context,
            coverage: 0,
            refused: false,
        })
    }
    fn validate(&self, scope: &DownScope<'_>) -> Result<()> {
        scope.check()?;
        if self.refused
            || !Rc::ptr_eq(&self.epoch, &scope.epoch)
            || !std::ptr::eq(self.context, scope.context)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn complete(&self, scope: &DownScope<'_>) -> Result<()> {
        self.validate(scope)?;
        if self.coverage != (1u16 << K) - 1 {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn with_completed<T>(
        &self,
        scope: &DownScope<'ctx>,
        execute: impl FnOnce(&DeviceBuffer<'ctx>) -> Result<T>,
    ) -> Result<T> {
        self.complete(scope)?;
        let result = execute(self.output.buffer()?);
        scope.record(&result);
        result
    }
    /// Private whole-window loan. The actual scope and complete slot coverage
    /// are checked before lending; no public buffer/row certificate is created.
    pub(super) fn completed_buffer(&self,scope:&DownScope<'ctx>)->Result<&DeviceBuffer<'ctx>> {
        self.complete(scope)?;self.output.buffer()
    }
    /// All actual disjoint packets are admitted before a closed finite producer
    /// performs its one synchronized group copy. No partial coverage publish.
    pub(super) fn copy_group_with(
        scope: &DownScope<'ctx>,
        packets: &mut [(&mut Self, usize)],
        copy_and_validate: impl FnOnce(&mut [(u32, &mut DeviceBuffer<'ctx>, u32)]) -> Result<()>,
    ) -> Result<()> {
        let result = (|| {
            if !(1..=64).contains(&packets.len()) {
                return Err(Error::InvalidDimension);
            }
            for (packet, slot) in packets.iter() {
                packet.validate(scope)?;
                if *slot >= K || packet.coverage & (1u16 << slot) != 0 {
                    return Err(Error::IdentityMismatch);
                }
            }
            {
                let mut copies = Vec::new();
                copies
                    .try_reserve_exact(packets.len())
                    .map_err(|_| Error::InputAllocation)?;
                for (column, (packet, slot)) in packets.iter_mut().enumerate() {
                    copies.push((
                        u32::try_from(column).map_err(|_| Error::Overflow)?,
                        packet.output.buffer_mut()?,
                        u32::try_from(*slot).map_err(|_| Error::Overflow)?,
                    ));
                }
                copy_and_validate(&mut copies)?;
            }
            // Numerical/copy completion and caller's real origin/cancellation
            // postchecks succeeded before any selected packet gains coverage.
            for (packet, _) in packets.iter() {
                packet.validate(scope)?;
            }
            for (packet, slot) in packets.iter_mut() {
                packet.coverage |= 1u16 << *slot;
            }
            Ok(())
        })();
        if result.is_err() {
            for (packet, _) in packets.iter_mut() {
                packet.refused = true;
            }
        }
        scope.record(&result);
        result
    }
    pub(super) fn combine(
        &self,
        scope: &DownScope<'ctx>,
        weights: &DeviceBuffer<'_>,
        scaled: &ScaledDown<'_>,
    ) -> Result<Box<[f32]>> {
        self.validate(scope)?;
        if self.coverage != (1u16 << K) - 1
            || !Rc::ptr_eq(&scaled.epoch, &scope.epoch)
            || !std::ptr::eq(scaled.context, scope.context)
        {
            return Err(Error::IdentityMismatch);
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if super::super::oracle_capture::enabled() {
            super::super::oracle_capture::stage_current(
                "routed_parts",
                &download_f32(self.output.buffer()?, K * N)?,
            )?;
            super::super::oracle_capture::stage_current(
                "shared_scaled",
                &download_f32(scaled.output.buffer()?, N)?,
            )?;
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if crate::qwen_forward::layer0_mmq_observation::enabled() {
            crate::qwen_forward::layer0_mmq_observation::packed_shared(
                &download_f32(self.output.buffer()?, K * N)?,
                &download_f32(scaled.output.buffer()?, N)?,
            )?;
        }
        let mut output = scope.allocate(N * 4)?;
        let result = scope
            .context
            .moe_combine_f64(
                self.output.buffer()?,
                weights,
                scaled.output.buffer()?,
                output.buffer_mut()?,
            )
            .map_err(driver_error)
            .and_then(|()| download_f32(output.buffer()?, N));
        scope.record(&result);
        let cleanup = output.close();
        result.and_then(|values| cleanup.map(|()| values))
    }
    pub(super) fn close(self) -> Result<()> {
        self.output.close()
    }
}

#[cfg(test)]
#[path = "moe_down_reuse_gpu.rs"]
mod moe_down_reuse_gpu;
