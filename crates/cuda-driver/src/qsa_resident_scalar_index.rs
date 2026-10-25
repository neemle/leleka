//! Literal T1 native append/FP32 decode scores over the actual live index.
//! Host scalar projection inputs are genuine inputs, never prior-state images.
use super::*;
pub struct OriginalQsaResidentScalarIndex<'ctx> {
    workspace: QsaPromptIndexWorkspace<'ctx>,
}
impl<'ctx> Context<'ctx> {
    pub fn original_qsa_resident_scalar_index(
        &'ctx self,
    ) -> Result<OriginalQsaResidentScalarIndex<'ctx>> {
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if [INDEX, SELECT, POSTOPS, DECODE_POSTOPS]
            .iter()
            .any(|x| x.starts_with(b"// UNSEALED"))
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        let mut sizes = sizes();
        for n in &mut sizes[..4] {
            *n = 4;
        }
        sizes[4] = 608;
        sizes[7] = 49152;
        sizes[8] = 2048;
        sizes[9] = max_blocks() * 4;
        let bytes = sizes.iter().try_fold(0usize, |sum, n| {
            sum.checked_add(*n).ok_or(Error::BudgetExceeded)
        })?;
        let peak = bytes.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if self
            .allocated_bytes()
            .checked_add(peak)
            .is_none_or(|n| n > self.budget_bytes())
            || self.memory_info()?.0 < peak
        {
            return Err(Error::BudgetExceeded);
        }
        let mut workspace = QsaPromptIndexWorkspace {
            capacity: 1,
            sizes,
            context: self,
            buffers: std::array::from_fn(|_| None),
            module: None,
            late: None,
            failed: false,
        };
        let operation = (|| -> Result<()> {
            for (i, n) in sizes.into_iter().enumerate() {
                workspace.buffers[i] = Some(self.allocate(n)?)
            }
            let g = self.enter().map_err(|e| {
                self.poison();
                self.retain_driver();
                e
            })?;
            let load = Module::load(INDEX, SELECT, POSTOPS, DECODE_POSTOPS);
            let pop = g.finish();
            if pop.is_err() {
                self.poison();
                self.retain_driver()
            }
            workspace.module = Some(load?);
            pop?;
            if self.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(primary) = operation {
            return combine(Err(primary), workspace.close());
        }
        Ok(OriginalQsaResidentScalarIndex { workspace })
    }
}
pub struct OriginalQsaResidentScalarSelection<'lease, 'index, 'weights, 'ctx> {
    workspace: &'lease mut QsaPromptIndexWorkspace<'ctx>,
    outputs: [Option<DeviceBuffer<'ctx>>; 5],
    batch: Option<OriginalQsaIndexBatch<'index, 'weights, 'ctx>>,
}
impl<'ctx> OriginalQsaResidentScalarIndex<'ctx> {
    pub fn allocated_bytes(&self) -> usize {
        self.workspace.allocated_bytes()
    }
    pub fn is_failed(&self) -> bool {
        self.workspace.is_failed()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn prepare<'lease, 'index, 'weights>(
        &'lease mut self,
        resident: &'index mut OriginalQsaResidentIndex<'ctx>,
        prior: &OriginalQsaIndexCheckpoint<'ctx>,
        raw: &[f32],
        k: &[f32],
        v: &[f32],
        qfull: &[f32],
        index_q: &[f32],
        weights: [&'weights DeviceBuffer<'ctx>; 4],
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<OriginalQsaResidentScalarSelection<'lease, 'index, 'weights, 'ctx>> {
        resident.validate_checkpoint(prior)?;
        let p = prior.next_position();
        let context = self.workspace.context;
        if resident.in_flight
            || resident.unpublished
            || resident.next_position() != p
            || p >= crate::serving_context::geometry().cells()
            || !std::ptr::eq(resident.context, context)
        {
            return Err(Error::InvalidQwenShape);
        }
        if raw.len() != 128
            || k.len() != 512
            || v.len() != 512
            || qfull.len() != 12288
            || index_q.len() != 512
        {
            return Err(Error::InvalidQwenShape);
        }
        if [raw, k, v, qfull, index_q]
            .iter()
            .any(|x| x.iter().any(|v| !v.is_finite()))
        {
            return Err(Error::NonFiniteMmqOutput("QSA native scalar input"));
        }
        let peak = 2564 + 512 + (512 * 2 + 6144 + CAP + 4) * 4 + RESERVE;
        if context
            .allocated_bytes()
            .checked_add(peak)
            .is_none_or(|n| n > context.budget_bytes())
            || context.memory_info()?.0 < peak
        {
            return Err(Error::BudgetExceeded);
        }
        let gamma = resident.placed(&mut self.workspace, |w| w.weights(weights, ws))?;
        let start = resident.checkpoint(ws)?;
        let raw_rows = context.allocate(512)?;
        let mut outputs: [Option<DeviceBuffer<'ctx>>; 5] = std::array::from_fn(|_| None);
        let sizes = [2048, 2048, 24576, CAP * 4, 16];
        let setup = (|| -> Result<()> {
            for (i, n) in sizes.into_iter().enumerate() {
                outputs[i] = Some(context.allocate(n)?)
            }
            for (i, values) in [(0, k), (1, v)] {
                outputs[i]
                    .as_mut()
                    .ok_or(Error::ContextPoisoned)?
                    .copy_from(&encode(values)?)?;
            }
            self.workspace.upload(4, raw)?;
            self.workspace.upload(7, qfull)?;
            self.workspace.upload(8, index_q)?;
            Ok(())
        })();
        if let Err(primary) = setup {
            for b in outputs.into_iter().flatten() {
                let _ = b.release();
            }
            return Err(primary);
        }
        let handles = std::array::from_fn(|i| {
            outputs[i]
                .as_ref()
                .and_then(|b| b.handle)
                .expect("allocated actual owner")
        });
        resident.in_flight = true;
        resident.unpublished = true;
        let operation = resident.placed(&mut self.workspace, |workspace| {
            for (i, h) in handles.iter().enumerate() {
                h.validate_projection_extent(sizes[i], 4)?;
                ws.reject_alias(*h, sizes[i])?;
                for b in workspace.buffers.iter().flatten() {
                    if h.overlaps(sizes[i], b.handle.ok_or(Error::ContextPoisoned)?, b.len()) {
                        return Err(Error::OutputAliasesInput);
                    }
                }
                for (j, g) in gamma.iter().enumerate() {
                    if h.overlaps(sizes[i], *g, if j < 2 { 1024 } else { 512 }) {
                        return Err(Error::OutputAliasesInput);
                    }
                }
                for (j, old) in handles[..i].iter().enumerate() {
                    if h.overlaps(sizes[i], *old, sizes[j]) {
                        return Err(Error::OutputAliasesInput);
                    }
                }
            }
            workspace.run_resident_arena(
                p as u32,
                1,
                workspace.handle(4, 512)?,
                workspace.handle(7, 49152)?,
                workspace.handle(8, 2048)?,
                gamma,
                handles,
                ws,
                true,
            )
        });
        if let Err(primary) = operation {
            let cleanup = resident.restore_private(ws, &start);
            if cleanup.is_ok() {
                resident.in_flight = false
            }
            if context.is_poisoned() {
                std::mem::forget((outputs, raw_rows))
            } else {
                for b in outputs.into_iter().flatten() {
                    let _ = b.release();
                }
            }
            return combine(Err(primary), cleanup);
        }
        let retained = raw_rows.handle.ok_or(Error::ContextPoisoned)?;
        let raw_h = self.workspace.handle(4, 512)?;
        if let Err(primary) = resident.copy_ranges(ws, &[(raw_h, retained, 512)]) {
            let cleanup = resident.restore_private(ws, &start);
            if cleanup.is_ok() {
                resident.in_flight = false
            }
            if context.is_poisoned() {
                std::mem::forget((outputs, raw_rows))
            } else {
                for b in outputs.into_iter().flatten() {
                    let _ = b.release();
                }
            }
            return combine(Err(primary), cleanup);
        }
        resident.provisional_end(p + 1);
        let batch = OriginalQsaIndexBatch {
            owner: resident,
            start,
            raw: Some(raw_rows),
            gamma: weights[3],
            rows: 1,
        };
        Ok(OriginalQsaResidentScalarSelection {
            workspace: &mut self.workspace,
            outputs,
            batch: Some(batch),
        })
    }
    pub fn commit_prefix(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        batch: &mut OriginalQsaIndexBatch<'_, '_, 'ctx>,
        accepted: usize,
    ) -> Result<OriginalQsaIndexCheckpoint<'ctx>> {
        batch.commit_prefix(ws, &mut self.workspace, accepted)
    }
    pub fn close(self) -> Result<()> {
        self.workspace.close()
    }
}
impl<'lease, 'index, 'weights, 'ctx>
    OriginalQsaResidentScalarSelection<'lease, 'index, 'weights, 'ctx>
{
    pub fn first_position(&self) -> usize {
        self.batch
            .as_ref()
            .map_or(0, OriginalQsaIndexBatch::first_position)
    }
    pub fn with_completed_buffers<R>(
        &self,
        f: impl FnOnce(&DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>) -> Result<R>,
    ) -> Result<R> {
        if self.workspace.is_failed() || self.batch.is_none() {
            return Err(Error::ContextPoisoned);
        }
        f(
            self.outputs[2].as_ref().ok_or(Error::ContextPoisoned)?,
            self.outputs[3].as_ref().ok_or(Error::ContextPoisoned)?,
            self.outputs[4].as_ref().ok_or(Error::ContextPoisoned)?,
        )
    }
    pub fn with_completed_kv<R>(
        &self,
        f: impl FnOnce(&DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>) -> Result<R>,
    ) -> Result<R> {
        if self.workspace.is_failed() || self.batch.is_none() {
            return Err(Error::ContextPoisoned);
        }
        f(
            self.outputs[0].as_ref().ok_or(Error::ContextPoisoned)?,
            self.outputs[1].as_ref().ok_or(Error::ContextPoisoned)?,
        )
    }
    pub fn seal(
        mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        accepted: usize,
    ) -> Result<OriginalQsaIndexCheckpoint<'ctx>> {
        let result = self
            .batch
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .commit_prefix(ws, self.workspace, accepted);
        let cleanup = self.close_outputs();
        combine(result, cleanup)
    }
    pub fn abort(self, ws: &mut NativeBatchWorkspace<'ctx>) -> Result<()> {
        self.seal(ws, 0).map(|_| ())
    }
    pub fn into_batch(mut self) -> Result<OriginalQsaIndexBatch<'index, 'weights, 'ctx>> {
        self.close_outputs()?;
        self.batch.take().ok_or(Error::ContextPoisoned)
    }
    fn close_outputs(&mut self) -> Result<()> {
        let mut result = Ok(());
        for b in &mut self.outputs {
            if let Some(b) = b.take() {
                if self.workspace.context.is_poisoned() {
                    std::mem::forget(b);
                    result = combine(result, Err(Error::ContextPoisoned))
                } else {
                    result = combine(result, b.release())
                }
            }
        }
        result
    }
}
impl Drop for OriginalQsaResidentScalarSelection<'_, '_, '_, '_> {
    fn drop(&mut self) {
        let _ = self.close_outputs();
    }
}
