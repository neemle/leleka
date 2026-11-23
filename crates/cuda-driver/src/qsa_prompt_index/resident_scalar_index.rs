//! Literal T1 native append/FP32 decode scores over the actual live index.
//! Host scalar projection inputs are genuine inputs, never prior-state images.
use super::{
    ArenaRows, CAP, Context, DECODE_POSTOPS, DeviceBuffer, Error, INDEX, IndexProgramSpans, Module,
    NativeBatchWorkspace, OriginalQsaIndexBatch, OriginalQsaIndexCheckpoint, OriginalQsaResidentIndex, POSTOPS,
    QsaPromptIndexWorkspace, RESERVE, ResidentContinuation, Result, SELECT, combine, encode, ffi, max_blocks, sizes,
};
use leleka_context::geometry::QsaGeometry;
type Outputs<'ctx> = [Option<DeviceBuffer<'ctx>>; 5];
pub struct OriginalQsaResidentScalarIndex<'ctx> {
    workspace: QsaPromptIndexWorkspace<'ctx>,
}
/// The index buffers of a scalar index: the image is four 4-byte placeholders.
fn scalar_index_sizes(geometry: QsaGeometry) -> [usize; 11] {
    let mut sizes = sizes(geometry);
    for n in &mut sizes[..4] {
        *n = 4;
    }
    sizes[4] = 608;
    sizes[7] = 49152;
    sizes[8] = 2048;
    sizes[9] = max_blocks(geometry) * 4;
    sizes
}
/// The sizes of the five outputs: K, V, the query, the selected ids and the finite flags.
fn output_sizes() -> [usize; 5] {
    [2048, 2048, 24576, CAP * 4, 16]
}
impl<'ctx> Context<'ctx> {
    pub fn original_qsa_resident_scalar_index(&'ctx self) -> Result<OriginalQsaResidentScalarIndex<'ctx>> {
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if [INDEX, SELECT, POSTOPS, DECODE_POSTOPS].iter().any(|x| x.starts_with(b"// UNSEALED")) {
            return Err(Error::UnsupportedQwenOperation);
        }
        let sizes = scalar_index_sizes(self.serving_geometry());
        self.admit_scalar_index(&sizes)?;
        let mut workspace = QsaPromptIndexWorkspace {
            capacity: 1,
            sizes,
            context: self,
            buffers: std::array::from_fn(|_| None),
            module: None,
            late: None,
            failed: false,
        };
        if let Err(primary) = self.load_scalar_index(&mut workspace, sizes) {
            return combine(Err(primary), workspace.close());
        }
        Ok(OriginalQsaResidentScalarIndex { workspace })
    }
    fn admit_scalar_index(&self, sizes: &[usize; 11]) -> Result<()> {
        let bytes = sizes.iter().try_fold(0usize, |sum, n| sum.checked_add(*n).ok_or(Error::BudgetExceeded))?;
        let peak = bytes.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if self.allocated_bytes().checked_add(peak).is_none_or(|n| n > self.budget_bytes())
            || self.memory_info()?.0 < peak
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    fn load_scalar_index(&'ctx self, workspace: &mut QsaPromptIndexWorkspace<'ctx>, sizes: [usize; 11]) -> Result<()> {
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
    }
}
pub struct OriginalQsaResidentScalarSelection<'lease, 'index, 'weights, 'ctx> {
    workspace: &'lease mut QsaPromptIndexWorkspace<'ctx>,
    outputs: [Option<DeviceBuffer<'ctx>>; 5],
    batch: Option<OriginalQsaIndexBatch<'index, 'weights, 'ctx>>,
}
/// The host projection rows of one scalar decode step: raw index scores, K, V, full Q and the index query.
#[derive(Clone, Copy)]
pub struct ScalarStepRows<'a> {
    pub raw: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub qfull: &'a [f32],
    pub index_q: &'a [f32],
}
impl ScalarStepRows<'_> {
    fn check(&self) -> Result<()> {
        let Self { raw, k, v, qfull, index_q } = *self;
        if raw.len() != 128 || k.len() != 512 || v.len() != 512 || qfull.len() != 12288 || index_q.len() != 512 {
            return Err(Error::InvalidQwenShape);
        }
        if [raw, k, v, qfull, index_q].iter().any(|x| x.iter().any(|v| !v.is_finite())) {
            return Err(Error::NonFiniteMmqOutput("QSA native scalar input"));
        }
        Ok(())
    }
}
/// A scalar output must not overlap the workspace, the norm weights or the outputs before it.
fn output_clear_of_others(
    (i, h): (usize, ffi::BufferHandle),
    gamma: &[ffi::BufferHandle; 4],
    handles: &[ffi::BufferHandle; 5],
) -> Result<()> {
    let sizes = output_sizes();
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
    Ok(())
}
fn check_outputs(
    workspace: &QsaPromptIndexWorkspace<'_>,
    ws: &NativeBatchWorkspace<'_>,
    gamma: &[ffi::BufferHandle; 4],
    handles: &[ffi::BufferHandle; 5],
) -> Result<()> {
    let sizes = output_sizes();
    for (i, h) in handles.iter().enumerate() {
        h.validate_projection_extent(sizes[i], 4)?;
        ws.reject_alias(*h, sizes[i])?;
        for b in workspace.buffers.iter().flatten() {
            if h.overlaps(sizes[i], b.handle.ok_or(Error::ContextPoisoned)?, b.len()) {
                return Err(Error::OutputAliasesInput);
            }
        }
        output_clear_of_others((i, *h), gamma, handles)?;
    }
    Ok(())
}
/// Release the outputs after `primary`; they and the raw rows are leaked on a poisoned context.
fn abort_scalar<'ctx, T>(
    context: &Context<'ctx>,
    resident: &mut OriginalQsaResidentIndex<'ctx>,
    ws: &mut NativeBatchWorkspace<'ctx>,
    (start, outputs, raw_rows): (&OriginalQsaIndexCheckpoint<'ctx>, Outputs<'ctx>, DeviceBuffer<'ctx>),
    primary: Error,
) -> Result<T> {
    let cleanup = resident.restore_private(ws, start);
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
    combine(Err(primary), cleanup)
}
impl<'ctx> OriginalQsaResidentScalarIndex<'ctx> {
    pub fn allocated_bytes(&self) -> usize {
        self.workspace.allocated_bytes()
    }
    pub fn is_failed(&self) -> bool {
        self.workspace.is_failed()
    }
    /// Appends one decode row to the live index from `rows` and selects its blocks.
    pub fn prepare<'lease, 'index, 'weights>(
        &'lease mut self,
        from: ResidentContinuation<'index, '_, 'ctx>,
        rows: ScalarStepRows<'_>,
        weights: [&'weights DeviceBuffer<'ctx>; 4],
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<OriginalQsaResidentScalarSelection<'lease, 'index, 'weights, 'ctx>> {
        let ResidentContinuation { resident, prior } = from;
        let (inputs, context) = (rows, self.workspace.context);
        let p = Self::check_scalar(resident, prior, context, &inputs)?;
        let gamma = resident.placed(&mut self.workspace, |w| w.weights(weights, ws))?;
        let start = resident.checkpoint(ws)?;
        let raw_rows = context.allocate(512)?;
        let (outputs, handles) = self.stage_outputs(context, &inputs)?;
        let copied = self.run_scalar(resident, ws, (p, gamma, handles), &raw_rows)?;
        if let Err(primary) = copied {
            return abort_scalar(context, resident, ws, (&start, outputs, raw_rows), primary);
        }
        resident.provisional_end(p + 1);
        let batch = OriginalQsaIndexBatch { owner: resident, start, raw: Some(raw_rows), gamma: weights[3], rows: 1 };
        Ok(OriginalQsaResidentScalarSelection { workspace: &mut self.workspace, outputs, batch: Some(batch) })
    }
    /// The position of the step, once the index, the inputs and the device budget admit it.
    fn check_scalar(
        resident: &OriginalQsaResidentIndex<'ctx>,
        prior: &OriginalQsaIndexCheckpoint<'ctx>,
        context: &'ctx Context<'ctx>,
        inputs: &ScalarStepRows<'_>,
    ) -> Result<usize> {
        resident.validate_checkpoint(prior)?;
        let p = prior.next_position();
        if resident.in_flight
            || resident.unpublished
            || resident.next_position() != p
            || p >= context.serving_geometry().cells()
            || !std::ptr::eq(resident.context, context)
        {
            return Err(Error::InvalidQwenShape);
        }
        inputs.check()?;
        Self::admit_scalar_budget(context)?;
        Ok(p)
    }
    fn admit_scalar_budget(context: &Context<'_>) -> Result<()> {
        let peak = 2564 + 512 + (512 * 2 + 6144 + CAP + 4) * 4 + RESERVE;
        if context.allocated_bytes().checked_add(peak).is_none_or(|n| n > context.budget_bytes())
            || context.memory_info()?.0 < peak
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    /// The five output buffers with K and V uploaded, and the inputs uploaded into the index workspace.
    fn stage_outputs(
        &mut self,
        context: &'ctx Context<'ctx>,
        inputs: &ScalarStepRows<'_>,
    ) -> Result<(Outputs<'ctx>, [ffi::BufferHandle; 5])> {
        let mut outputs: Outputs<'ctx> = std::array::from_fn(|_| None);
        if let Err(primary) = self.fill_outputs(context, &mut outputs, inputs) {
            for b in outputs.into_iter().flatten() {
                let _ = b.release();
            }
            return Err(primary);
        }
        let handles =
            std::array::from_fn(|i| outputs[i].as_ref().and_then(|b| b.handle).expect("allocated actual owner"));
        Ok((outputs, handles))
    }
    fn fill_outputs(
        &mut self,
        context: &'ctx Context<'ctx>,
        outputs: &mut Outputs<'ctx>,
        inputs: &ScalarStepRows<'_>,
    ) -> Result<()> {
        for (i, n) in output_sizes().into_iter().enumerate() {
            outputs[i] = Some(context.allocate(n)?)
        }
        for (i, values) in [(0, inputs.k), (1, inputs.v)] {
            outputs[i].as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&encode(values)?)?;
        }
        self.workspace.upload(4, inputs.raw)?;
        self.workspace.upload(7, inputs.qfull)?;
        self.workspace.upload(8, inputs.index_q)?;
        Ok(())
    }
    /// Run the append/score program in the resident image, then copy the raw rows. The outer error leaves the image in
    /// flight (the retained buffer or the raw span is unusable); the inner one is to be rolled back by the caller.
    fn run_scalar(
        &mut self,
        resident: &mut OriginalQsaResidentIndex<'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        (p, gamma, handles): (usize, [ffi::BufferHandle; 4], [ffi::BufferHandle; 5]),
        raw_rows: &DeviceBuffer<'ctx>,
    ) -> Result<Result<()>> {
        resident.in_flight = true;
        resident.unpublished = true;
        let operation = resident.placed(&mut self.workspace, |workspace| {
            check_outputs(workspace, ws, &gamma, &handles)?;
            let (raw, qfull, iq) = (workspace.handle(4, 512)?, workspace.handle(7, 49152)?, workspace.handle(8, 2048)?);
            let rows = ArenaRows {
                first_position: p as u32,
                row_count: 1,
                raw_scores: raw,
                full_query: qfull,
                index_query: iq,
            };
            workspace.run_resident_arena(rows, IndexProgramSpans { norm_weights: gamma, outputs: handles }, ws, true)
        });
        if let Err(primary) = operation {
            return Ok(Err(primary));
        }
        let retained = raw_rows.handle.ok_or(Error::ContextPoisoned)?;
        let raw_h = self.workspace.handle(4, 512)?;
        Ok(resident.copy_ranges(ws, &[(raw_h, retained, 512)]))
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
impl<'lease, 'index, 'weights, 'ctx> OriginalQsaResidentScalarSelection<'lease, 'index, 'weights, 'ctx> {
    pub fn first_position(&self) -> usize {
        self.batch.as_ref().map_or(0, OriginalQsaIndexBatch::first_position)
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
        let result = self.batch.as_mut().ok_or(Error::ContextPoisoned)?.commit_prefix(ws, self.workspace, accepted);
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
