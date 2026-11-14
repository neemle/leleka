//! Grouped activation flow of the resident MmqWorkspace: gather of expert rows, gate/up with SwiGLU, down
//! projection and bounded copies of finite Down columns into ten-slot packets. Also the Drop of the workspace.

use super::{
    CHUNK, DOWN, DOWN_Q8, DeviceBuffer, DownCopyHandles, Error, FiniteMmqOutput, FixedOperation, GATE, GROUP, HIDDEN,
    IDS, Layout, MmqChunkActivation, MmqFormat, MmqGroupActivation, MmqHidden, MmqWeights, MmqWorkspace,
    ProjectionSlots, QueuedCommand, Result, UP, combine, commands, ffi,
};

impl Drop for MmqWorkspace<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl<'ctx> MmqChunkActivation<'_, 'ctx> {
    pub fn gather_gate_up<'lease>(&'lease mut self, indices: &[u32]) -> Result<MmqGroupActivation<'lease, 'ctx>> {
        self.workspace.check()?;
        if !gather_indices_admitted(indices, self.tokens) {
            return Err(Error::InvalidProjectionShape);
        }
        let t = indices.len() as u32;
        let l = MmqFormat::Iq3XxsGateUp.layout(t)?;
        let tokens = self.tokens;
        let w = &mut *self.workspace;
        let r = Self::gather_group(w, tokens, indices, l, t);
        w.fail(r)?;
        Ok(MmqGroupActivation { workspace: w, tokens: t, original: self.original })
    }
    fn gather_group(w: &mut MmqWorkspace<'ctx>, tokens: u32, indices: &[u32], l: Layout, t: u32) -> Result<()> {
        Self::upload_gather_ids(w, indices)?;
        let (source, out, ids) = Self::gather_handles(w, tokens, l)?;
        let mut commands = commands()?;
        commands.push(w.zero_command(GROUP, l.packed)?);
        commands.push(QueuedCommand::Helper(
            w.kernel(2)?,
            (l.payload / 4) as u32,
            ffi::MmqResidentArguments::gather(
                source,
                ids,
                out,
                ffi::MmqGatherShape { total: tokens, group: t, blocks: l.padded_columns / 128 },
            ),
        ));
        w.finish_finite(commands, GROUP, l.payload / 144, true)
    }
    fn upload_gather_ids(w: &mut MmqWorkspace<'ctx>, indices: &[u32]) -> Result<()> {
        let mut ids = [0u8; 256];
        for (i, x) in indices.iter().enumerate() {
            ids[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        w.buffers[IDS].as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&ids)
    }
    fn gather_handles(
        w: &MmqWorkspace<'ctx>,
        tokens: u32,
        l: Layout,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle)> {
        let source = w.handle(CHUNK, MmqFormat::Iq3XxsGateUp.layout(tokens)?.packed, 16)?;
        let out = w.handle(GROUP, l.packed, 16)?;
        let ids = w.handle(IDS, 256, 4)?;
        for (a, an, b, bn) in
            [(source, w.buffer(CHUNK)?.bytes, out, w.buffer(GROUP)?.bytes), (ids, 256, out, w.buffer(GROUP)?.bytes)]
        {
            if a.overlaps(an, b, bn) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok((source, out, ids))
    }
}
fn gather_indices_admitted(indices: &[u32], tokens: u32) -> bool {
    !(indices.is_empty()
        || indices.len() > 64
        || indices.iter().any(|i| *i >= tokens)
        || indices.windows(2).any(|w| w[0] >= w[1]))
}
impl<'lease, 'ctx> MmqGroupActivation<'lease, 'ctx> {
    fn admits(&self, format: MmqFormat) -> bool {
        matches!(format, MmqFormat::Iq3XxsGateUp | MmqFormat::Iq2SGateUp)
            || (self.original
                && matches!(format, MmqFormat::Iq3SGateUp | MmqFormat::Iq4XsGateUp | MmqFormat::Iq4NlGateUp))
    }
    pub fn gate_up(self, gate: &MmqWeights<'_>, up: &MmqWeights<'_>) -> Result<MmqHidden<'lease, 'ctx>> {
        if !self.admits(gate.format) || !self.admits(up.format) {
            return Err(Error::InvalidProjectionShape);
        }
        let w = self.workspace;
        let t = self.tokens;
        if !self.original
            && w.native_integer.is_some()
            && (gate.format != MmqFormat::Iq3XxsGateUp || up.format != MmqFormat::Iq3XxsGateUp)
        {
            return Err(Error::UnsupportedProjection);
        }
        let r = Self::project_swiglu(w, gate, up, t, self.original);
        w.fail(r)?;
        Ok(MmqHidden { workspace: w, tokens: t, original: self.original })
    }
    fn project_swiglu(
        w: &mut MmqWorkspace<'ctx>,
        gate: &MmqWeights<'_>,
        up: &MmqWeights<'_>,
        t: u32,
        original: bool,
    ) -> Result<()> {
        if original {
            w.project_with_operator(gate, ProjectionSlots { packed: GROUP, out: GATE }, t, true)?;
            w.project_with_operator(up, ProjectionSlots { packed: GROUP, out: UP }, t, true)?;
        } else {
            w.project(gate, GROUP, GATE, t)?;
            w.project(up, GROUP, UP, t)?;
        }
        Self::swiglu_hidden(w, t)
    }
    fn swiglu_hidden(w: &mut MmqWorkspace<'ctx>, t: u32) -> Result<()> {
        let (a, b, c) = Self::swiglu_handles(w, t)?;
        let guard = w.context.enter()?;
        let k = combine(w.context.fixed_kernel(FixedOperation::GroupedSwiglu), guard.finish())?;
        let mut commands = commands()?;
        commands.push(QueuedCommand::Swiglu(k.function, t, ffi::ProjectionArguments::new(a, b, c, 640, 640)));
        w.finish_finite(commands, HIDDEN, t as usize * 640, false)
    }
}
impl<'ctx> MmqGroupActivation<'_, 'ctx> {
    fn swiglu_handles(
        w: &MmqWorkspace<'ctx>,
        t: u32,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle)> {
        let a = w.handle(GATE, t as usize * 2560, 4)?;
        let b = w.handle(UP, t as usize * 2560, 4)?;
        let c = w.handle(HIDDEN, t as usize * 2560, 4)?;
        if c.overlaps(w.buffer(HIDDEN)?.bytes, a, w.buffer(GATE)?.bytes)
            || c.overlaps(w.buffer(HIDDEN)?.bytes, b, w.buffer(UP)?.bytes)
        {
            return Err(Error::OutputAliasesInput);
        }
        Ok((a, b, c))
    }
}
impl<'lease, 'ctx> MmqHidden<'lease, 'ctx> {
    pub fn down(self, weights: &MmqWeights<'_>) -> Result<FiniteMmqOutput<'lease, 'ctx>> {
        if !matches!(weights.format, MmqFormat::Iq4NlDown | MmqFormat::Q2Down) {
            return Err(Error::InvalidProjectionShape);
        }
        let w = self.workspace;
        let t = self.tokens;
        let r = (|| {
            let l = weights.format.layout(t)?;
            if self.original {
                w.quantize_with_operator(HIDDEN, DOWN_Q8, l, true)?;
                w.project_with_operator(weights, ProjectionSlots { packed: DOWN_Q8, out: DOWN }, t, true)
            } else {
                w.quantize(HIDDEN, DOWN_Q8, l)?;
                if w.native_integer.is_some() {
                    w.project_native_down(weights, t)
                } else {
                    w.project(weights, DOWN_Q8, DOWN, t)
                }
            }
        })();
        w.fail(r)?;
        Ok(FiniteMmqOutput { workspace: w, tokens: t })
    }
}
/// One Down column copy: the column, the destination packet and its slot.
struct DownCopyRequest<'a, 'b> {
    column: u32,
    destination: &'a DeviceBuffer<'b>,
    slot: u32,
}
impl FiniteMmqOutput<'_, '_> {
    pub fn tokens(&self) -> u32 {
        self.tokens
    }
    pub fn copy_down_column_to_slot(&self, column: u32, destination: &mut DeviceBuffer<'_>, slot: u32) -> Result<()> {
        self.copy_down_columns_to_slots(&mut [(column, destination, slot)])
    }
    /// Copy a bounded group of actual finite Down columns into disjoint whole
    /// ten-slot packets. All copies finish before return; the caller publishes
    /// its route/coverage proofs only after this method succeeds.
    pub fn copy_down_columns_to_slots(&self, copies: &mut [(u32, &mut DeviceBuffer<'_>, u32)]) -> Result<()> {
        let w = &*self.workspace;
        w.check()?;
        if copies.is_empty() || copies.len() > 64 || copies.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
            return Err(Error::InvalidProjectionShape);
        }
        let handles = self.admit_down_copies(copies)?;
        Self::run_down_copies(w, &handles)
    }
    fn admit_down_copies(&self, copies: &[(u32, &mut DeviceBuffer<'_>, u32)]) -> Result<Vec<DownCopyHandles>> {
        let w = &*self.workspace;
        let source = w.handle(DOWN, self.tokens as usize * 10240, 4)?;
        let mut handles = Vec::new();
        handles.try_reserve_exact(copies.len()).map_err(|_| Error::HostAllocation)?;
        // No device operation occurs until every owner/span is admitted.
        for (column, destination, slot) in copies.iter() {
            let request = DownCopyRequest { column: *column, destination, slot: *slot };
            let entry = self.admit_down_copy(source, &handles, request)?;
            handles.push(entry);
        }
        Ok(handles)
    }
    fn down_target(&self, column: u32, destination: &DeviceBuffer<'_>, slot: u32) -> Result<ffi::BufferHandle> {
        if column >= self.tokens || slot >= 10 || destination.bytes != 102400 {
            return Err(Error::InvalidProjectionShape);
        }
        if !std::ptr::eq(self.workspace.context, destination.context) {
            return Err(Error::ContextMismatch);
        }
        let target = destination.handle.ok_or(Error::ContextPoisoned)?;
        target.validate_projection_extent(102400, 4)?;
        Ok(target)
    }
    fn admit_down_copy(
        &self,
        source: ffi::BufferHandle,
        handles: &[DownCopyHandles],
        request: DownCopyRequest<'_, '_>,
    ) -> Result<DownCopyHandles> {
        let DownCopyRequest { column, destination, slot } = request;
        let w = &*self.workspace;
        let target = self.down_target(column, destination, slot)?;
        if source.overlaps(w.buffer(DOWN)?.bytes, target, 102400)
            || handles.iter().any(|(whole, _, _): &DownCopyHandles| whole.overlaps(102400, target, 102400))
        {
            return Err(Error::OutputAliasesInput);
        }
        let part = source.checked_subspan(w.buffer(DOWN)?.bytes, column as usize * 10240, 10240)?;
        Ok((target, target.moe_down_slot(slot)?, part))
    }
    fn run_down_copies(w: &MmqWorkspace<'_>, handles: &[DownCopyHandles]) -> Result<()> {
        let guard = w.context.enter()?;
        let mut copy = Ok(());
        for (_, target, source) in handles {
            copy = w.context.driver.api.copy_moe_down(*target, *source);
            if copy.is_err() {
                break;
            }
        }
        let sync = w.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.is_err() || sync.is_err() || pop.is_err() {
            w.context.poisoned.set(true);
        }
        // These are value-only handles; actual allocations stay borrowed and
        // context poisoning prevents uncertain release/reuse after any failure.
        combine(combine(copy, sync), pop)
    }
}
