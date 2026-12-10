//! Per-layer MoE prompt execution (OriginalMoePromptLayer): route order and counts, the copy-ring, MMQ and stream-all
//! expert executions, the slot-table upload and weighted combine finish; also Drop for OriginalMoePromptDevice.

use super::{
    A, BufferHandle, Command, Error, ExpertStreamLayer, MappedExpertBank, MmqWorkspace, NativeBatchWorkspace,
    OriginalDeviceBlock, OriginalLayerExpertSources, OriginalMoePromptDevice, OriginalMoePromptLayer, PrefillPhase,
    ResidentExpertBankSpan, Result, S, ScanTarget, blank, combine, common, kernel, phase,
};

impl Drop for OriginalMoePromptDevice<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

impl<'program, 'arena, 'loan, 'ctx> OriginalMoePromptLayer<'program, 'arena, 'loan, 'ctx> {
    /// Ascending expert IDs are produced by the actual GPU route and grouping.
    pub fn experts(&self) -> &[u32] {
        &self.order
    }
    /// Routed rows per expert of `experts()` (host-known from the route IDs the grouping already read).
    pub fn counts(&self) -> &[u32] {
        &self.counts
    }
    pub fn metadata_bytes(&self) -> Result<usize> {
        [self.order.capacity(), self.counts.capacity(), self.source_rows.capacity(), self.slot_map.capacity()]
            .into_iter()
            .try_fold(std::mem::size_of::<Self>(), |n, c| {
                n.checked_add(c.checked_mul(4).ok_or(Error::BudgetExceeded)?).ok_or(Error::BudgetExceeded)
            })
    }
    /// Same moved read is retained through both copy/compute drains and the
    /// caller's one final shared/combine finish.
    pub fn execute_original_copy_ring(
        &mut self,
        workspace: &mut MmqWorkspace<'ctx>,
        schedule: &mut crate::OriginalMmqCopySchedule<'ctx>,
        bank: std::rc::Rc<MappedExpertBank<'ctx>>,
        layer_sources: OriginalLayerExpertSources<'_>,
    ) -> Result<()> {
        let OriginalLayerExpertSources { layer, formats, sources } = layer_sources;
        self.check_sources(&bank, layer, sources)?;
        self.upload_slot_table()?;
        let mut program =
            workspace.prepare_original_expert_layer_device(&self.read, &self.counts, &self.source_rows)?;
        program.execute_original_copy_ring(
            &self.read,
            schedule,
            crate::RingExperts { layer, bank, formats, sources },
        )?;
        program.finish()?;
        self.completed_experts = self.order.len();
        Ok(())
    }
    /// EXPERIMENTAL (`LELEKA_PREFILL_RING_PREFETCH`): after this layer's copy ring
    /// drained, copy the experts `layer` (the next one) is predicted to miss into its ring's stage slots, through this
    /// layer's row lease. Returns how many were copied; never fails (the next ring copies whatever is missing).
    pub fn prefetch_ring_layer(
        &self,
        schedule: &mut crate::OriginalMmqCopySchedule<'ctx>,
        bank: &std::rc::Rc<MappedExpertBank<'ctx>>,
        layer: usize,
        sources: impl FnMut(u32) -> crate::PrefetchSource,
    ) -> usize {
        schedule.prefetch_ring_layer(crate::PrefetchTarget { read: &self.read, bank, layer }, sources)
    }
    pub fn execute_mmq(
        &mut self,
        workspace: &mut MmqWorkspace<'ctx>,
        bank: &MappedExpertBank<'ctx>,
        layer_sources: OriginalLayerExpertSources<'_>,
    ) -> Result<()> {
        let OriginalLayerExpertSources { layer, sources, .. } = layer_sources;
        self.check_sources(bank, layer, sources)?;
        let mut program =
            workspace.prepare_original_expert_layer_device(&self.read, &self.counts, &self.source_rows)?;
        for group in (0..self.order.len()).step_by(16) {
            let end = (group + 16).min(self.order.len());
            self.mmq_group(&mut program, group..end, bank, layer_sources)?;
            program.finish_group()?;
        }
        program.finish()?;
        self.completed_experts = self.order.len();
        Ok(())
    }
    /// Nothing was executed yet, one source triple per routed expert, in order, all resident in `bank` and of this
    /// `layer`.
    fn check_sources(
        &self,
        bank: &MappedExpertBank<'ctx>,
        layer: usize,
        sources: &[[ResidentExpertBankSpan; 3]],
    ) -> Result<()> {
        if self.completed_experts != 0 || sources.len() != self.order.len() {
            return Err(Error::InvalidQwenShape);
        }
        for (source, expert) in sources.iter().zip(&self.order) {
            if !bank.eligible(source) || source[0].expert() != *expert || !source_in_layer(source, layer) {
                return Err(Error::InvalidQwenShape);
            }
        }
        Ok(())
    }
    /// Stages the experts of one group and runs its grouped Down projection back into the prompt cache.
    fn mmq_group(
        &self,
        program: &mut crate::OriginalMmqLayer<'_, 'ctx>,
        experts: std::ops::Range<usize>,
        bank: &MappedExpertBank<'ctx>,
        layer_sources: OriginalLayerExpertSources<'_>,
    ) -> Result<()> {
        let OriginalLayerExpertSources { layer, formats, sources } = layer_sources;
        for index in experts {
            if !program.stage_expert_from_prompt_cache(&self.read, layer, self.order[index] as usize, formats)? {
                program.stage_expert_retained(formats, bank, &sources[index])?;
            }
        }
        let output = program.run_group()?;
        output.copy_group_down_to_prompt(&self.read)
    }
    /// The routed slot table's upload (read only by the combine kernel). The copy ring does it BEFORE its expert
    /// copies, because after the ring the chunk's expert stream has the host-to-device copy engine busy and a
    /// 327 KB upload then waits for several milliseconds behind it. Same bytes, same completion fence.
    pub(super) fn upload_slot_table(&mut self) -> Result<()> {
        if self.slot_uploaded {
            return Ok(());
        }
        let rows = self.read.lease();
        let t = rows.rows();
        let (slot, extent) = rows.span(PrefillPhase::Moe, "slot_dev")?;
        let bytes = self.program.widths.route_bytes(t);
        let slot = slot.checked_subspan(extent, 0, bytes)?;
        let mut staging = blank(bytes)?;
        for (value, word) in self.slot_map.iter().zip(staging.as_chunks_mut::<4>().0) {
            *word = value.to_le_bytes();
        }
        let guard = self.program.context.enter()?;
        let copy = self.program.context.driver.api.copy_from(slot, &staging);
        let wait = self.program.context.driver.api.synchronize();
        let pop = guard.finish();
        if wait.is_err() || pop.is_err() {
            std::mem::forget(staging);
            self.program.failed = true;
            self.program.context.poison();
            return combine(combine(copy, wait), pop).map(|()| unreachable!());
        }
        combine(combine(copy, wait), pop)?;
        self.slot_uploaded = true;
        Ok(())
    }
    pub fn finish(
        mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<OriginalDeviceBlock<'arena, 'loan, 'ctx>> {
        if self.completed_experts != self.order.len() || self.order.is_empty() {
            return Err(Error::InvalidQwenShape);
        }
        self.upload_slot_table()?;
        let (mut commands, bo, t) = self.combine_commands()?;
        self.program.scan(&mut commands, ScanTarget::float32(bo, t * self.program.widths.n), 0)?;
        self.program.run(workspace, commands, &["MoE combine"])?;
        self.tap_after_combine(bo);
        Ok(self.read.from_completed_block())
    }
    /// Diagnostic (`LELEKA_Q4_MOE_TAP=<dir>`): row 0 of the layer's MoE buffers after the combine, as
    /// `m<layer seq>-<name>.bin`: `mixedhigh` / `mixedlow` (BF16 images of the FFN input), `ids`, `w`, `shared`
    /// (before the scalar gate), `sg` (the scalar gate's logit), `dm` (the eight routed outputs), `slot` (their rows),
    /// `bo`. A failed read leaves its file out.
    fn tap_after_combine(&self, bo: BufferHandle) {
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let Some(directory) = std::env::var_os("LELEKA_Q4_MOE_TAP") else { return };
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let rows = self.read.lease();
        let m = self.program.widths;
        let ff = self.program.context.dims().ff;
        let spans: [(&str, Result<BufferHandle>, usize); 12] = [
            ("mixed", common(rows, S::Mixed, m.n * 4), m.n * 4),
            ("gu", phase(rows, "GU", m.used * 2 * ff * 4), m.used * 2 * ff * 4),
            ("h", phase(rows, "H", m.used * ff * 4), m.used * ff * 4),
            ("mixedhigh", common(rows, S::MixedHigh, m.n * 2), m.n * 2),
            ("mixedlow", common(rows, S::MixedLow, m.n * 2), m.n * 2),
            ("ids", phase(rows, "ids", m.used * 4), m.used * 4),
            ("w", phase(rows, "w", m.used * 4), m.used * 4),
            ("shared", phase(rows, "shared", m.n * 4), m.n * 4),
            ("sg", phase(rows, "sg", 4), 4),
            ("dm", phase(rows, "Dm", m.used * m.n * 4), m.used * m.n * 4),
            ("slot", Ok(bo), 0),
            ("bo", Ok(bo), m.n * 4),
        ];
        for (name, handle, bytes) in spans {
            let raw = match name {
                "slot" => self.slot_map.iter().take(m.used).flat_map(|v| v.to_le_bytes()).collect(),
                _ => match handle.and_then(|h| self.read_tap_bytes(h, bytes)) {
                    Ok(raw) => raw,
                    Err(_) => continue,
                },
            };
            let path = std::path::Path::new(&directory).join(format!("m{seq}-{name}.bin"));
            let _ = std::fs::write(path, raw);
        }
    }
    fn read_tap_bytes(&self, handle: BufferHandle, len: usize) -> Result<Vec<u8>> {
        let mut raw = blank(len)?;
        let context = self.program.context;
        let guard = context.enter()?;
        let copy = context.driver.api.copy_to(handle, &mut raw);
        let wait = context.driver.api.synchronize();
        let pop = guard.finish();
        combine(combine(copy, wait), pop)?;
        Ok(raw)
    }
    /// The slot_dev weighted combine kernel; also returns its output span and the row count.
    fn combine_commands(&self) -> Result<(Vec<Command>, BufferHandle, usize)> {
        let rows = self.read.lease();
        let t = rows.rows();
        let (slot, extent) = rows.span(PrefillPhase::Moe, "slot_dev")?;
        let m = self.program.widths;
        let slot = slot.checked_subspan(extent, 0, m.route_bytes(t))?;
        let bo = common(rows, S::Block, m.n * 4)?;
        let mut commands = Vec::new();
        kernel(
            &mut commands,
            false,
            6,
            t * m.n,
            vec![
                A::Address(phase(rows, "Dm", m.used * m.n * 4)?),
                A::Address(slot),
                A::Address(phase(rows, "w", m.used * 4)?),
                A::Address(phase(rows, "shared", m.n * 4)?),
                A::Address(phase(rows, "sg", 4)?),
                A::Address(bo),
                A::I64(t as i64),
            ],
        )?;
        Ok((commands, bo, t))
    }
}

impl<'program, 'arena, 'loan, 'ctx> OriginalMoePromptLayer<'program, 'arena, 'loan, 'ctx> {
    /// Same actual route/order and affine GR read; use global ascending issuer.
    /// Source/session/cancel authority is retained by the enclosing runtime scope.
    pub fn execute_original_stream_all(
        &mut self,
        workspace: &mut MmqWorkspace<'ctx>,
        forward: &mut crate::OriginalStreamAllForward<'_, '_, '_, '_, 'ctx>,
        stream_layer: ExpertStreamLayer,
    ) -> Result<()> {
        let ExpertStreamLayer { layer, formats, host_allowance } = stream_layer;
        if self.completed_experts != 0 {
            return Err(Error::InvalidQwenShape);
        }
        let mut program =
            workspace.prepare_original_expert_layer_device(&self.read, &self.counts, &self.source_rows)?;
        let layer = crate::OriginalStreamAllLayer { layer, experts: &self.order, formats };
        program.execute_original_stream_all(&self.read, forward, layer, host_allowance)?;
        program.finish()?;
        self.completed_experts = self.order.len();
        Ok(())
    }
}

/// Whether the first span of an expert triple is a tensor of `layer`.
fn source_in_layer(source: &[ResidentExpertBankSpan; 3], layer: usize) -> bool {
    matches!(
        source[0].role(),
        leleka_model_format::qwen4exp::TensorRole::Layer { layer: l, .. } if usize::from(l) == layer
    )
}
