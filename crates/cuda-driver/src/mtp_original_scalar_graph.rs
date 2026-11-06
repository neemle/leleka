//! Literal cached MtpDrafter prefill graph scheduling. All kernel ABI arguments
//! and real physical input/scratch/weight owners survive capture and replay.
use super::*;
impl<'ctx> OriginalMtpScalarPrefill<'ctx> {
    pub(super) fn upload_records(&mut self, staging: &mut Vec<(BufferHandle, Vec<u8>)>) -> Result<()> {
        self.pending_host.try_reserve(staging.len() + 1).map_err(|_| Error::HostAllocation)?;
        let zeros = zero_bytes(self.status.as_ref().ok_or(Error::ContextPoisoned)?.bytes)?;
        let status = self.status.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?;
        let count = staging.len();
        let mut handles = Vec::new();
        handles.try_reserve_exact(count).map_err(|_| Error::HostAllocation)?;
        self.pending_host.push(zeros);
        for (h, bytes) in staging.drain(..) {
            handles.push(h);
            self.pending_host.push(bytes);
        }
        let module = Rc::clone(self.modules[0].as_ref().ok_or(Error::ContextPoisoned)?);
        let base = self.pending_host.len() - count - 1;
        let host = &self.pending_host;
        let stream = self.stream.as_mut().ok_or(Error::ContextPoisoned)?;
        self.has_pending = true;
        stream.with_enqueue(|handle| {
            module.copy_host(status.qwen_address(), &host[base], handle)?;
            for (i, h) in handles.iter().enumerate() {
                module.copy_host(h.qwen_address(), &host[base + 1 + i], handle)?;
            }
            Ok(())
        })
    }
    pub(super) fn write_mapped(&self, tokens: &[i32], cell0: usize) -> Result<()> {
        let mut mapped = self.mapped.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        let m = mapped.as_mut().ok_or(Error::ContextPoisoned)?;
        for (row, token) in tokens.iter().enumerate() {
            let cell = cell0 + row;
            m.write(row * 4, &token.to_le_bytes())?;
            for (i, n) in [cell, cell + 1, (cell + 1) / 4, cell + 1].into_iter().enumerate() {
                m.write(self.max_t * 4 + (row * 4 + i) * 4, &(n as i32).to_le_bytes())?;
            }
            for head in 0..24 {
                m.write(self.max_t * 20 + (row * 24 + head) * 4, &(cell as i32).to_le_bytes())?;
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_group(
        &mut self,
        t: usize,
        group: usize,
        mapped: bool,
        weights: &Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
        ring: &MtpOriginalInt8<'ctx>,
        commands: &mut Vec<ScalarCommand>,
        copies: &mut [ScalarCommand],
        tokens: &[i32],
        cell0: usize,
    ) -> Result<()> {
        let key = OriginalGraphKey::MtpPrefill { rows: t as u8, device_inputs: !mapped };
        let found = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?.find_mut(key)?.is_some();
        if !found {
            let mut modules = Vec::new();
            modules.try_reserve_exact(6).map_err(|_| Error::HostAllocation)?;
            for m in &self.modules {
                modules.push(Rc::clone(m.as_ref().ok_or(Error::ContextPoisoned)?));
            }
            let modules: [Rc<Module>; 6] = modules.try_into().map_err(|_| Error::InvalidSize)?;
            let resources = GraphResources {
                context: self.context,
                modules,
                scratch: Rc::clone(self.scratch.as_ref().ok_or(Error::ContextPoisoned)?),
                records: Rc::clone(self.records.as_ref().ok_or(Error::ContextPoisoned)?),
                status: Rc::clone(self.status.as_ref().ok_or(Error::ContextPoisoned)?),
                mapped: Rc::clone(&self.mapped),
                ring: ring.retain_physical_resources()?,
                weights: Rc::clone(weights),
                commands: std::mem::take(commands),
            };
            let mut charge = std::mem::size_of::<GraphResources<'ctx>>()
                + resources.commands.capacity() * std::mem::size_of::<ScalarCommand>();
            for c in &resources.commands {
                if let ScalarCommand::Kernel { args, .. } = c {
                    charge = charge.checked_add(args.metadata_bytes()).ok_or(Error::BudgetExceeded)?;
                }
            }
            if charge > 512 * 1024 {
                return Err(Error::BudgetExceeded);
            }
            self.graph_metadata_bytes = self.graph_metadata_bytes.checked_add(charge).ok_or(Error::BudgetExceeded)?;
            let graphs = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?;
            let stream = self.stream.as_mut().ok_or(Error::ContextPoisoned)?;
            graphs.record(
                key,
                stream,
                || Ok(resources),
                |capture, r| {
                    let handle = capture.stream_handle(r.context)?;
                    for command in &mut r.commands {
                        match command {
                            ScalarCommand::Kernel { asset, index, grid, block, shared, args } => {
                                r.modules[*asset].launch(*index, *grid, *block, *shared, handle, args)?
                            }
                            ScalarCommand::Copy { .. } => return Err(Error::InvalidQwenShape),
                        }
                    }
                    Ok(())
                },
            )?;
        }
        if mapped {
            self.write_mapped(tokens, cell0)?;
        }
        self.has_pending = true;
        // These are the four literal Original copies before each device-input graph;
        // mapped mode keeps only the actual Rin copy outside the captured copy kernels.
        let module = Rc::clone(self.modules[0].as_ref().ok_or(Error::ContextPoisoned)?);
        self.stream.as_mut().ok_or(Error::ContextPoisoned)?.with_enqueue(|stream| {
            for copy in copies {
                match copy {
                    ScalarCommand::Copy { dst, src, bytes } => module.copy(*dst, *src, *bytes, stream)?,
                    ScalarCommand::Kernel { .. } => return Err(Error::InvalidQwenShape),
                }
            }
            Ok(())
        })?;
        let graph = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?.find_mut(key)?.ok_or(Error::ContextPoisoned)?;
        graph.enqueue(self.stream.as_ref().ok_or(Error::ContextPoisoned)?)?;
        // Extra full-finite safety timeline: whole actual flags copied after this
        // replay, before any following replay resets scratch. No host fence/readback.
        let status = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        let h = status.handle.ok_or(Error::ContextPoisoned)?;
        let dst = h.checked_subspan(status.bytes, (group + 1) * SCALAR_FLAGS * 4, SCALAR_FLAGS * 4)?;
        self.stream
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .with_enqueue(|stream| module.copy(dst.qwen_address(), h.qwen_address(), SCALAR_FLAGS * 4, stream))
    }
    pub(super) fn drain_graphs(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<()> {
        let drained = self.stream.as_ref().ok_or(Error::ContextPoisoned)?.synchronize_with_receipt();
        let receipt = match drained {
            Ok(r) => r,
            Err(e) => {
                self.poison();
                workspace.mark_failed();
                rows.mark_failed();
                let host = std::mem::take(&mut self.pending_host);
                std::mem::forget(host);
                return Err(e);
            }
        };
        for t in 1..=self.max_t {
            for inputs in [false, true] {
                let key = OriginalGraphKey::MtpPrefill { rows: t as u8, device_inputs: inputs };
                if let Some(g) = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?.find_mut(key)? {
                    g.resources_after_stream_drain(&receipt)?;
                }
            }
        }
        self.has_pending = false;
        self.pending_host.clear();
        let status = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        let handle = status.handle.ok_or(Error::ContextPoisoned)?;
        let mut readback = zero_bytes(status.bytes)?;
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(e) => {
                self.poison();
                workspace.mark_failed();
                rows.mark_failed();
                return Err(e);
            }
        };
        let copy = self.context.driver.api.copy_to(handle, &mut readback);
        let pop = guard.finish();
        if copy.is_err() || pop.is_err() {
            self.poison();
            workspace.mark_failed();
            rows.mark_failed();
        }
        if pop.is_err() {
            std::mem::forget(readback);
            return combine(copy, pop);
        }
        combine(copy, pop)?;
        // Timeline is chronological groups, then exact stage order; scratch flags at
        // index0 are deliberately excluded from arbitration.
        for bytes in readback[SCALAR_FLAGS * 4..].chunks_exact(4) {
            let f = u32::from_le_bytes(bytes.try_into().map_err(|_| Error::InvalidSize)?);
            if f > 1 {
                self.poison();
                return Err(Error::InvalidDriverValue("Original scalar MTP status"));
            }
            if f != 0 {
                return Err(Error::NonFiniteMmqOutput("Original scalar MTP"));
            }
        }
        Ok(())
    }
}
