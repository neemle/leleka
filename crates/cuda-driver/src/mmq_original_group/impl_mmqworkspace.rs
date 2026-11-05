//! Moved out of the parent module by STRA-338: impl MmqWorkspace.

#[allow(unused_imports)]
use super::*;

impl<'ctx> MmqWorkspace<'ctx> {
    /// Explicit eager selected-factory admission; never silently replaces a bank.
    pub fn enable_original_expert_groups(&mut self, capacity: u32) -> Result<()> {
        self.check()?;
        if self.original_group.is_some() {
            return Err(Error::InvalidProjectionShape);
        }
        let e = self.experiment.as_ref().ok_or(Error::ContextPoisoned)?;
        if e.original_functions.is_none() || e.original_fixups.is_none() {
            return Err(Error::UnsupportedProjection);
        }
        let bank = OriginalGroupBank::new(self.context, e.sms, capacity, false)?;
        self.original_group = Some(bank);
        Ok(())
    }
    /// The physical prefill arena supplies every X/ID/weight/GU/H/Q8/Down span.
    /// Only the actual SM-sized stream-K fixup workspace is separately owned.
    pub fn enable_original_expert_group_arena(&mut self, capacity: u32) -> Result<()> {
        self.check()?;
        if self.original_group.is_some() {
            return Err(Error::InvalidProjectionShape);
        }
        let e = self.experiment.as_ref().ok_or(Error::ContextPoisoned)?;
        if e.original_functions.is_none() || e.original_fixups.is_none() {
            return Err(Error::UnsupportedProjection);
        }
        self.original_group = Some(OriginalGroupBank::new(self.context, e.sms, capacity, true)?);
        Ok(())
    }
    pub fn original_expert_metadata_bytes(&self) -> Result<usize> {
        self.check()?;
        if self.original_group.is_none() {
            return Err(Error::UnsupportedProjection);
        }
        Ok(std::mem::size_of::<OriginalGroupBank<'ctx>>())
    }
    pub fn original_expert_capacity(&self) -> Result<u32> {
        self.check()?;
        Ok(self
            .original_group
            .as_ref()
            .ok_or(Error::UnsupportedProjection)?
            .capacity)
    }
    pub fn prepare_original_expert_layer<'lease>(
        &'lease mut self,
        values: &[f32],
        tokens: u32,
        counts: &[u32],
        sorted_source_rows: &[u32],
    ) -> Result<OriginalMmqLayer<'lease, 'ctx>> {
        self.check()?;
        let bank = self
            .original_group
            .as_ref()
            .ok_or(Error::UnsupportedProjection)?;
        if bank.arena_only
            || tokens == 0
            || tokens > bank.capacity
            || values.len() != tokens as usize * 2560
            || counts.is_empty()
            || counts.len() > 512
            || counts.iter().any(|n| *n == 0 || *n > tokens)
        {
            return Err(Error::InvalidProjectionShape);
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidQ8Activation);
        }
        let total = counts.iter().try_fold(0u32, |a, b| {
            a.checked_add(*b).ok_or(Error::InvalidProjectionShape)
        })?;
        if total
            != tokens
                .checked_mul(10)
                .ok_or(Error::InvalidProjectionShape)?
            || sorted_source_rows.len() != total as usize
            || sorted_source_rows.iter().any(|r| *r >= tokens)
        {
            return Err(Error::InvalidProjectionShape);
        }
        // Every actual source row appears exactly10 times; each expert's columns are
        // strictly increasing. This is transport geometry, not a route certificate.
        let mut uses = Vec::new();
        uses.try_reserve_exact(tokens as usize)
            .map_err(|_| Error::HostAllocation)?;
        uses.resize(tokens as usize, 0u8);
        let mut at = 0;
        for count in counts {
            let rows = &sorted_source_rows[at..at + *count as usize];
            if rows.windows(2).any(|w| w[0] >= w[1]) {
                return Err(Error::InvalidProjectionShape);
            }
            for r in rows {
                uses[*r as usize] = uses[*r as usize]
                    .checked_add(1)
                    .ok_or(Error::InvalidProjectionShape)?;
            }
            at += *count as usize;
        }
        if uses.iter().any(|n| *n != 10) {
            return Err(Error::InvalidProjectionShape);
        }
        let mut owned_counts = Vec::new();
        owned_counts
            .try_reserve_exact(counts.len())
            .map_err(|_| Error::HostAllocation)?;
        owned_counts.extend_from_slice(counts);
        let mut bounds = Vec::new();
        bounds
            .try_reserve_exact(counts.len() + 1)
            .map_err(|_| Error::HostAllocation)?;
        bounds.push(0u32);
        for n in counts {
            bounds.push(
                bounds
                    .last()
                    .copied()
                    .ok_or(Error::InvalidProjectionShape)?
                    + n,
            );
        }
        let mut bound_bytes = bytes((counts.len() + 1 + counts.len().div_ceil(16) * 17) * 4)?;
        for (i, n) in bounds.iter().enumerate() {
            bound_bytes[i * 4..i * 4 + 4].copy_from_slice(&n.to_le_bytes());
        }
        for g in 0..counts.len().div_ceil(16) {
            for i in 0..=16 {
                let n = bounds[(g * 16 + i).min(counts.len())] - bounds[g * 16];
                let at = (counts.len() + 1 + g * 17 + i) * 4;
                bound_bytes[at..at + 4].copy_from_slice(&n.to_le_bytes());
            }
        }
        let mut input = bytes(values.len() * 4)?;
        for (v, d) in values.iter().zip(input.as_chunks_mut::<4>().0) {
            *d = v.to_le_bytes();
        }
        let mut row_ids = bytes(sorted_source_rows.len() * 4)?;
        let mut identity = bytes(sorted_source_rows.len() * 4)?;
        for (i, r) in sorted_source_rows.iter().enumerate() {
            row_ids[i * 4..i * 4 + 4].copy_from_slice(&r.to_le_bytes());
            identity[i * 4..i * 4 + 4].copy_from_slice(&(i as u32).to_le_bytes());
        }
        let bank = self
            .original_group
            .as_mut()
            .ok_or(Error::UnsupportedProjection)?;
        for (index, src) in [
            (X, &input),
            (ROW_IDS, &row_ids),
            (IDENTITY, &identity),
            (BOUNDS, &bound_bytes),
        ] {
            bank.buffers[index]
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .copy_from_range(0, src)?;
        }
        // Actual indexed non-scatter quantization once for T*10 expert-order columns.
        let mut layer = OriginalMmqLayer {
            workspace: self,
            arena: None,
            counts: owned_counts,
            bounds,
            total,
            next: 0,
            staged: 0,
            formats: None,
            completed: false,
        };
        layer.quantize(X, XQ, total, 2560, Some(ROW_IDS))?;
        Ok(layer)
    }
    /// Quantize the real arena Mixed producer directly; no F32 host payload or
    /// per-row upload stands between GR and the indexed Q8 matrix.
    pub fn prepare_original_expert_layer_device<'lease>(
        &'lease mut self,
        read: &'lease crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        counts: &[u32],
        sorted_source_rows: &[u32],
    ) -> Result<OriginalMmqLayer<'lease, 'ctx>> {
        if !read.context_matches(self.context) || read.lease().is_failed() {
            return Err(Error::ContextMismatch);
        }
        let tokens = u32::try_from(read.rows()).map_err(|_| Error::InvalidProjectionShape)?;
        self.check()?;
        let bank = self
            .original_group
            .as_ref()
            .ok_or(Error::UnsupportedProjection)?;
        if !bank.arena_only
            || tokens == 0
            || tokens > bank.capacity
            || counts.is_empty()
            || counts.len() > 512
            || counts.iter().any(|n| *n == 0 || *n > tokens)
        {
            return Err(Error::InvalidProjectionShape);
        }
        let total = counts.iter().try_fold(0u32, |a, b| {
            a.checked_add(*b).ok_or(Error::InvalidProjectionShape)
        })?;
        if total
            != tokens
                .checked_mul(10)
                .ok_or(Error::InvalidProjectionShape)?
            || sorted_source_rows.len() != total as usize
            || sorted_source_rows.iter().any(|r| *r >= tokens)
        {
            return Err(Error::InvalidProjectionShape);
        }
        // Every actual source row appears exactly10 times; each expert's columns are
        // strictly increasing. This is transport geometry, not a route certificate.
        let mut uses = Vec::new();
        uses.try_reserve_exact(tokens as usize)
            .map_err(|_| Error::HostAllocation)?;
        uses.resize(tokens as usize, 0u8);
        let mut at = 0;
        for count in counts {
            let rows = &sorted_source_rows[at..at + *count as usize];
            if rows.windows(2).any(|w| w[0] >= w[1]) {
                return Err(Error::InvalidProjectionShape);
            }
            for r in rows {
                uses[*r as usize] = uses[*r as usize]
                    .checked_add(1)
                    .ok_or(Error::InvalidProjectionShape)?;
            }
            at += *count as usize;
        }
        if uses.iter().any(|n| *n != 10) {
            return Err(Error::InvalidProjectionShape);
        }
        let mut owned_counts = Vec::new();
        owned_counts
            .try_reserve_exact(counts.len())
            .map_err(|_| Error::HostAllocation)?;
        owned_counts.extend_from_slice(counts);
        let mut bounds = Vec::new();
        bounds
            .try_reserve_exact(counts.len() + 1)
            .map_err(|_| Error::HostAllocation)?;
        bounds.push(0u32);
        for n in counts {
            bounds.push(
                bounds
                    .last()
                    .copied()
                    .ok_or(Error::InvalidProjectionShape)?
                    + n,
            );
        }
        let mut bound_bytes = bytes((counts.len() + 1 + counts.len().div_ceil(16) * 17) * 4)?;
        for (i, n) in bounds.iter().enumerate() {
            bound_bytes[i * 4..i * 4 + 4].copy_from_slice(&n.to_le_bytes());
        }
        for g in 0..counts.len().div_ceil(16) {
            for i in 0..=16 {
                let n = bounds[(g * 16 + i).min(counts.len())] - bounds[g * 16];
                let at = (counts.len() + 1 + g * 17 + i) * 4;
                bound_bytes[at..at + 4].copy_from_slice(&n.to_le_bytes());
            }
        }
        let mut row_ids = bytes(sorted_source_rows.len() * 4)?;
        let mut identity = bytes(sorted_source_rows.len() * 4)?;
        for (i, r) in sorted_source_rows.iter().enumerate() {
            row_ids[i * 4..i * 4 + 4].copy_from_slice(&r.to_le_bytes());
            identity[i * 4..i * 4 + 4].copy_from_slice(&(i as u32).to_le_bytes());
        }
        // Every genuine destination span is admitted before the first metadata
        // upload. Source vectors remain alive through the one successful drain.
        let mut destinations = Vec::new();
        destinations
            .try_reserve_exact(3)
            .map_err(|_| Error::HostAllocation)?;
        for (index, src) in [
            (ROW_IDS, &row_ids),
            (IDENTITY, &identity),
            (BOUNDS, &bound_bytes),
        ] {
            let (h, n) = GroupArena::span(read, index)?;
            let h = h.checked_subspan(n, 0, src.len())?;
            h.validate_projection_extent(src.len(), 4)?;
            destinations.push((h, src.as_slice()));
        }
        let guard = self.context.enter()?;
        let mut copy = Ok(());
        for (h, src) in &destinations {
            copy = self.context.driver.api.copy_from(*h, src);
            if copy.is_err() {
                break;
            }
        }
        drop(destinations);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.is_err() || sync.is_err() || pop.is_err() {
            self.context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((row_ids, identity, bound_bytes));
        }
        combine(combine(copy, sync), pop)?;
        // Actual indexed non-scatter quantization once for T*10 expert-order columns.
        let mut layer = OriginalMmqLayer {
            workspace: self,
            arena: Some(read),
            counts: owned_counts,
            bounds,
            total,
            next: 0,
            staged: 0,
            formats: None,
            completed: false,
        };
        let (input, extent) = read
            .lease()
            .common_span(crate::original_prefill_arena::OriginalPromptSpan::Mixed)?;
        let amount = read
            .rows()
            .checked_mul(10240)
            .ok_or(Error::InvalidProjectionShape)?;
        let input = input.checked_subspan(extent, 0, amount)?;
        layer.quantize_device_mixed(input)?;
        Ok(layer)
    }
}
