//! Original expert grouping API of MmqWorkspace: enables the group bank or arena-only mode, and prepares a layer by
//! uploading routes (host or device), validating expert counts, and quantizing the Mixed rows into indexed Q8.

use super::{
    BOUNDS, Error, GroupArena, GroupWidths, IDENTITY, MmqWorkspace, OriginalGroupBank, OriginalMmqLayer, QuantizeSlots,
    ROW_IDS, Result, X, XQ, bytes, combine, ffi,
};
use leleka_model_format::qwen4exp::ServedExpertForm;

impl<'ctx> MmqWorkspace<'ctx> {
    /// A group bank enabled after this call also multiplies the routed experts of weight files, served in `form`.
    /// Without it the bank loads and charges exactly what a GGUF expert bank needs.
    pub fn serve_weight_file_experts(&mut self, form: ServedExpertForm) {
        self.weight_file_experts = Some(form);
    }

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
        let bank = OriginalGroupBank::new(self.context, e.sms, capacity, false, self.weight_file_experts)?;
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
        let bank = OriginalGroupBank::new(self.context, e.sms, capacity, true, self.weight_file_experts)?;
        self.original_group = Some(bank);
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
        Ok(self.original_group.as_ref().ok_or(Error::UnsupportedProjection)?.capacity)
    }
    pub fn prepare_original_expert_layer<'lease>(
        &'lease mut self,
        values: &[f32],
        tokens: u32,
        counts: &[u32],
        sorted_source_rows: &[u32],
    ) -> Result<OriginalMmqLayer<'lease, 'ctx>> {
        self.check_host_route(values, tokens, counts)?;
        let plan = RoutePlan::new(counts, sorted_source_rows, tokens)?;
        self.upload_route_host(values, sorted_source_rows, &plan)?;
        let total = plan.total;
        // Actual indexed non-scatter quantization once for T*10 expert-order columns.
        let mut layer = OriginalMmqLayer {
            workspace: self,
            arena: None,
            counts: plan.counts,
            bounds: plan.bounds,
            total,
            next: 0,
            staged: 0,
            formats: None,
            completed: false,
        };
        let hidden = GroupWidths::active().hidden();
        layer.quantize(QuantizeSlots { input: X, packed: XQ, ids: Some(ROW_IDS) }, total, hidden)?;
        Ok(layer)
    }

    /// The bank takes host activations; shapes, counts and values are the closed ones.
    fn check_host_route(&self, values: &[f32], tokens: u32, counts: &[u32]) -> Result<()> {
        self.check()?;
        let bank = self.original_group.as_ref().ok_or(Error::UnsupportedProjection)?;
        let hidden = GroupWidths::active().hidden() as usize;
        if bank.arena_only || tokens == 0 || tokens > bank.capacity || values.len() != tokens as usize * hidden {
            return Err(Error::InvalidProjectionShape);
        }
        check_route_counts(counts, tokens)?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidQ8Activation);
        }
        Ok(())
    }

    /// Uploads the activations, row ids, identity and bounds into the bank buffers.
    fn upload_route_host(&mut self, values: &[f32], sorted_source_rows: &[u32], plan: &RoutePlan) -> Result<()> {
        let mut input = bytes(values.len() * 4)?;
        for (v, d) in values.iter().zip(input.as_chunks_mut::<4>().0) {
            *d = v.to_le_bytes();
        }
        let (row_ids, identity) = route_row_bytes(sorted_source_rows)?;
        let bank = self.original_group.as_mut().ok_or(Error::UnsupportedProjection)?;
        for (index, src) in [(X, &input), (ROW_IDS, &row_ids), (IDENTITY, &identity), (BOUNDS, &plan.bound_bytes)] {
            bank.buffers[index].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0, src)?;
        }
        Ok(())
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
        self.check_device_route(counts, tokens)?;
        let mut plan = RoutePlan::new(counts, sorted_source_rows, tokens)?;
        self.upload_route_device(read, sorted_source_rows, &mut plan)?;
        // Actual indexed non-scatter quantization once for T*10 expert-order columns.
        let mut layer = OriginalMmqLayer {
            workspace: self,
            arena: Some(read),
            counts: plan.counts,
            bounds: plan.bounds,
            total: plan.total,
            next: 0,
            staged: 0,
            formats: None,
            completed: false,
        };
        quantize_arena_mixed(&mut layer, read)?;
        Ok(layer)
    }

    /// The bank is the arena-only one and the shapes and counts are the closed ones.
    fn check_device_route(&self, counts: &[u32], tokens: u32) -> Result<()> {
        self.check()?;
        let bank = self.original_group.as_ref().ok_or(Error::UnsupportedProjection)?;
        if !bank.arena_only || tokens == 0 || tokens > bank.capacity {
            return Err(Error::InvalidProjectionShape);
        }
        check_route_counts(counts, tokens)
    }

    /// Uploads the row ids, identity and bounds into their arena spans under one confirmed fence. Every span is
    /// admitted before the first upload; the source vectors stay alive through the one successful drain.
    fn upload_route_device(
        &self,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        sorted_source_rows: &[u32],
        plan: &mut RoutePlan,
    ) -> Result<()> {
        let (row_ids, identity) = route_row_bytes(sorted_source_rows)?;
        let sources = [(ROW_IDS, &row_ids), (IDENTITY, &identity), (BOUNDS, &plan.bound_bytes)];
        let destinations = route_destinations(read, sources)?;
        let guard = self.context.enter()?;
        let (copy, sync, pop) = self.copy_route(guard, &destinations);
        drop(destinations);
        if copy.is_err() || sync.is_err() || pop.is_err() {
            self.context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((row_ids, identity, std::mem::take(&mut plan.bound_bytes)));
        }
        combine(combine(copy, sync), pop)
    }

    /// Enqueues every upload, then drains and pops the context guard.
    fn copy_route(
        &self,
        guard: crate::CurrentGuard<'_, 'ctx>,
        destinations: &[(ffi::BufferHandle, &[u8])],
    ) -> (Result<()>, Result<()>, Result<()>) {
        let mut copy = Ok(());
        for (h, src) in destinations {
            copy = self.context.driver.api.copy_from(*h, src);
            if copy.is_err() {
                break;
            }
        }
        (copy, self.context.driver.api.synchronize(), guard.finish())
    }
}

/// Everything derived from the expert counts: the owned counts, cumulative bounds and their upload bytes.
struct RoutePlan {
    total: u32,
    counts: Vec<u32>,
    bounds: Vec<u32>,
    bound_bytes: Vec<u8>,
}

impl RoutePlan {
    fn new(counts: &[u32], sorted_source_rows: &[u32], tokens: u32) -> Result<Self> {
        let total = route_total(counts, sorted_source_rows, tokens)?;
        check_route_uses(counts, sorted_source_rows, tokens)?;
        let (counts, bounds, bound_bytes) = route_bounds(counts)?;
        Ok(Self { total, counts, bounds, bound_bytes })
    }
}

/// Quantizes the arena's Mixed rows into the indexed Q8 matrix.
fn quantize_arena_mixed<'lease, 'ctx>(
    layer: &mut OriginalMmqLayer<'lease, 'ctx>,
    read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
) -> Result<()> {
    let (input, extent) = read.lease().common_span(crate::original_prefill_arena::OriginalPromptSpan::Mixed)?;
    let amount = read.rows().checked_mul(GroupWidths::active().hidden_bytes(1)).ok_or(Error::InvalidProjectionShape)?;
    let input = input.checked_subspan(extent, 0, amount)?;
    layer.quantize_device_mixed(input)
}

/// 1..=the most experts a model has, each with 1..=tokens columns.
fn check_route_counts(counts: &[u32], tokens: u32) -> Result<()> {
    let most = leleka_model_profile::MAX_EXPERTS as usize;
    if counts.is_empty() || counts.len() > most || counts.iter().any(|n| *n == 0 || *n > tokens) {
        return Err(Error::InvalidProjectionShape);
    }
    Ok(())
}

/// Total columns: ten per token, and as many sorted source rows, all below `tokens`.
fn route_total(counts: &[u32], sorted_source_rows: &[u32], tokens: u32) -> Result<u32> {
    let total = counts.iter().try_fold(0u32, |a, b| a.checked_add(*b).ok_or(Error::InvalidProjectionShape))?;
    if total != tokens.checked_mul(GroupWidths::active().used()).ok_or(Error::InvalidProjectionShape)?
        || sorted_source_rows.len() != total as usize
        || sorted_source_rows.iter().any(|r| *r >= tokens)
    {
        return Err(Error::InvalidProjectionShape);
    }
    Ok(total)
}

/// Every actual source row appears exactly10 times; each expert's columns are
/// strictly increasing. This is transport geometry, not a route certificate.
fn check_route_uses(counts: &[u32], sorted_source_rows: &[u32], tokens: u32) -> Result<()> {
    let mut uses = Vec::new();
    uses.try_reserve_exact(tokens as usize).map_err(|_| Error::HostAllocation)?;
    uses.resize(tokens as usize, 0u8);
    let mut at = 0;
    for count in counts {
        let rows = &sorted_source_rows[at..at + *count as usize];
        if rows.windows(2).any(|w| w[0] >= w[1]) {
            return Err(Error::InvalidProjectionShape);
        }
        for r in rows {
            uses[*r as usize] = uses[*r as usize].checked_add(1).ok_or(Error::InvalidProjectionShape)?;
        }
        at += *count as usize;
    }
    if uses.iter().any(|n| u32::from(*n) != GroupWidths::active().used()) {
        return Err(Error::InvalidProjectionShape);
    }
    Ok(())
}

/// `(owned counts, cumulative bounds, bound bytes)`: the bounds followed by one 17-entry window per group of 16.
fn route_bounds(counts: &[u32]) -> Result<(Vec<u32>, Vec<u32>, Vec<u8>)> {
    let mut owned_counts = Vec::new();
    owned_counts.try_reserve_exact(counts.len()).map_err(|_| Error::HostAllocation)?;
    owned_counts.extend_from_slice(counts);
    let mut bounds = Vec::new();
    bounds.try_reserve_exact(counts.len() + 1).map_err(|_| Error::HostAllocation)?;
    bounds.push(0u32);
    for n in counts {
        bounds.push(bounds.last().copied().ok_or(Error::InvalidProjectionShape)? + n);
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
    Ok((owned_counts, bounds, bound_bytes))
}

/// The sorted source rows and the identity permutation as little-endian words.
fn route_row_bytes(sorted_source_rows: &[u32]) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut row_ids = bytes(sorted_source_rows.len() * 4)?;
    let mut identity = bytes(sorted_source_rows.len() * 4)?;
    for (i, r) in sorted_source_rows.iter().enumerate() {
        row_ids[i * 4..i * 4 + 4].copy_from_slice(&r.to_le_bytes());
        identity[i * 4..i * 4 + 4].copy_from_slice(&(i as u32).to_le_bytes());
    }
    Ok((row_ids, identity))
}

/// Every genuine destination span is admitted before the first metadata upload.
fn route_destinations<'a>(
    read: &crate::OriginalDeviceGrRead<'_, '_, '_>,
    sources: [(usize, &'a Vec<u8>); 3],
) -> Result<Vec<(ffi::BufferHandle, &'a [u8])>> {
    let mut destinations = Vec::new();
    destinations.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
    for (index, src) in sources {
        let (h, n) = GroupArena::span(read, index)?;
        let h = h.checked_subspan(n, 0, src.len())?;
        h.validate_projection_extent(src.len(), 4)?;
        destinations.push((h, src.as_slice()));
    }
    Ok(destinations)
}
