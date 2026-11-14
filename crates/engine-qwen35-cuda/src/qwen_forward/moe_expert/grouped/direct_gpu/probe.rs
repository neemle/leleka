//! Byte-level transport probe: the old split-and-pack of a grouped Down result against the direct whole-group copy.
//! Both packets start from sentinels so untouched slots are compared too. Also pins the refusals: an invalid slot or
//! column in the all-copy preflight mutates nothing, an alien scope is refused, and a non-finite source is refused.

use super::{
    Cell, Context, DownScope, DownSelection, DriverError, Error, ExpertReady, K, N, Probe, Rc, Result, SLOTS,
    corrupted_bytes, download_f32, driver_error, preflight_copy, probe_payload, refuse_alien_scope, validate_values,
};

impl<'ctx> Probe<'_, 'ctx> {
    pub(super) fn run(&mut self) -> Result<bool> {
        self.fill_sentinels()?;
        self.split_and_pack_old()?;
        self.copy_direct()?;
        self.require_old_equals_direct()?;
        let before = self.download_direct()?;
        self.refuse_invalid_preflight()?;
        self.require_direct_unchanged(before)?;
        self.refuse_alien_packet_scope()?;
        self.refuse_nonfinite_source()?;
        Ok(true)
    }
    /// Both whole packets are sentinel initialized, so every untouched slot
    /// is compared too. Original scalar copies establish the reference.
    pub(super) fn fill_sentinels(&mut self) -> Result<()> {
        let mut sentinel = Vec::new();
        sentinel.try_reserve_exact(K * N).map_err(|_| Error::InputAllocation)?;
        sentinel.resize(K * N, 17.0);
        for _ in 0..3 {
            self.old_parts.push(self.scope.upload(&sentinel)?);
            self.direct_parts.push(self.scope.upload(&sentinel)?);
        }
        Ok(())
    }
    pub(super) fn split_and_pack_old(&mut self) -> Result<()> {
        for (c, slot) in SLOTS.iter().enumerate() {
            let mut split = self.scope.allocate(N * 4)?;
            let op = self
                .context
                .copy_routed_down_column(self.source.buffer()?, 3, c, split.buffer_mut()?)
                .map_err(driver_error)
                .and_then(|()| {
                    self.context
                        .pack_moe_down_f32(split.buffer()?, self.old_parts[c].buffer_mut()?, *slot as u32)
                        .map_err(driver_error)
                });
            let close = split.close();
            op?;
            close?;
        }
        Ok(())
    }
    pub(super) fn copy_direct(&mut self) -> Result<()> {
        let mut copies = Vec::new();
        copies.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
        for (c, part) in self.direct_parts.iter_mut().enumerate() {
            copies.push((c as u32, part.buffer_mut()?, SLOTS[c] as u32));
        }
        self.context.copy_routed_down_columns_to_slots(self.source.buffer()?, 3, &mut copies).map_err(driver_error)
    }
    pub(super) fn require_old_equals_direct(&self) -> Result<()> {
        for (old, new) in self.old_parts.iter().zip(&self.direct_parts) {
            let a = download_f32(old.buffer()?, K * N)?;
            let b = download_f32(new.buffer()?, K * N)?;
            if a.iter().zip(b.iter()).any(|(a, b)| a.to_bits() != b.to_bits()) {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    pub(super) fn download_direct(&self) -> Result<Vec<Box<[f32]>>> {
        let mut before = Vec::new();
        before.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
        for part in &self.direct_parts {
            before.push(download_f32(part.buffer()?, K * N)?);
        }
        Ok(before)
    }
    /// All-copy preflight: last slot/column invalid cannot mutate earlier
    /// valid destinations. Exact full-size genuine buffers, not fake aliases.
    pub(super) fn refuse_invalid_preflight(&mut self) -> Result<()> {
        for bad_column in [false, true] {
            let mut copies = Vec::new();
            copies.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
            for (c, part) in self.direct_parts.iter_mut().enumerate() {
                let (column, slot) = preflight_copy(bad_column, c);
                copies.push((column, part.buffer_mut()?, slot));
            }
            let refused = self.context.copy_routed_down_columns_to_slots(self.source.buffer()?, 3, &mut copies);
            if !matches!(refused, Err(DriverError::InvalidProjectionShape)) {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    pub(super) fn require_direct_unchanged(&self, before: Vec<Box<[f32]>>) -> Result<()> {
        for (part, before) in self.direct_parts.iter().zip(before) {
            let after = download_f32(part.buffer()?, K * N)?;
            if before.iter().zip(after.iter()).any(|(a, b)| a.to_bits() != b.to_bits()) {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    pub(super) fn refuse_alien_packet_scope(&self) -> Result<()> {
        let alien_scope = DownScope::new(self.context, Rc::new(Cell::new(false)));
        let mut packet = super::super::super::moe_down::ResidentPackedDown::new(self.scope)?;
        let scope_guard = refuse_alien_scope(self.scope, &alien_scope, &mut packet);
        let close = packet.close();
        scope_guard?;
        close?;
        Ok(())
    }
    /// Full finite source refusal precedes any copy callback, including an
    /// interior NaN; the old producer is evaluated first on exact bytes.
    pub(super) fn refuse_nonfinite_source(&self) -> Result<()> {
        let selections = SLOTS.map(DownSelection::Routed);
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bytes = corrupted_bytes(self.payload, invalid)?;
            let old = self.scope.project_columns(
                &selections,
                |out, _| out.copy_from(&bytes).map_err(driver_error),
                &mut || false,
            );
            let called = Cell::new(false);
            let new = self.scope.project_columns_direct(
                &selections,
                |out, _| out.copy_from(&bytes).map_err(driver_error),
                |_, _| {
                    called.set(true);
                    Ok(())
                },
                &mut || false,
            );
            if !matches!(old, Err(Error::NonFinite)) || !matches!(new, Err(Error::NonFinite)) || called.get() {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    pub(super) fn close_all(self) -> Result<()> {
        let mut cleanup = Ok(());
        for owner in self.old_parts.into_iter().chain(self.direct_parts).chain(std::iter::once(self.source)) {
            let next = owner.close();
            if cleanup.is_ok() {
                cleanup = next;
            }
        }
        cleanup
    }
}
// Independent byte-only old split+pack FIRST, then direct whole-group copy.
// Genuine selected rows supply scope/origin. The finite payload deliberately
// contains both signed zeros and different columns/slots; no model state is faked.
pub(super) fn transport_probe(context: &Context<'_>) -> Result<bool> {
    let failed = Rc::new(Cell::new(false));
    let scope = DownScope::new(context, failed.clone());
    let payload = probe_payload()?;
    let source = scope.upload(&payload)?;
    let mut probe =
        Probe { context, scope: &scope, payload: &payload, source, old_parts: Vec::new(), direct_parts: Vec::new() };
    probe.old_parts.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
    probe.direct_parts.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
    let operation = probe.run();
    scope.record(&operation);
    let cleanup = probe.close_all();
    operation.and_then(|value| cleanup.map(|()| value))
}
pub(super) fn output_differences(reference: &[ExpertReady], candidate: &[ExpertReady]) -> Result<usize> {
    let mut differences = 0;
    for (a, b) in reference.iter().zip(candidate) {
        validate_values(a.output(), N)?;
        validate_values(b.output(), N)?;
        differences += a.output().iter().zip(b.output()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    }
    Ok(differences)
}
pub(super) fn same_outputs(reference: &[ExpertReady], recovery: &[ExpertReady]) -> bool {
    reference
        .iter()
        .zip(recovery)
        .all(|(a, b)| a.output().iter().zip(b.output()).all(|(a, b)| a.to_bits() == b.to_bits()))
}
