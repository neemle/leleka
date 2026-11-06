//! ONE loaded actual-row transport proof. No source admission, ModelBinding,
//! session advancement, standalone Load or full-model qualification is minted.
use super::*;
use crate::qwen_forward::{
    contract::{Dimension, TokenId},
    dense_weight_cache::DenseWeightCache,
    executor::QwenForward,
    gdn::GdnStage,
    input::InputStage,
    kar_ple_cache::KarPleCache,
    moe_route::MoeRouteStage,
    session::QwenSession,
};
use std::cell::{Cell, RefCell};
thread_local! {
    static OLD: Cell<bool> = const { Cell::new(false) };
    static COPIED: Cell<bool> = const { Cell::new(false) };
    static CANCELLED_ON_COPY: Cell<bool> = const { Cell::new(false) };
    static PACKETS: RefCell<Option<Vec<Box<[f32]>>>> = const { RefCell::new(None) };
}
pub(super) fn policy(actual: bool) -> bool {
    actual && !OLD.get()
}
pub(super) fn copy_completed() {
    COPIED.set(true);
}
pub(super) fn observe_packet(packet: &DeviceBuffer<'_>) -> Result<()> {
    PACKETS.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(packets) = slot.as_mut() else {
            return Ok(());
        };
        if packets.len() >= 3 {
            return Err(Error::InvalidDimension);
        }
        packets.push(download_f32(packet, K * N)?);
        Ok(())
    })
}
struct Observation;
impl Observation {
    fn begin(old: bool) -> Result<Self> {
        let mut rows = Vec::new();
        rows.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
        PACKETS.with(|slot| -> Result<()> {
            if slot.borrow().is_some() {
                return Err(Error::IdentityMismatch);
            }
            *slot.borrow_mut() = Some(rows);
            Ok(())
        })?;
        OLD.set(old);
        COPIED.set(false);
        CANCELLED_ON_COPY.set(false);
        Ok(Self)
    }
    fn take(&self) -> Result<Vec<Box<[f32]>>> {
        PACKETS.with(|slot| slot.borrow_mut().take().ok_or(Error::IdentityMismatch))
    }
}
impl Drop for Observation {
    fn drop(&mut self) {
        OLD.set(false);
        COPIED.set(false);
        PACKETS.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}
pub(crate) struct DirectDownReport {
    differences: usize,
    words: usize,
    cancelled_after_copy: bool,
    allocated_unchanged: bool,
    reset_exact: bool,
    guards: bool,
}
impl DirectDownReport {
    /// The loaded caller retains this report, then closes every cache/session
    /// and Context before asserting. This is not an all48/target commit proof.
    pub(crate) fn assert_after_teardown(self) {
        assert_eq!(self.differences, 0);
        assert!(self.cancelled_after_copy && self.allocated_unchanged && self.reset_exact && self.guards);
        eprintln!(
            "direct native Down PASS exact_words={} original_copy_first=true real_rows=true packet_mapping=true signedzero=true postcopy_cancel=true cleanup_checked=true full_model=false speed_claim=false",
            self.words
        );
    }
}
fn compare(a: &[Box<[f32]>], b: &[Box<[f32]>]) -> Result<(usize, usize)> {
    if a.len() != b.len() {
        return Err(Error::IdentityMismatch);
    }
    let mut differences = 0;
    let mut words = 0;
    for (a, b) in a.iter().zip(b) {
        if a.len() != b.len() {
            return Err(Error::InvalidDimension);
        }
        validate_values(a, a.len())?;
        validate_values(b, b.len())?;
        differences += a.iter().zip(b.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        words += a.len();
    }
    Ok((differences, words))
}
type ObservedArm = (Vec<ExpertReady>, Vec<Box<[f32]>>);
#[allow(clippy::too_many_arguments)]
fn arm<'ctx>(
    binding: &ModelBinding,
    context: &Rc<Context<'ctx>>,
    session: &mut QwenSession<'ctx>,
    kar: &mut KarPleCache<'_>,
    cache: &mut MoeWeightCache<'ctx>,
    dense: &DenseWeightCache<'ctx>,
    old: bool,
    cancel_after_copy: bool,
) -> Result<ObservedArm> {
    let observation = Observation::begin(old)?;
    let layer = LayerId::new(0, Dimension::new(48)?)?;
    let vocab = Dimension::new(248320)?;
    let tokens = [TokenId::new(0, vocab)?, TokenId::new(1, vocab)?, TokenId::new(0, vocab)?];
    cache.reserve_mmq_transient(
        binding,
        context,
        3 * (K * N * 4 + 10240 + 2884 + 3 * FF * 4 + N * 4 + 720) + DEVICE_PEAK,
    )?;
    let mut chunk = QwenChunkTxn::begin(session, binding, &tokens, None, 512 * 1024 * 1024)?;
    for index in 0..3 {
        let (token, position) = chunk.row_ids(index)?;
        chunk.input(index, |txn| InputStage::consume_kar(binding, kar, token, position, txn))?;
    }
    let mut reads = Vec::new();
    reads.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
    for index in 0..3 {
        reads.push(chunk.read_attention_column(index, layer, |txn| {
            let read = GrStage::apply(binding, layer, txn, Some(dense))?;
            GrStage::detach_attention(binding, read, txn)
        })?);
    }
    let mut rows = Vec::new();
    rows.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
    for (index, read) in reads.iter().enumerate() {
        rows.push(chunk.prepare_attention_ffn(index, layer, read, |txn, residual| {
            let prior = txn.gdn_prior(layer)?;
            let mut attention = GdnStage::step(binding, layer, residual.ready(), &prior, txn, Some(dense))?;
            attention.validate_origin(&binding.identity())?;
            let pending = attention.take_pending()?;
            txn.stage_gdn(&prior, pending)?;
            let retained =
                GrStage::inject_retained(binding, residual, attention.output(), attention.identity(), txn, dense)?;
            let ffn = GrStage::read_retained_ffn(binding, retained, txn, dense)?;
            let route = MoeRouteStage::route_from_ffn(binding, layer, ffn.ready(), txn, Some(dense))?;
            MoeExpertStage::prepare_chunk_row(binding, layer, ffn, route, txn)
        })?);
    }
    let values = MoeExpertStage::execute_chunk(binding, layer, &rows, &mut chunk, cache, &mut || {
        let cancel = cancel_after_copy && COPIED.get();
        if cancel {
            CANCELLED_ON_COPY.set(true);
        }
        cancel
    })?;
    let packets = observation.take()?;
    // Completed layer0 FFN products remain private: no injection/head/all48 or
    // joint target publication. A canceled real chunk is dropped, not repaired.
    drop(chunk);
    Ok((values, packets))
}
// Independent byte-only old split+pack FIRST, then direct whole-group copy.
// Genuine selected rows supply scope/origin. The finite payload deliberately
// contains both signed zeros and different columns/slots; no model state is faked.
fn transport_probe(context: &Context<'_>) -> Result<bool> {
    let failed = Rc::new(Cell::new(false));
    let scope = DownScope::new(context, failed.clone());
    let slots = [9usize, 0, 4];
    let selections = slots.map(DownSelection::Routed);
    let mut payload = Vec::new();
    payload.try_reserve_exact(3 * N).map_err(|_| Error::InputAllocation)?;
    for c in 0..3 {
        for i in 0..N {
            payload.push(if i % 11 == 0 {
                -0.0
            } else if i % 13 == 0 {
                0.0
            } else {
                (c as f32 + 1.0) * (i as f32 - 1279.0) / 1024.0
            });
        }
    }
    let source = scope.upload(&payload)?;
    let mut old_parts = Vec::new();
    let mut direct_parts = Vec::new();
    old_parts.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
    direct_parts.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
    let operation = (|| {
        // Both whole packets are sentinel initialized, so every untouched slot
        // is compared too. Original scalar copies establish the reference.
        let mut sentinel = Vec::new();
        sentinel.try_reserve_exact(K * N).map_err(|_| Error::InputAllocation)?;
        sentinel.resize(K * N, 17.0);
        for _ in 0..3 {
            old_parts.push(scope.upload(&sentinel)?);
            direct_parts.push(scope.upload(&sentinel)?);
        }
        for (c, slot) in slots.iter().enumerate() {
            let mut split = scope.allocate(N * 4)?;
            let op = context
                .copy_routed_down_column(source.buffer()?, 3, c, split.buffer_mut()?)
                .map_err(driver_error)
                .and_then(|()| {
                    context
                        .pack_moe_down_f32(split.buffer()?, old_parts[c].buffer_mut()?, *slot as u32)
                        .map_err(driver_error)
                });
            let close = split.close();
            op?;
            close?;
        }
        {
            let mut copies = Vec::new();
            copies.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
            for (c, part) in direct_parts.iter_mut().enumerate() {
                copies.push((c as u32, part.buffer_mut()?, slots[c] as u32));
            }
            context.copy_routed_down_columns_to_slots(source.buffer()?, 3, &mut copies).map_err(driver_error)?;
        }
        for (old, new) in old_parts.iter().zip(&direct_parts) {
            let a = download_f32(old.buffer()?, K * N)?;
            let b = download_f32(new.buffer()?, K * N)?;
            if a.iter().zip(b.iter()).any(|(a, b)| a.to_bits() != b.to_bits()) {
                return Err(Error::IdentityMismatch);
            }
        }
        let mut before = Vec::new();
        before.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
        for part in &direct_parts {
            before.push(download_f32(part.buffer()?, K * N)?);
        }
        // All-copy preflight: last slot/column invalid cannot mutate earlier
        // valid destinations. Exact full-size genuine buffers, not fake aliases.
        for bad_column in [false, true] {
            let mut copies = Vec::new();
            copies.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
            for (c, part) in direct_parts.iter_mut().enumerate() {
                copies.push((
                    if bad_column && c == 2 { 3 } else { c as u32 },
                    part.buffer_mut()?,
                    if !bad_column && c == 2 { 10 } else { slots[c] as u32 },
                ));
            }
            if !matches!(
                context.copy_routed_down_columns_to_slots(source.buffer()?, 3, &mut copies),
                Err(DriverError::InvalidProjectionShape)
            ) {
                return Err(Error::IdentityMismatch);
            }
        }
        for (part, before) in direct_parts.iter().zip(before) {
            let after = download_f32(part.buffer()?, K * N)?;
            if before.iter().zip(after.iter()).any(|(a, b)| a.to_bits() != b.to_bits()) {
                return Err(Error::IdentityMismatch);
            }
        }
        let alien_scope = DownScope::new(context, Rc::new(Cell::new(false)));
        let mut packet = super::super::moe_down::ResidentPackedDown::new(&scope)?;
        let scope_guard = (|| {
            if packet.complete(&scope).is_ok() {
                return Err(Error::IdentityMismatch);
            }
            let called = Cell::new(false);
            let refusal = super::super::moe_down::ResidentPackedDown::copy_group_with(
                &alien_scope,
                &mut [(&mut packet, 0)],
                |_| {
                    called.set(true);
                    Ok(())
                },
            );
            if !matches!(refusal, Err(Error::IdentityMismatch)) || called.get() {
                return Err(Error::IdentityMismatch);
            }
            // A refused packet cannot be completed/reused within the old scope.
            if packet.complete(&scope).is_ok() {
                return Err(Error::IdentityMismatch);
            }
            Ok(())
        })();
        let close = packet.close();
        scope_guard?;
        close?;
        // Full finite source refusal precedes any copy callback, including an
        // interior NaN; the old producer is evaluated first on exact bytes.
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(payload.len() * 4).map_err(|_| Error::InputAllocation)?;
            for (i, v) in payload.iter().copied().enumerate() {
                bytes.extend_from_slice(&(if i == 2 * N + 17 { invalid } else { v }).to_le_bytes());
            }
            let old =
                scope.project_columns(&selections, |out, _| out.copy_from(&bytes).map_err(driver_error), &mut || false);
            let called = Cell::new(false);
            let new = scope.project_columns_direct(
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
        Ok(true)
    })();
    scope.record(&operation);
    let mut cleanup = Ok(());
    for owner in old_parts.into_iter().chain(direct_parts).chain(std::iter::once(source)) {
        let next = owner.close();
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    operation.and_then(|value| cleanup.map(|()| value))
}
impl QwenForward {
    /// ONE genuine loaded binding/fresh session. Every arm independently mints
    /// real three-row chunk/FFN proofs; canceled chunks are dropped unchanged.
    pub(crate) fn test_direct_down_on_loaded<'ctx>(
        binding: &ModelBinding,
        context: &Rc<Context<'ctx>>,
        session: &mut QwenSession<'ctx>,
        kar: &mut KarPleCache<'_>,
        cache: &mut MoeWeightCache<'ctx>,
        dense: &DenseWeightCache<'ctx>,
    ) -> Result<DirectDownReport> {
        cache.validate(binding, context)?;
        dense.retained_context(binding, context)?;
        if !cache.uses_direct_native_down_packets() {
            return Err(Error::IdentityMismatch);
        }
        let initial = session.test_reset_replay_snapshot(binding)?;
        if !initial.has_prefix(0, [-1, -1]) {
            return Err(Error::IdentityMismatch);
        }
        let (reference, old_packets) = arm(binding, context, session, kar, cache, dense, true, false)?;
        let original_unchanged = initial.numeric_eq(&session.test_reset_replay_snapshot(binding)?);
        let allocated = context.allocated_bytes();
        let (candidate, new_packets) = arm(binding, context, session, kar, cache, dense, false, false)?;
        if reference.len() != 3 || candidate.len() != 3 || old_packets.len() != 3 || new_packets.len() != 3 {
            return Err(Error::IdentityMismatch);
        }
        let (mut differences, mut words) = compare(&old_packets, &new_packets)?;
        for (a, b) in reference.iter().zip(&candidate) {
            validate_values(a.output(), N)?;
            validate_values(b.output(), N)?;
            differences += a.output().iter().zip(b.output()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            words += N;
        }
        let cancelled_after_copy = matches!(
            arm(binding, context, session, kar, cache, dense, false, true),
            Err(Error::Unsupported(Stage::Executor))
        ) && CANCELLED_ON_COPY.get()
            && initial.numeric_eq(&session.test_reset_replay_snapshot(binding)?);
        session.reset()?;
        let reset_prefix = initial.numeric_eq(&session.test_reset_replay_snapshot(binding)?);
        let (recovery, recovered_packets) = arm(binding, context, session, kar, cache, dense, false, false)?;
        if recovery.len() != 3 || recovered_packets.len() != 3 {
            return Err(Error::IdentityMismatch);
        }
        let (d, n) = compare(&old_packets, &recovered_packets)?;
        differences += d;
        words += n;
        let reset_exact = original_unchanged
            && reset_prefix
            && reference
                .iter()
                .zip(&recovery)
                .all(|(a, b)| a.output().iter().zip(b.output()).all(|(a, b)| a.to_bits() == b.to_bits()));
        let guards = transport_probe(context)?;
        if words != 3 * (2 * K * N + N) {
            return Err(Error::IdentityMismatch);
        }
        Ok(DirectDownReport {
            differences,
            words,
            cancelled_after_copy,
            reset_exact,
            guards,
            allocated_unchanged: allocated == context.allocated_bytes(),
        })
    }
}
