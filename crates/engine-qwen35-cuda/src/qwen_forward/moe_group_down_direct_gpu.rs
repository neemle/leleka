//! ONE loaded actual-row transport proof. No source admission, ModelBinding,
//! session advancement, standalone Load or full-model qualification is minted.
use super::*;
use crate::qwen_forward::gr::DetachedGrRead;
use crate::qwen_forward::session::{QwenStepTxn, ResetReplaySnapshot, chunk::ChunkAttentionRow};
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
            "direct native Down PASS exact_words={} original_copy_first=true real_rows=true \
            packet_mapping=true signedzero=true \
            postcopy_cancel=true cleanup_checked=true full_model=false speed_claim=false",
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
fn arm_consume_inputs<'ctx>(
    binding: &ModelBinding,
    kar: &mut KarPleCache<'_>,
    chunk: &mut QwenChunkTxn<'_, 'ctx>,
) -> Result<()> {
    for index in 0..3 {
        let (token, position) = chunk.row_ids(index)?;
        chunk.input(index, |txn| InputStage::consume_kar(binding, kar, token, position, txn))?;
    }
    Ok(())
}
fn arm_attention_reads<'ctx>(
    binding: &ModelBinding,
    dense: &DenseWeightCache<'ctx>,
    layer: LayerId,
    chunk: &mut QwenChunkTxn<'_, 'ctx>,
) -> Result<Vec<ChunkAttentionRow>> {
    let mut reads = Vec::new();
    reads.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
    for index in 0..3 {
        reads.push(chunk.read_attention_column(index, layer, |txn| {
            let read = GrStage::apply(binding, layer, txn, Some(dense))?;
            GrStage::detach_attention(binding, read, txn)
        })?);
    }
    Ok(reads)
}
fn arm_ffn_rows<'ctx>(
    binding: &ModelBinding,
    dense: &DenseWeightCache<'ctx>,
    layer: LayerId,
    chunk: &mut QwenChunkTxn<'_, 'ctx>,
    reads: &[ChunkAttentionRow],
) -> Result<Vec<ChunkFfnRow>> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
    for (index, read) in reads.iter().enumerate() {
        rows.push(chunk.prepare_attention_ffn(index, layer, read, |txn, residual| {
            arm_prepare_row(binding, dense, layer, txn, residual)
        })?);
    }
    Ok(rows)
}
fn arm_prepare_row<'ctx>(
    binding: &ModelBinding,
    dense: &DenseWeightCache<'ctx>,
    layer: LayerId,
    txn: &mut QwenStepTxn<'_, 'ctx>,
    residual: &DetachedGrRead,
) -> Result<PreparedMoeRow> {
    let prior = txn.gdn_prior(layer)?;
    let mut attention = GdnStage::step(binding, layer, residual.ready(), &prior, txn, Some(dense))?;
    attention.validate_origin(&binding.identity())?;
    let pending = attention.take_pending()?;
    txn.stage_gdn(&prior, pending)?;
    let retained = GrStage::inject_retained(binding, residual, attention.output(), attention.identity(), txn, dense)?;
    let ffn = GrStage::read_retained_ffn(binding, retained, txn, dense)?;
    let route = MoeRouteStage::route_from_ffn(binding, layer, ffn.ready(), txn, Some(dense))?;
    MoeExpertStage::prepare_chunk_row(binding, layer, ffn, route, txn)
}
fn arm_tokens() -> Result<(LayerId, [TokenId; 3])> {
    let layer = LayerId::new(0, Dimension::new(48)?)?;
    let vocab = Dimension::new(248320)?;
    Ok((layer, [TokenId::new(0, vocab)?, TokenId::new(1, vocab)?, TokenId::new(0, vocab)?]))
}
fn arm_chunk_rows<'ctx>(
    binding: &ModelBinding,
    kar: &mut KarPleCache<'_>,
    dense: &DenseWeightCache<'ctx>,
    layer: LayerId,
    chunk: &mut QwenChunkTxn<'_, 'ctx>,
) -> Result<Vec<ChunkFfnRow>> {
    arm_consume_inputs(binding, kar, chunk)?;
    let reads = arm_attention_reads(binding, dense, layer, chunk)?;
    arm_ffn_rows(binding, dense, layer, chunk, &reads)
}
fn cancel_probe(cancel_after_copy: bool) -> bool {
    let cancel = cancel_after_copy && COPIED.get();
    if cancel {
        CANCELLED_ON_COPY.set(true);
    }
    cancel
}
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
    let (layer, tokens) = arm_tokens()?;
    let transient = 3 * (K * N * 4 + 10240 + 2884 + 3 * FF * 4 + N * 4 + 720) + DEVICE_PEAK;
    cache.reserve_mmq_transient(binding, context, transient)?;
    let mut chunk = QwenChunkTxn::begin(session, binding, &tokens, None, 512 * 1024 * 1024)?;
    let rows = arm_chunk_rows(binding, kar, dense, layer, &mut chunk)?;
    let values = MoeExpertStage::execute_chunk(binding, layer, &rows, &mut chunk, cache, &mut || {
        cancel_probe(cancel_after_copy)
    })?;
    let packets = observation.take()?;
    // Completed layer0 FFN products remain private: no injection/head/all48 or
    // joint target publication. A canceled real chunk is dropped, not repaired.
    drop(chunk);
    Ok((values, packets))
}
const SLOTS: [usize; 3] = [9, 0, 4];
fn probe_payload() -> Result<Vec<f32>> {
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
    Ok(payload)
}
/// Column and slot of copy `c` in the all-copy preflight: the last copy is made invalid in column or in slot.
fn preflight_copy(bad_column: bool, c: usize) -> (u32, u32) {
    (if bad_column && c == 2 { 3 } else { c as u32 }, if !bad_column && c == 2 { 10 } else { SLOTS[c] as u32 })
}
fn corrupted_bytes(payload: &[f32], invalid: f32) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(payload.len() * 4).map_err(|_| Error::InputAllocation)?;
    for (i, v) in payload.iter().copied().enumerate() {
        bytes.extend_from_slice(&(if i == 2 * N + 17 { invalid } else { v }).to_le_bytes());
    }
    Ok(bytes)
}
fn refuse_alien_scope<'ctx>(
    scope: &DownScope<'ctx>,
    alien_scope: &DownScope<'ctx>,
    packet: &mut super::super::moe_down::ResidentPackedDown<'ctx>,
) -> Result<()> {
    if packet.complete(scope).is_ok() {
        return Err(Error::IdentityMismatch);
    }
    let called = Cell::new(false);
    let refusal =
        super::super::moe_down::ResidentPackedDown::copy_group_with(alien_scope, &mut [(&mut *packet, 0)], |_| {
            called.set(true);
            Ok(())
        });
    if !matches!(refusal, Err(Error::IdentityMismatch)) || called.get() {
        return Err(Error::IdentityMismatch);
    }
    // A refused packet cannot be completed/reused within the old scope.
    if packet.complete(scope).is_ok() {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
/// Genuine selected rows supply scope/origin; both packet sets and the source stay owned for the final close.
struct Probe<'a, 'ctx> {
    context: &'ctx Context<'ctx>,
    scope: &'a DownScope<'ctx>,
    payload: &'a [f32],
    source: TransportBuffer<'ctx>,
    old_parts: Vec<TransportBuffer<'ctx>>,
    direct_parts: Vec<TransportBuffer<'ctx>>,
}
impl<'ctx> Probe<'_, 'ctx> {
    fn run(&mut self) -> Result<bool> {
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
    fn fill_sentinels(&mut self) -> Result<()> {
        let mut sentinel = Vec::new();
        sentinel.try_reserve_exact(K * N).map_err(|_| Error::InputAllocation)?;
        sentinel.resize(K * N, 17.0);
        for _ in 0..3 {
            self.old_parts.push(self.scope.upload(&sentinel)?);
            self.direct_parts.push(self.scope.upload(&sentinel)?);
        }
        Ok(())
    }
    fn split_and_pack_old(&mut self) -> Result<()> {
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
    fn copy_direct(&mut self) -> Result<()> {
        let mut copies = Vec::new();
        copies.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
        for (c, part) in self.direct_parts.iter_mut().enumerate() {
            copies.push((c as u32, part.buffer_mut()?, SLOTS[c] as u32));
        }
        self.context.copy_routed_down_columns_to_slots(self.source.buffer()?, 3, &mut copies).map_err(driver_error)
    }
    fn require_old_equals_direct(&self) -> Result<()> {
        for (old, new) in self.old_parts.iter().zip(&self.direct_parts) {
            let a = download_f32(old.buffer()?, K * N)?;
            let b = download_f32(new.buffer()?, K * N)?;
            if a.iter().zip(b.iter()).any(|(a, b)| a.to_bits() != b.to_bits()) {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    fn download_direct(&self) -> Result<Vec<Box<[f32]>>> {
        let mut before = Vec::new();
        before.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
        for part in &self.direct_parts {
            before.push(download_f32(part.buffer()?, K * N)?);
        }
        Ok(before)
    }
    /// All-copy preflight: last slot/column invalid cannot mutate earlier
    /// valid destinations. Exact full-size genuine buffers, not fake aliases.
    fn refuse_invalid_preflight(&mut self) -> Result<()> {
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
    fn require_direct_unchanged(&self, before: Vec<Box<[f32]>>) -> Result<()> {
        for (part, before) in self.direct_parts.iter().zip(before) {
            let after = download_f32(part.buffer()?, K * N)?;
            if before.iter().zip(after.iter()).any(|(a, b)| a.to_bits() != b.to_bits()) {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    fn refuse_alien_packet_scope(&self) -> Result<()> {
        let alien_scope = DownScope::new(self.context, Rc::new(Cell::new(false)));
        let mut packet = super::super::moe_down::ResidentPackedDown::new(self.scope)?;
        let scope_guard = refuse_alien_scope(self.scope, &alien_scope, &mut packet);
        let close = packet.close();
        scope_guard?;
        close?;
        Ok(())
    }
    /// Full finite source refusal precedes any copy callback, including an
    /// interior NaN; the old producer is evaluated first on exact bytes.
    fn refuse_nonfinite_source(&self) -> Result<()> {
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
    fn close_all(self) -> Result<()> {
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
fn transport_probe(context: &Context<'_>) -> Result<bool> {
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
/// What the first two arms and the cancelled arm established; the reference outputs and packets stay for recovery.
struct DirectRun {
    reference: Vec<ExpertReady>,
    old_packets: Vec<Box<[f32]>>,
    original_unchanged: bool,
    allocated: usize,
    differences: usize,
    words: usize,
}
fn output_differences(reference: &[ExpertReady], candidate: &[ExpertReady]) -> Result<usize> {
    let mut differences = 0;
    for (a, b) in reference.iter().zip(candidate) {
        validate_values(a.output(), N)?;
        validate_values(b.output(), N)?;
        differences += a.output().iter().zip(b.output()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    }
    Ok(differences)
}
fn same_outputs(reference: &[ExpertReady], recovery: &[ExpertReady]) -> bool {
    reference
        .iter()
        .zip(recovery)
        .all(|(a, b)| a.output().iter().zip(b.output()).all(|(a, b)| a.to_bits() == b.to_bits()))
}
/// The loaded direct-Down inputs of one fresh session; every arm is run against the same snapshot.
struct LoadedArms<'a, 'k, 'ctx> {
    binding: &'a ModelBinding,
    context: &'a Rc<Context<'ctx>>,
    session: &'a mut QwenSession<'ctx>,
    kar: &'a mut KarPleCache<'k>,
    cache: &'a mut MoeWeightCache<'ctx>,
    dense: &'a DenseWeightCache<'ctx>,
}
impl LoadedArms<'_, '_, '_> {
    fn arm(&mut self, old: bool, cancel_after_copy: bool) -> Result<ObservedArm> {
        arm(self.binding, self.context, self.session, self.kar, self.cache, self.dense, old, cancel_after_copy)
    }
    fn matches_snapshot(&self, initial: &ResetReplaySnapshot) -> Result<bool> {
        Ok(initial.numeric_eq(&self.session.test_reset_replay_snapshot(self.binding)?))
    }
    fn precheck(&self) -> Result<ResetReplaySnapshot> {
        self.cache.validate(self.binding, self.context)?;
        self.dense.retained_context(self.binding, self.context)?;
        if !self.cache.uses_direct_native_down_packets() {
            return Err(Error::IdentityMismatch);
        }
        let initial = self.session.test_reset_replay_snapshot(self.binding)?;
        if !initial.has_prefix(0, [-1, -1]) {
            return Err(Error::IdentityMismatch);
        }
        Ok(initial)
    }
    fn reference_and_candidate(&mut self, initial: &ResetReplaySnapshot) -> Result<DirectRun> {
        let (reference, old_packets) = self.arm(true, false)?;
        let original_unchanged = self.matches_snapshot(initial)?;
        let allocated = self.context.allocated_bytes();
        let (candidate, new_packets) = self.arm(false, false)?;
        if [reference.len(), candidate.len(), old_packets.len(), new_packets.len()].iter().any(|n| *n != 3) {
            return Err(Error::IdentityMismatch);
        }
        let (mut differences, mut words) = compare(&old_packets, &new_packets)?;
        differences += output_differences(&reference, &candidate)?;
        words += reference.len() * N;
        Ok(DirectRun { reference, old_packets, original_unchanged, allocated, differences, words })
    }
    /// A cancelled arm is refused after the original copy and leaves the session snapshot untouched.
    fn cancelled_arm(&mut self, initial: &ResetReplaySnapshot) -> Result<bool> {
        Ok(matches!(self.arm(false, true), Err(Error::Unsupported(Stage::Executor)))
            && CANCELLED_ON_COPY.get()
            && self.matches_snapshot(initial)?)
    }
    /// After a reset the recovery arm reproduces the reference outputs and the old packets.
    fn cancel_and_recover(&mut self, initial: &ResetReplaySnapshot, run: &mut DirectRun) -> Result<(bool, bool)> {
        let cancelled_after_copy = self.cancelled_arm(initial)?;
        self.session.reset()?;
        let reset_prefix = self.matches_snapshot(initial)?;
        let (recovery, recovered_packets) = self.arm(false, false)?;
        if recovery.len() != 3 || recovered_packets.len() != 3 {
            return Err(Error::IdentityMismatch);
        }
        let (d, n) = compare(&run.old_packets, &recovered_packets)?;
        run.differences += d;
        run.words += n;
        let reset_exact = run.original_unchanged && reset_prefix && same_outputs(&run.reference, &recovery);
        Ok((cancelled_after_copy, reset_exact))
    }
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
        let mut arms = LoadedArms { binding, context, session, kar, cache, dense };
        let initial = arms.precheck()?;
        let mut run = arms.reference_and_candidate(&initial)?;
        let (cancelled_after_copy, reset_exact) = arms.cancel_and_recover(&initial, &mut run)?;
        let guards = transport_probe(context)?;
        if run.words != 3 * (2 * K * N + N) {
            return Err(Error::IdentityMismatch);
        }
        Ok(DirectDownReport {
            differences: run.differences,
            words: run.words,
            cancelled_after_copy,
            reset_exact,
            guards,
            allocated_unchanged: run.allocated == context.allocated_bytes(),
        })
    }
}
