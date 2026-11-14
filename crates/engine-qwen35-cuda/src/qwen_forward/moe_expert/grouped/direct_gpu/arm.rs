//! Setup of one proof arm of the direct-Down transport probe: real layer-0 chunk rows, the probe payload and the
//! corrupted-byte and refused-scope cases the all-copy preflight uses. Completed layer-0 FFN products stay private;
//! no injection, head or target publication is made, and a cancelled chunk is dropped, not repaired.

use super::{
    Cell, ChunkFfnLayer, DEVICE_PEAK, DownScope, Error, FF, K, LoadedArms, MoeExpertStage, N, Observation, ObservedArm,
    QwenChunkTxn, Result, SLOTS, arm_chunk_rows, arm_tokens, cancel_probe,
};

pub(super) fn arm<'ctx>(
    arms: &mut LoadedArms<'_, '_, 'ctx>,
    old: bool,
    cancel_after_copy: bool,
) -> Result<ObservedArm> {
    let (binding, context, dense) = (arms.binding, arms.context, arms.dense);
    let (session, kar, cache) = (&mut *arms.session, &mut *arms.kar, &mut *arms.cache);
    let observation = Observation::begin(old)?;
    let (layer, tokens) = arm_tokens()?;
    let transient = 3 * (K * N * 4 + 10240 + 2884 + 3 * FF * 4 + N * 4 + 720) + DEVICE_PEAK;
    cache.reserve_mmq_transient(binding, context, transient)?;
    let mut chunk = QwenChunkTxn::begin(session, binding, &tokens, None, 512 * 1024 * 1024)?;
    let rows = arm_chunk_rows(binding, kar, dense, layer, &mut chunk)?;
    let ffn = ChunkFfnLayer { binding, layer, rows: &rows };
    let values = MoeExpertStage::execute_chunk(ffn, &mut chunk, cache, &mut || cancel_probe(cancel_after_copy))?;
    let packets = observation.take()?;
    // Completed layer0 FFN products remain private: no injection/head/all48 or
    // joint target publication. A canceled real chunk is dropped, not repaired.
    drop(chunk);
    Ok((values, packets))
}
pub(super) fn probe_payload() -> Result<Vec<f32>> {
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
pub(super) fn preflight_copy(bad_column: bool, c: usize) -> (u32, u32) {
    (if bad_column && c == 2 { 3 } else { c as u32 }, if !bad_column && c == 2 { 10 } else { SLOTS[c] as u32 })
}
pub(super) fn corrupted_bytes(payload: &[f32], invalid: f32) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(payload.len() * 4).map_err(|_| Error::InputAllocation)?;
    for (i, v) in payload.iter().copied().enumerate() {
        bytes.extend_from_slice(&(if i == 2 * N + 17 { invalid } else { v }).to_le_bytes());
    }
    Ok(bytes)
}
pub(super) fn refuse_alien_scope<'ctx>(
    scope: &DownScope<'ctx>,
    alien_scope: &DownScope<'ctx>,
    packet: &mut super::super::super::moe_down::ResidentPackedDown<'ctx>,
) -> Result<()> {
    if packet.complete(scope).is_ok() {
        return Err(Error::IdentityMismatch);
    }
    let called = Cell::new(false);
    let refusal = super::super::super::moe_down::ResidentPackedDown::copy_group_with(
        alien_scope,
        &mut [(&mut *packet, 0)],
        |_| {
            called.set(true);
            Ok(())
        },
    );
    if !matches!(refusal, Err(Error::IdentityMismatch)) || called.get() {
        return Err(Error::IdentityMismatch);
    }
    // A refused packet cannot be completed/reused within the old scope.
    if packet.complete(scope).is_ok() {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
