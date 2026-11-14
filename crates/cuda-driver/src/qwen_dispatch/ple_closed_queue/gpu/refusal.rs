//! The refusal cases of the changed-queue proof: corrupted weights, invalid inputs and a foreign weight.
use super::*;

/// A non-finite or oversized element (weight index, byte offset, bytes) in each weight.
fn corruptions() -> [(usize, usize, Vec<u8>); 6] {
    [
        (0, 52_428_798, vec![0x80, 0x7f]),
        (1, 13_107_198, vec![0x80, 0x7f]),
        (2, 40956, f32::NAN.to_le_bytes().to_vec()),
        (3, 40956, f32::INFINITY.to_le_bytes().to_vec()),
        (4, 40956, f32::NAN.to_le_bytes().to_vec()),
        (5, 81918, vec![0xc0, 0x7f]),
    ]
}
/// A corrupted weight is refused alike by the original and the queue, and the restored weight gives identical
/// products again.
pub(super) fn corrupted_weight_cases<'c>(
    context: &Context<'_>,
    q: &mut PleClosedQueue<'c>,
    weights: &mut [DeviceBuffer<'_>],
    (embedding, streams, history): (&[f32], &[f32], &[f32]),
    tally: &mut Tally,
) -> Result<()> {
    for (weight, offset, bytes) in corruptions() {
        let saved = corrupt_weight(weights, (weight, offset), &bytes)?;
        let old = original(context, refs(weights), embedding, streams, history)?;
        let (refusal, _) = queued(q, refs(weights), embedding, streams, history)?;
        if old.refusal.is_none() || old.refusal != refusal {
            tally.differences += 1;
        }
        tally.guards += 1;
        weights[weight].copy_from(&saved)?;
        restored_weight_case(context, q, weights, (embedding, streams, history), tally)?;
    }
    Ok(())
}
/// Saves weight `weight` and overwrites `bytes` at `offset`; returns the saved bytes.
fn corrupt_weight(weights: &mut [DeviceBuffer<'_>], (weight, offset): (usize, usize), bytes: &[u8]) -> Result<Vec<u8>> {
    let mut saved = staging(weights[weight].bytes)?;
    weights[weight].copy_to(&mut saved)?;
    weights[weight].copy_from_range(offset, bytes)?;
    Ok(saved)
}
/// With the weight restored the original and the queue give identical, finite products again.
fn restored_weight_case<'c>(
    context: &Context<'_>,
    q: &mut PleClosedQueue<'c>,
    weights: &[DeviceBuffer<'_>],
    (embedding, streams, history): (&[f32], &[f32], &[f32]),
    tally: &mut Tally,
) -> Result<()> {
    let old = original(context, refs(weights), embedding, streams, history)?;
    let (refusal, products) = queued(q, refs(weights), embedding, streams, history)?;
    if refusal.is_some() || old.refusal.is_some() {
        tally.differences += 1;
    }
    for (a, b) in old.products.iter().zip(products) {
        tally.words += a.len();
        tally.differences += a.iter().zip(b).filter(|(a, b)| **a != *b).count();
    }
    tally.guards += 1;
    Ok(())
}
/// Whether the queue composes these weights with `key` as the key weight.
fn composes(
    q: &mut PleClosedQueue<'_>,
    (key, weights): (&DeviceBuffer<'_>, &[DeviceBuffer<'_>]),
    (embedding, streams, history): (&[f32], &[f32], &[f32]),
) -> bool {
    let aux = [&weights[2], &weights[3], &weights[4], &weights[5]];
    q.compose(PleClosedWeights { key, value: &weights[1], aux }, embedding, streams, history).is_ok()
}
/// A NaN embedding element and a short embedding are refused.
pub(super) fn invalid_input_cases(
    q: &mut PleClosedQueue<'_>,
    weights: &[DeviceBuffer<'_>],
    (embedding, streams, history): (&[f32], &[f32], &[f32]),
    tally: &mut Tally,
) {
    let mut invalid = embedding.to_vec();
    invalid[2559] = f32::NAN;
    if composes(q, (&weights[0], weights), (&invalid, streams, history)) {
        tally.differences += 1;
    }
    tally.guards += 1;
    if composes(q, (&weights[0], weights), (&embedding[..2559], streams, history)) {
        tally.differences += 1;
    }
    tally.guards += 1;
}
/// A key weight of another Context is refused.
pub(super) fn foreign_weight_case(
    q: &mut PleClosedQueue<'_>,
    weights: &[DeviceBuffer<'_>],
    foreign_key: &DeviceBuffer<'_>,
    inputs: (&[f32], &[f32], &[f32]),
    tally: &mut Tally,
) {
    if composes(q, (foreign_key, weights), inputs) {
        tally.differences += 1;
    }
    tally.guards += 1;
}
