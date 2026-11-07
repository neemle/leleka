//! Changed queue proof only; the actual cached full Key/Value operators run first.
use super::*;
use crate::{Device, Driver};

fn upload<'ctx>(context: &'ctx Context<'ctx>, bytes: &[u8]) -> Result<DeviceBuffer<'ctx>> {
    let mut owner = context.allocate(bytes.len())?;
    if let Err(error) = owner.copy_from(bytes) {
        return combine(Err(error), owner.release());
    }
    Ok(owner)
}
fn bf16(count: usize, seed: usize) -> Vec<u8> {
    (0..count)
        .flat_map(|i| {
            let value = ((i.wrapping_mul(3).wrapping_add(seed) % 17) as f32 - 8.0) / 4096.0;
            ((value.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect()
}
fn values(count: usize, seed: usize, zeros: bool) -> Vec<f32> {
    (0..count)
        .map(
            |i| {
                if zeros { if i % 2 == 0 { -0.0 } else { 0.0 } } else { ((i + seed) % 19) as f32 / 128.0 - 9.0 / 128.0 }
            },
        )
        .collect()
}
fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u32>> {
    let mut bytes = staging(buffer.bytes)?;
    buffer.copy_to(&mut bytes)?;
    Ok(bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect())
}
struct Reference {
    products: Vec<Vec<u32>>,
    refusal: Option<PleClosedRefusal>,
}
fn record(products: &mut Vec<Vec<u32>>, output: &DeviceBuffer<'_>) -> Result<bool> {
    let words = read(output)?;
    let valid = words.iter().all(|word| f32::from_bits(*word).is_finite());
    products.push(words);
    Ok(valid)
}
fn original(
    context: &Context<'_>,
    weights: [&DeviceBuffer<'_>; 6],
    embedding: &[f32],
    streams: &[f32],
    history: &[f32],
) -> Result<Reference> {
    let mut buffers: [Option<DeviceBuffer<'_>>; 13] = std::array::from_fn(|_| None);
    let operation = original_products(context, weights, [embedding, streams, history], &mut buffers);
    let mut cleanup = Ok(());
    for slot in &mut buffers {
        if let Some(buffer) = slot.take() {
            cleanup = combine(cleanup, buffer.release());
        }
    }
    drop(buffers);
    combine(operation, cleanup)
}
/// The ten cached operators in role order; stops at the first role whose product is not finite.
fn original_products<'c>(
    context: &'c Context<'_>,
    weights: [&DeviceBuffer<'_>; 6],
    [embedding, streams, history]: [&[f32]; 3],
    buffers: &mut [Option<DeviceBuffer<'c>>; 13],
) -> Result<Reference> {
    allocate_role_buffers(context, buffers, [embedding, streams, history])?;
    let mut products = Vec::new();
    products.try_reserve_exact(10).map_err(|_| Error::HostAllocation)?;
    for role in 0..10 {
        run_role(context, weights, buffers, role)?;
        if !record(&mut products, buffers[OUTPUTS[role]].as_ref().ok_or(Error::ContextPoisoned)?)? {
            return Ok(Reference { products, refusal: Some(REFUSALS[role]) });
        }
    }
    Ok(Reference { products, refusal: None })
}
/// The thirteen buffers of the ten operators, with the embedding, stream and history inputs uploaded.
fn allocate_role_buffers<'c>(
    context: &'c Context<'_>,
    buffers: &mut [Option<DeviceBuffer<'c>>; 13],
    [embedding, streams, history]: [&[f32]; 3],
) -> Result<()> {
    for (i, size) in SIZES[..13].iter().enumerate() {
        buffers[i] = Some(context.allocate(*size)?);
    }
    for (slot, values) in [(0, embedding), (1, streams), (2, history)] {
        buffers[slot].as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&float_staging(values)?)?;
    }
    Ok(())
}
/// One operator onto its disjoint true whole output, retaining all original dependencies.
fn run_role(
    context: &Context<'_>,
    weights: [&DeviceBuffer<'_>; 6],
    buffers: &mut [Option<DeviceBuffer<'_>>; 13],
    role: usize,
) -> Result<()> {
    let (inputs, outputs) = buffers.split_at_mut(OUTPUTS[role]);
    if role == 7 {
        return conv_history_role(context, weights[5], (role_input(inputs, 2)?, role_input(inputs, 9)?), outputs);
    }
    let output = outputs[0].as_mut().ok_or(Error::ContextPoisoned)?;
    match role {
        0 | 1 => projection_role(context, weights, inputs, (role, output)),
        2 | 3 | 6 => grouped_norm_role(context, weights, inputs, (role, output)),
        4 | 5 => elementwise_role(context, inputs, (role, output)),
        8 => Ok(()),
        9 => context.ple_residual_f32(role_input(inputs, 1)?, role_input(inputs, 8)?, role_input(inputs, 10)?, output),
        _ => unreachable!(),
    }
}
/// Input buffer `i` of a role.
fn role_input<'a, 'c>(inputs: &'a [Option<DeviceBuffer<'c>>], i: usize) -> Result<&'a DeviceBuffer<'c>> {
    inputs[i].as_ref().ok_or(Error::ContextPoisoned)
}
/// Roles 0 and 1: the key and value BF16 projections of the embedding.
fn projection_role(
    context: &Context<'_>,
    weights: [&DeviceBuffer<'_>; 6],
    inputs: &[Option<DeviceBuffer<'_>>],
    (role, output): (usize, &mut DeviceBuffer<'_>),
) -> Result<()> {
    use crate::Bf16ProjectionShape as Shape;
    match role {
        0 => context.bf16_f32(weights[0], role_input(inputs, 0)?, output, Shape { rows: 10240, columns: 2560 }),
        1 => context.bf16_f32(weights[1], role_input(inputs, 0)?, output, Shape { rows: 2560, columns: 2560 }),
        _ => unreachable!(),
    }
}
/// Roles 2, 3 and 6: the grouped norms.
fn grouped_norm_role(
    context: &Context<'_>,
    weights: [&DeviceBuffer<'_>; 6],
    inputs: &[Option<DeviceBuffer<'_>>],
    (role, output): (usize, &mut DeviceBuffer<'_>),
) -> Result<()> {
    match role {
        2 => context.ple_grouped_norm_f32(role_input(inputs, 3)?, weights[2], output),
        3 => context.ple_grouped_norm_f32(role_input(inputs, 1)?, weights[3], output),
        6 => context.ple_grouped_norm_f32(role_input(inputs, 8)?, weights[4], output),
        _ => unreachable!(),
    }
}
/// Roles 4 and 5: the signed gate and the broadcast.
fn elementwise_role(
    context: &Context<'_>,
    inputs: &[Option<DeviceBuffer<'_>>],
    (role, output): (usize, &mut DeviceBuffer<'_>),
) -> Result<()> {
    match role {
        4 => context.ple_signed_gate_f32(role_input(inputs, 5)?, role_input(inputs, 6)?, output),
        5 => context.ple_broadcast_f32(role_input(inputs, 4)?, role_input(inputs, 7)?, output),
        _ => unreachable!(),
    }
}
/// The convolution and the shifted history are two outputs of one operator.
fn conv_history_role<'c>(
    context: &Context<'_>,
    conv_weight: &DeviceBuffer<'_>,
    (history, normed): (&DeviceBuffer<'_>, &DeviceBuffer<'_>),
    outputs: &mut [Option<DeviceBuffer<'c>>],
) -> Result<()> {
    let (conv, next) = outputs.split_at_mut(1);
    context.ple_conv_history_f32(
        history,
        normed,
        conv_weight,
        conv[0].as_mut().ok_or(Error::ContextPoisoned)?,
        next[0].as_mut().ok_or(Error::ContextPoisoned)?,
    )
}
fn refs<'a, 'b>(weights: &'a [DeviceBuffer<'b>]) -> [&'a DeviceBuffer<'b>; 6] {
    [&weights[0], &weights[1], &weights[2], &weights[3], &weights[4], &weights[5]]
}
type QueuedProducts = (Option<PleClosedRefusal>, Vec<Vec<u32>>);
fn queued(
    queue: &mut PleClosedQueue<'_>,
    weights: [&DeviceBuffer<'_>; 6],
    embedding: &[f32],
    streams: &[f32],
    history: &[f32],
) -> Result<QueuedProducts> {
    let result = queue.compose(
        PleClosedWeights { key: weights[0], value: weights[1], aux: [weights[2], weights[3], weights[4], weights[5]] },
        embedding,
        streams,
        history,
    )?;
    let refusal = result.numerical_refusal();
    let mut products = Vec::new();
    products.try_reserve_exact(10).map_err(|_| Error::HostAllocation)?;
    for index in OUTPUTS {
        products.push(read(result.owner.buffer(index)?)?);
    }
    let flags = result.flags;
    drop(result);
    if flags.iter().any(|f| *f > 1) {
        return Err(Error::InvalidDriverValue("PLE fixture flags"));
    }
    Ok((refusal, products))
}
#[derive(Default)]
struct Tally {
    words: usize,
    differences: usize,
    guards: usize,
}
#[test]
#[ignore]
fn original_first_whole_ple_queue_causal_history_status_reset_and_cleanup() {
    if std::env::var("LELEKA_STRA169_RUN_PLE_CLOSED_QUEUE").as_deref() != Ok("yes") {
        return;
    }
    let driver = Driver::load().expect("actual driver");
    let device = driver.device(0).expect("actual device");
    let context = device.create_context(512 * 1024 * 1024).expect("actual context");
    let foreign = device.create_context(4 * 1024 * 1024).expect("actual foreign context");
    let mut weights = Vec::new();
    let mut queue = None;
    let mut foreign_weight = None;
    let result = queue_cases(&context, &foreign, (&mut weights, &mut queue, &mut foreign_weight));
    let mut cleanup = release_fixture(weights, queue, foreign_weight);
    let allocated = context.allocated_bytes();
    let foreign_allocated = foreign.allocated_bytes();
    cleanup = combine(cleanup, foreign.close());
    cleanup = combine(cleanup, context.close());
    let tally = combine(result, cleanup).expect("original-first PLE and full cleanup");
    assert_eq!(allocated, 0);
    assert_eq!(foreign_allocated, 0);
    assert_eq!(tally.differences, 0);
    assert_eq!(tally.guards, 16);
    eprintln!(
        "PLE_CLOSED_QUEUE PASS words={} differences={} guards={} \
         original_first=true causal_history=true allocated0=true",
        tally.words, tally.differences, tally.guards
    );
    tiny_budget_refused(&device);
}
/// The queue, the foreign weight and the weights are released (queue first) whatever the cases returned.
fn release_fixture<'c>(
    mut weights: Vec<DeviceBuffer<'c>>,
    mut queue: Option<PleClosedQueue<'c>>,
    mut foreign_weight: Option<DeviceBuffer<'_>>,
) -> Result<()> {
    let mut cleanup = Ok(());
    if let Some(q) = queue.take() {
        cleanup = combine(cleanup, q.close());
    }
    drop(queue);
    if let Some(buffer) = foreign_weight.take() {
        cleanup = combine(cleanup, buffer.release());
    }
    drop(foreign_weight);
    for buffer in weights.drain(..) {
        cleanup = combine(cleanup, buffer.release());
    }
    drop(weights);
    cleanup
}
/// A context one byte under the queue's charge plus reserve refuses the queue and keeps nothing.
fn tiny_budget_refused(device: &Device<'_>) {
    let tiny = device.create_context(CHARGE + RESERVE - 1).expect("actual budget context");
    let refused = matches!(tiny.ple_closed_queue(), Err(Error::BudgetExceeded));
    let allocated = tiny.allocated_bytes();
    let closed = tiny.close();
    assert!(refused);
    assert_eq!(allocated, 0);
    assert!(closed.is_ok());
}
/// The six weights: key, value, three aux norms and the convolution.
fn upload_weights<'c>(context: &'c Context<'c>, weights: &mut Vec<DeviceBuffer<'c>>) -> Result<()> {
    weights.try_reserve_exact(6).map_err(|_| Error::HostAllocation)?;
    weights.push(upload(context, &bf16(10240 * 2560, 2))?);
    weights.push(upload(context, &bf16(2560 * 2560, 3))?);
    for _ in 0..3 {
        weights.push(upload(context, &float_staging(&vec![1.0; 10240])?)?);
    }
    weights.push(upload(context, &bf16(4 * 10240, 4))?);
    Ok(())
}
/// The weights, the queue and the foreign weight stay owned by the caller so it can release them on any error.
fn queue_cases<'c>(
    context: &'c Context<'c>,
    foreign: &'c Context<'c>,
    (weights, queue, foreign_weight): (
        &mut Vec<DeviceBuffer<'c>>,
        &mut Option<PleClosedQueue<'c>>,
        &mut Option<DeviceBuffer<'c>>,
    ),
) -> Result<Tally> {
    upload_weights(context, weights)?;
    *queue = Some(context.ple_closed_queue()?);
    let q = queue.as_mut().ok_or(Error::ContextPoisoned)?;
    let mut tally = Tally::default();
    let history = causal_history_cases(context, q, weights, &mut tally)?;
    refusal_cases(context, foreign, (q, weights, foreign_weight), (&history[..], &mut tally))?;
    Ok(tally)
}
/// Everything after the causal history: corrupted weights, invalid inputs, the foreign weight, the alias and the
/// status buffer.
fn refusal_cases<'c>(
    context: &'c Context<'c>,
    foreign: &'c Context<'c>,
    (q, weights, foreign_weight): (&mut PleClosedQueue<'c>, &mut Vec<DeviceBuffer<'c>>, &mut Option<DeviceBuffer<'c>>),
    (history, tally): (&[f32], &mut Tally),
) -> Result<()> {
    let embedding = values(2560, 3, false);
    let streams = values(10240, 5, false);
    let inputs = (&embedding[..], &streams[..], history);
    corrupted_weight_cases(context, q, weights, inputs, tally)?;
    let before = read(q.buffer(12)?)?;
    invalid_input_cases(q, weights, inputs, tally);
    *foreign_weight = Some(foreign.allocate(1024)?);
    foreign_weight_case(q, weights, foreign_weight.as_ref().ok_or(Error::ContextPoisoned)?, inputs, tally);
    alias_refused_and_status_unchanged(q, &before, tally)
}
/// A weight view of the queue's own buffer is refused, and the status buffer still holds what it held before the
/// refusals.
fn alias_refused_and_status_unchanged(q: &mut PleClosedQueue<'_>, before: &[u32], tally: &mut Tally) -> Result<()> {
    if !matches!(q.weight(q.buffer(0)?, 10240, 4), Err(Error::OutputAliasesInput)) {
        tally.differences += 1;
    }
    tally.guards += 1;
    if read(q.buffer(12)?)? != before {
        tally.differences += 1;
    }
    Ok(())
}
/// Four causal rows: each candidate history must equal the original complete history first. Returns the last one.
fn causal_history_cases<'c>(
    context: &Context<'_>,
    q: &mut PleClosedQueue<'c>,
    weights: &[DeviceBuffer<'_>],
    tally: &mut Tally,
) -> Result<Vec<f32>> {
    let mut history = values(92160, 5, false);
    for case in 0..4 {
        let embedding = values(2560, case * 3, case == 2);
        let streams = values(10240, case * 5, case == 2);
        let old = original(context, refs(weights), &embedding, &streams, &history)?;
        let (refusal, products) = queued(q, refs(weights), &embedding, &streams, &history)?;
        if old.refusal.is_some() || refusal.is_some() {
            tally.differences += 1;
        }
        for (a, b) in old.products.iter().zip(&products) {
            tally.words += a.len();
            tally.differences += a.iter().zip(b).filter(|(a, b)| a != b).count();
            if a.len() != b.len() {
                tally.differences += 1;
            }
        }
        // The genuine previous candidate history supplies the next causal
        // row; it must equal the original complete history first.
        history = products[8].iter().map(|word| f32::from_bits(*word)).collect();
    }
    Ok(history)
}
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
fn corrupted_weight_cases<'c>(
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
fn invalid_input_cases(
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
fn foreign_weight_case(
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
