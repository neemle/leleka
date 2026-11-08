//! Moved out of the parent module by STRA-338: fn compose_inner, fn compose_observed, fn compose_queued.

#[allow(unused_imports)]
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn compose_inner(
    transport: &mut Transport<'_>,
    key_matrix: &DeviceBuffer<'_>,
    value_matrix: &DeviceBuffer<'_>,
    aux: [&DeviceBuffer<'_>; 4],
    embedding: &[f32],
    streams: &[f32],
    history: &[f32],
) -> Result<PleCandidate> {
    let (raw_key, value_index) = project_key_value(transport, key_matrix, value_matrix, embedding)?;
    let residual = transport.upload(streams)?;
    let prior = transport.upload(history)?;
    let gate_index = gate_of(transport, &raw_key, residual, aux)?;
    let (gated_index, normalized, normalized_index) = gate_value(transport, value_index, gate_index, aux[2])?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if super::super::super::oracle_capture::enabled() {
        super::super::super::oracle_capture::stage_f32(1, "ple_normalized", &normalized.values)?;
    }
    let (conv_index, next) = conv_history(transport, aux[3], prior, normalized_index)?;
    finish_streams(transport, (residual, gated_index, conv_index), next)
}

/// The new residual streams from the residual, the gated value and the conv output; both outputs validated last.
fn finish_streams(
    transport: &mut Transport<'_>,
    (residual, gated_index, conv_index): (usize, usize, usize),
    next: Finite,
) -> Result<PleCandidate> {
    let context = transport.context;
    let result = transport.produce(Role::Streams, |inputs, output| {
        context
            .ple_residual_f32(at(inputs, residual)?, at(inputs, gated_index)?, at(inputs, conv_index)?, output)
            .map_err(ple_driver_error)
    })?;
    transport.validate(&next, Role::History)?;
    transport.validate(&result, Role::Streams)?;
    Ok(PleCandidate { streams: result.values, history: next.values })
}

/// The embedding through the key and value projections: the raw key, and the validated index of the value.
fn project_key_value(
    transport: &mut Transport<'_>,
    key_matrix: &DeviceBuffer<'_>,
    value_matrix: &DeviceBuffer<'_>,
    embedding: &[f32],
) -> Result<(Finite, usize)> {
    let context = transport.context;
    let emb = transport.upload(embedding)?;
    let raw_key = transport.produce(Role::Key, |inputs, output| {
        context
            .bf16_f32(key_matrix, at(inputs, emb)?, output, Bf16ProjectionShape { rows: PLE_HC, columns: 2560 })
            .map_err(ple_driver_error)
    })?;
    let value = transport.produce(Role::Value, |inputs, output| {
        context
            .bf16_f32(value_matrix, at(inputs, emb)?, output, Bf16ProjectionShape { rows: 2560, columns: 2560 })
            .map_err(ple_driver_error)
    })?;
    let value_index = transport.validate(&value, Role::Value)?;
    transport.release(emb)?;
    Ok((raw_key, value_index))
}

/// The grouped norms of the raw key and of the residual streams, and the signed gate of the two (its validated index).
fn gate_of(
    transport: &mut Transport<'_>,
    raw_key: &Finite,
    residual: usize,
    aux: [&DeviceBuffer<'_>; 4],
) -> Result<usize> {
    let context = transport.context;
    let (key_index, query_index) = norm_pair(transport, raw_key, residual, aux)?;
    let gate = transport.produce(Role::Gate, |inputs, output| {
        context.ple_signed_gate_f32(at(inputs, key_index)?, at(inputs, query_index)?, output).map_err(ple_driver_error)
    })?;
    transport.validate(&gate, Role::Gate)
}

/// The grouped norms of the raw key and of the residual streams: their validated indices.
fn norm_pair(
    transport: &mut Transport<'_>,
    raw_key: &Finite,
    residual: usize,
    aux: [&DeviceBuffer<'_>; 4],
) -> Result<(usize, usize)> {
    let context = transport.context;
    let raw_key_index = transport.validate(raw_key, Role::Key)?;
    let key = transport.produce(Role::KeyNorm, |inputs, output| {
        context.ple_grouped_norm_f32(at(inputs, raw_key_index)?, aux[0], output).map_err(ple_driver_error)
    })?;
    let query = transport.produce(Role::QueryNorm, |inputs, output| {
        context.ple_grouped_norm_f32(at(inputs, residual)?, aux[1], output).map_err(ple_driver_error)
    })?;
    let key_index = transport.validate(&key, Role::KeyNorm)?;
    let query_index = transport.validate(&query, Role::QueryNorm)?;
    Ok((key_index, query_index))
}

/// The value broadcast by the gate, and its grouped norm: (gated index, normalized output, normalized index).
fn gate_value(
    transport: &mut Transport<'_>,
    value_index: usize,
    gate_index: usize,
    norm: &DeviceBuffer<'_>,
) -> Result<(usize, Finite, usize)> {
    let context = transport.context;
    let gated = transport.produce(Role::Gated, |inputs, output| {
        context.ple_broadcast_f32(at(inputs, value_index)?, at(inputs, gate_index)?, output).map_err(ple_driver_error)
    })?;
    let gated_index = transport.validate(&gated, Role::Gated)?;
    let normalized = transport.produce(Role::Normalized, |inputs, output| {
        context.ple_grouped_norm_f32(at(inputs, gated_index)?, norm, output).map_err(ple_driver_error)
    })?;
    let normalized_index = transport.validate(&normalized, Role::Normalized)?;
    Ok((gated_index, normalized, normalized_index))
}

/// One kernel produces two disjoint outputs; both must receive their own
/// full finite readback in the original conv-then-history order.
fn conv_history(
    transport: &mut Transport<'_>,
    conv_weights: &DeviceBuffer<'_>,
    prior: usize,
    normalized_index: usize,
) -> Result<(usize, Finite)> {
    let context = transport.context;
    let conv = transport.allocate(PLE_HC * 4)?;
    let next = transport.allocate(PLE_HISTORY * 4)?;
    let operands = conv_operands(&mut transport.buffers, conv, prior, normalized_index)?;
    let result = context
        .ple_conv_history_f32(
            operands.prior,
            operands.normalized,
            conv_weights,
            leleka_cuda_driver::PleConvResult { output: operands.conv, next_history: operands.next },
        )
        .map_err(ple_driver_error);
    transport.note(&result);
    result?;
    let conv = transport.certify(conv, Role::Conv)?;
    let next = transport.certify(next, Role::History)?;
    let conv_index = transport.validate(&conv, Role::Conv)?;
    Ok((conv_index, next))
}

/// The four buffers of the conv-and-history kernel: two inputs read, two outputs written.
struct ConvOperands<'a, 'ctx> {
    prior: &'a DeviceBuffer<'ctx>,
    normalized: &'a DeviceBuffer<'ctx>,
    conv: &'a mut DeviceBuffer<'ctx>,
    next: &'a mut DeviceBuffer<'ctx>,
}

fn conv_operands<'a, 'ctx>(
    buffers: &'a mut [Option<DeviceBuffer<'ctx>>],
    conv: usize,
    prior: usize,
    normalized_index: usize,
) -> Result<ConvOperands<'a, 'ctx>> {
    let (inputs, outputs) = buffers.split_at_mut(conv);
    let (conv_output, next_output) = outputs.split_at_mut(1);
    Ok(ConvOperands {
        prior: at(inputs, prior)?,
        normalized: at(inputs, normalized_index)?,
        conv: conv_output[0].as_mut().ok_or(Error::IdentityMismatch)?,
        next: next_output[0].as_mut().ok_or(Error::IdentityMismatch)?,
    })
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn compose_observed(
    context: &Context<'_>,
    key_matrix: &DeviceBuffer<'_>,
    value_matrix: &DeviceBuffer<'_>,
    aux: [&DeviceBuffer<'_>; 4],
    embedding: &[f32],
    streams: &[f32],
    history: &[f32],
    failed: Rc<Cell<bool>>,
) -> Result<ObservedOutput> {
    admit(key_matrix, value_matrix, &aux, embedding, streams, history)?;
    let mut transport = Transport::new(context, failed)?;
    transport.observations = Some(Vec::new());
    let result = compose_inner(&mut transport, key_matrix, value_matrix, aux, embedding, streams, history);
    let observations = transport.observations.take().ok_or(Error::IdentityMismatch)?;
    let output = transport.finish(result)?;
    Ok((output, observations))
}

/// Explicit selected producer only. The caller retains the real PleOwner,
/// current TokenLayer, prior and exact cache weight lineage before/after this call.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn compose_queued(
    queue: &mut leleka_cuda_driver::PleClosedQueue<'_>,
    context: &Context<'_>,
    key_matrix: &DeviceBuffer<'_>,
    value_matrix: &DeviceBuffer<'_>,
    aux: [&DeviceBuffer<'_>; 4],
    embedding: &[f32],
    streams: &[f32],
    history: &[f32],
    failed: Rc<Cell<bool>>,
) -> Result<PleCandidate> {
    admit(key_matrix, value_matrix, &aux, embedding, streams, history)?;
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    let weights = leleka_cuda_driver::PleClosedWeights { key: key_matrix, value: value_matrix, aux };
    let result = compose_on_queue(queue, context, weights, embedding, streams, history);
    if matches!(result, Err(Error::CudaExecution)) || queue.is_failed() {
        failed.set(true);
    }
    result
}

fn compose_on_queue(
    queue: &mut leleka_cuda_driver::PleClosedQueue<'_>,
    context: &Context<'_>,
    weights: leleka_cuda_driver::PleClosedWeights<'_, '_>,
    embedding: &[f32],
    streams: &[f32],
    history: &[f32],
) -> Result<PleCandidate> {
    queue.validate_context(context).map_err(ple_driver_error)?;
    let completion = queue.compose(weights, embedding, streams, history).map_err(ple_driver_error)?;
    let (streams, history) = completion.into_parts().map_err(|_| Error::NonFinite)?;
    ple_values(&streams, PLE_HC)?;
    ple_values(&history, PLE_HISTORY)?;
    Ok(PleCandidate { streams, history })
}
