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
    let context = transport.context;
    let emb = transport.upload(embedding)?;
    let raw_key = transport.produce(Role::Key, |inputs, output| {
        context
            .bf16_f32(
                key_matrix,
                at(inputs, emb)?,
                output,
                Bf16ProjectionShape {
                    rows: PLE_HC,
                    columns: 2560,
                },
            )
            .map_err(ple_driver_error)
    })?;
    let value = transport.produce(Role::Value, |inputs, output| {
        context
            .bf16_f32(
                value_matrix,
                at(inputs, emb)?,
                output,
                Bf16ProjectionShape {
                    rows: 2560,
                    columns: 2560,
                },
            )
            .map_err(ple_driver_error)
    })?;
    let value_index = transport.validate(&value, Role::Value)?;
    transport.release(emb)?;
    let residual = transport.upload(streams)?;
    let prior = transport.upload(history)?;
    let raw_key_index = transport.validate(&raw_key, Role::Key)?;
    let key = transport.produce(Role::KeyNorm, |inputs, output| {
        context
            .ple_grouped_norm_f32(at(inputs, raw_key_index)?, aux[0], output)
            .map_err(ple_driver_error)
    })?;
    let query = transport.produce(Role::QueryNorm, |inputs, output| {
        context
            .ple_grouped_norm_f32(at(inputs, residual)?, aux[1], output)
            .map_err(ple_driver_error)
    })?;
    let key_index = transport.validate(&key, Role::KeyNorm)?;
    let query_index = transport.validate(&query, Role::QueryNorm)?;
    let gate = transport.produce(Role::Gate, |inputs, output| {
        context
            .ple_signed_gate_f32(at(inputs, key_index)?, at(inputs, query_index)?, output)
            .map_err(ple_driver_error)
    })?;
    let gate_index = transport.validate(&gate, Role::Gate)?;
    let gated = transport.produce(Role::Gated, |inputs, output| {
        context
            .ple_broadcast_f32(at(inputs, value_index)?, at(inputs, gate_index)?, output)
            .map_err(ple_driver_error)
    })?;
    let gated_index = transport.validate(&gated, Role::Gated)?;
    let normalized = transport.produce(Role::Normalized, |inputs, output| {
        context
            .ple_grouped_norm_f32(at(inputs, gated_index)?, aux[2], output)
            .map_err(ple_driver_error)
    })?;
    let normalized_index = transport.validate(&normalized, Role::Normalized)?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if super::super::super::oracle_capture::enabled() {
        super::super::super::oracle_capture::stage_f32(1, "ple_normalized", &normalized.values)?;
    }
    // One kernel produces two disjoint outputs; both must receive their own
    // full finite readback in the original conv-then-history order.
    let conv = transport.allocate(PLE_HC * 4)?;
    let next = transport.allocate(PLE_HISTORY * 4)?;
    let (inputs, outputs) = transport.buffers.split_at_mut(conv);
    let (conv_output, next_output) = outputs.split_at_mut(1);
    let result = context
        .ple_conv_history_f32(
            at(inputs, prior)?,
            at(inputs, normalized_index)?,
            aux[3],
            conv_output[0].as_mut().ok_or(Error::IdentityMismatch)?,
            next_output[0].as_mut().ok_or(Error::IdentityMismatch)?,
        )
        .map_err(ple_driver_error);
    transport.note(&result);
    result?;
    let conv = transport.certify(conv, Role::Conv)?;
    let next = transport.certify(next, Role::History)?;
    let conv_index = transport.validate(&conv, Role::Conv)?;
    let result = transport.produce(Role::Streams, |inputs, output| {
        context
            .ple_residual_f32(
                at(inputs, residual)?,
                at(inputs, gated_index)?,
                at(inputs, conv_index)?,
                output,
            )
            .map_err(ple_driver_error)
    })?;
    transport.validate(&next, Role::History)?;
    transport.validate(&result, Role::Streams)?;
    Ok(PleCandidate {
        streams: result.values,
        history: next.values,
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
    let result = compose_inner(
        &mut transport,
        key_matrix,
        value_matrix,
        aux,
        embedding,
        streams,
        history,
    );
    let observations = transport
        .observations
        .take()
        .ok_or(Error::IdentityMismatch)?;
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
    if failed.get() { return Err(Error::CudaExecution); }
    let result = (|| {
        queue.validate_context(context).map_err(ple_driver_error)?;
        let completion = queue.compose(leleka_cuda_driver::PleClosedWeights {
            key: key_matrix, value: value_matrix, aux,
        }, embedding, streams, history).map_err(ple_driver_error)?;
        let (streams, history) = completion.into_parts().map_err(|_| Error::NonFinite)?;
        ple_values(&streams, PLE_HC)?;
        ple_values(&history, PLE_HISTORY)?;
        Ok(PleCandidate { streams, history })
    })();
    if matches!(result, Err(Error::CudaExecution)) || queue.is_failed() { failed.set(true); }
    result
}
