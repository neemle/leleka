//! Moved out of the parent module by STRA-338: fn ple_cuda, fn ple_project, fn ple_budget, fn ple_values, fn ple_zeros, fn ple_upload.

#[allow(unused_imports)]
use super::*;

pub(super) fn ple_cuda(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &PleWeights,
    embedding: &[f32],
    streams: &[f32],
    history: &[f32],
    resident: Option<(&DenseWeightCache<'_>, &PleResident)>,
) -> Result<PleCandidate> {
    let emb = ple_upload_f32(context, embedding)?;
    let key_values = ple_project(
        context,
        binding,
        weights,
        PleMatrixRole::Key,
        &emb,
        resident,
    )?;
    let value_values = ple_project(
        context,
        binding,
        weights,
        PleMatrixRole::Value,
        &emb,
        resident,
    )?;
    emb.release().map_err(ple_driver_error)?;
    let raw_key = ple_upload_f32(context, &key_values)?;
    let value = ple_upload_f32(context, &value_values)?;
    let residual = ple_upload_f32(context, streams)?;
    let prior = ple_upload_f32(context, history)?;
    let aux = resident.map(|(c, r)| c.ple_aux(r)).transpose()?;
    let norm_key_owned = if aux.is_none() {
        Some(ple_upload_f32(context, weights.norm_key())?)
    } else {
        None
    };
    let norm_query_owned = if aux.is_none() {
        Some(ple_upload_f32(context, weights.norm_query())?)
    } else {
        None
    };
    let norm_conv_owned = if aux.is_none() {
        Some(ple_upload_f32(context, weights.norm_conv())?)
    } else {
        None
    };
    let conv_owned = if aux.is_none() {
        Some(ple_upload_u16(context, weights.conv())?)
    } else {
        None
    };
    let norm_key = aux
        .map(|v| v[0])
        .or(norm_key_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let norm_query = aux
        .map(|v| v[1])
        .or(norm_query_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let norm_conv = aux
        .map(|v| v[2])
        .or(norm_conv_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let conv_weights = aux
        .map(|v| v[3])
        .or(conv_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let mut key = context.allocate(PLE_HC * 4).map_err(ple_driver_error)?;
    let mut query = context.allocate(PLE_HC * 4).map_err(ple_driver_error)?;
    let mut gate = context.allocate(16).map_err(ple_driver_error)?;
    let mut gated = context.allocate(PLE_HC * 4).map_err(ple_driver_error)?;
    let mut normalized = context.allocate(PLE_HC * 4).map_err(ple_driver_error)?;
    let mut conv = context.allocate(PLE_HC * 4).map_err(ple_driver_error)?;
    let mut result = context.allocate(PLE_HC * 4).map_err(ple_driver_error)?;
    let mut next = context
        .allocate(PLE_HISTORY * 4)
        .map_err(ple_driver_error)?;
    context
        .ple_grouped_norm_f32(&raw_key, norm_key, &mut key)
        .map_err(ple_driver_error)?;
    let _ = ple_download(&key, PLE_HC)?;
    context
        .ple_grouped_norm_f32(&residual, norm_query, &mut query)
        .map_err(ple_driver_error)?;
    let _ = ple_download(&query, PLE_HC)?;
    context
        .ple_signed_gate_f32(&key, &query, &mut gate)
        .map_err(ple_driver_error)?;
    let _ = ple_download(&gate, 4)?;
    context
        .ple_broadcast_f32(&value, &gate, &mut gated)
        .map_err(ple_driver_error)?;
    let _ = ple_download(&gated, PLE_HC)?;
    context
        .ple_grouped_norm_f32(&gated, norm_conv, &mut normalized)
        .map_err(ple_driver_error)?;
    let _ = ple_download(&normalized, PLE_HC)?;
    context
        .ple_conv_history_f32(&prior, &normalized, conv_weights, &mut conv, &mut next)
        .map_err(ple_driver_error)?;
    let _ = ple_download(&conv, PLE_HC)?;
    let next_values = ple_download(&next, PLE_HISTORY)?;
    context
        .ple_residual_f32(&residual, &gated, &conv, &mut result)
        .map_err(ple_driver_error)?;
    let result_values = ple_download(&result, PLE_HC)?;
    // No candidate can escape until fallible owned resource release succeeds.
    for buffer in [
        next, result, conv, normalized, gated, gate, query, key, prior, residual, value, raw_key,
    ] {
        buffer.release().map_err(ple_driver_error)?;
    }
    for buffer in [
        conv_owned,
        norm_conv_owned,
        norm_query_owned,
        norm_key_owned,
    ]
    .into_iter()
    .flatten()
    {
        buffer.release().map_err(ple_driver_error)?;
    }
    Ok(PleCandidate {
        streams: result_values,
        history: next_values,
    })
}
pub(super) fn ple_project(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &PleWeights,
    role: PleMatrixRole,
    embedding: &DeviceBuffer<'_>,
    resident: Option<(&DenseWeightCache<'_>, &PleResident)>,
) -> Result<Box<[f32]>> {
    if role == PleMatrixRole::Key
        && let Some((cache, entry)) = resident
    {
        // Same fixed columns select the original per-row reduction. The full
        // readback must be finite before any downstream PLE state is built.
        let matrix = cache.ple_key(entry)?;
        let mut output = context.allocate(PLE_HC * 4).map_err(ple_driver_error)?;
        let result = (|| {
            context
                .bf16_f32(
                    matrix,
                    embedding,
                    &mut output,
                    Bf16ProjectionShape {
                        rows: PLE_HC,
                        columns: 2560,
                    },
                )
                .map_err(ple_driver_error)?;
            ple_download(&output, PLE_HC)
        })();
        // Attempt release even after projection/readback refusal, preserving
        // the primary error and withholding success if cleanup fails.
        let close = output.release().map_err(ple_driver_error);
        let values = result?;
        close?;
        return Ok(values);
    }
    let rows = if role == PleMatrixRole::Key {
        PLE_HC
    } else {
        2560
    };
    let mut values = Vec::new();
    values
        .try_reserve_exact(rows)
        .map_err(|_| Error::InputAllocation)?;
    // Every admitted tile overwrites all 64 outputs. Reuse one scratch buffer
    // per projection instead of allocating and freeing it for every tile.
    let mut output = context.allocate(64 * 4).map_err(ple_driver_error)?;
    for first in (0..rows).step_by(64) {
        let owned;
        let matrix = if let Some((cache, entry)) = resident {
            owned = None;
            cache.ple_value_tile(entry, first)?
        } else {
            let block = binding
                .ple_matrix_block(weights, role, first, 64)
                .map_err(binding_error)?;
            if block.rows() != 64 || block.bytes().len() != 64 * 2560 * 2 {
                return Err(Error::InvalidDimension);
            }
            owned = Some(ple_upload(context, block.bytes())?);
            owned.as_ref().ok_or(Error::IdentityMismatch)?
        };
        context
            .bf16_f32(
                matrix,
                embedding,
                &mut output,
                Bf16ProjectionShape {
                    rows: 64,
                    columns: 2560,
                },
            )
            .map_err(ple_driver_error)?;
        let decoded = ple_download(&output, 64)?;
        values.extend_from_slice(&decoded);
        if let Some(matrix) = owned {
            matrix.release().map_err(ple_driver_error)?;
        }
    }
    output.release().map_err(ple_driver_error)?;
    Ok(values.into_boxed_slice())
}
pub(super) fn ple_budget(context: &Context<'_>) -> Result<()> {
    if context
        .allocated_bytes()
        .checked_add(PLE_DEVICE_PEAK)
        .is_none_or(|n| n > context.budget_bytes())
    {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
pub(super) fn ple_values(values: &[f32], count: usize) -> Result<()> {
    if values.len() != count {
        return Err(Error::InvalidDimension);
    }
    if values.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}
pub(super) fn ple_zeros(count: usize) -> Result<Box<[f32]>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    values.resize(count, 0.0);
    Ok(values.into_boxed_slice())
}
pub(super) fn ple_upload<'ctx>(context: &'ctx Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'ctx>> {
    let mut buffer = context.allocate(bytes.len()).map_err(ple_driver_error)?;
    buffer.copy_from(bytes).map_err(ple_driver_error)?;
    Ok(buffer)
}
