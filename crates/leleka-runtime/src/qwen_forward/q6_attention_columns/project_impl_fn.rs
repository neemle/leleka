//! Moved out of the parent module by STRA-338: fn project_impl.

#[allow(unused_imports)]
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn project_impl<'source, 'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    inputs: &[&'source ResidualReady],
    role: Role,
    retain: bool,
) -> Result<Vec<ProjectionRow<'source, 'ctx>>> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
        if role == Role::GdnQkv {
            crate::qwen_forward::owner_wall_profile::Stage::Gdn
        } else {
            crate::qwen_forward::owner_wall_profile::Stage::Qsa
        },
    );
    if retain && role != Role::GdnQkv {
        return Err(Error::IdentityMismatch);
    }
    let context = cache.retained_context(binding, chunk.context()?)?;
    let origin = chunk.original_session()?.target_origin()?;
    let tokens = inputs.len();
    if !(1..=64).contains(&tokens) || tokens != chunk.micro_len()? {
        return Err(Error::InvalidDimension);
    }
    for (local, input) in inputs.iter().enumerate() {
        let index = chunk.micro_row_index(local)?;
        chunk.validate_attention_input(index, layer, input)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        let (token, position) = chunk.row_ids(index)?;
        input.identity().validate(token, position, layer)?;
        if input.identity().layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        validate_values(input.mixed(), 2560)?;
        if local > 0 {
            let previous = inputs[local - 1];
            if previous.identity().position().get().checked_add(1)
                != Some(input.identity().position().get())
            {
                return Err(Error::InvalidPosition);
            }
            if inputs[..local]
                .iter()
                .any(|prior| std::ptr::eq(*prior, *input))
            {
                return Err(Error::IdentityMismatch);
            }
        }
    }
    let (matrix, provider) = match role {
        Role::GdnQkv => {
            let entry = cache.gdn(binding, layer.get())?;
            if entry.weights.shape(GdnMatrixRole::Qkv) != (2560, 10240) {
                return Err(Error::InvalidDimension);
            }
            let (matrix, kind) = cache.gdn_matrix(entry, GdnMatrixRole::Qkv)?;
            if kind != GdnMatrixKind::Q6K {
                return Err(Error::Unsupported(Stage::Gdn));
            }
            (matrix, Provider::Gdn(entry.weights.clone()))
        }
        _ => {
            let entry = cache.qsa(binding, layer.get())?;
            let matrix_role = role.qsa().ok_or(Error::IdentityMismatch)?;
            if entry.weights.shape(matrix_role) != (2560, role.rows()) {
                return Err(Error::InvalidDimension);
            }
            let (matrix, kind) = cache.qsa_matrix(entry, matrix_role)?;
            if kind != QsaMatrixKind::Q6K {
                return Err(Error::Unsupported(Stage::QsaIndex));
            }
            (matrix, Provider::Qsa(entry.weights.clone()))
        }
    };
    // Bounded host columns/outputs (<4MiB each) fit the chunk per-row ledger.
    // No device output is retained across scalar recurrence's128MiB preflight.
    let elements = tokens.checked_mul(2560).ok_or(Error::Overflow)?;
    let mut columns = Vec::new();
    columns
        .try_reserve_exact(elements)
        .map_err(|_| Error::InputAllocation)?;
    for input in inputs {
        columns.extend_from_slice(input.mixed());
    }
    if retain {
        let modules = cache.chunk_modules(binding, context)?;
        let output = numeric_retained(context, matrix, &columns, role.rows(), tokens, modules)?;
        let shared = Rc::new(RetainedColumns {
            failed: modules.failure_flag().clone(),
            tokens,
            buffer: Some(output),
        });
        let mut result = Vec::new();
        result
            .try_reserve_exact(tokens)
            .map_err(|_| Error::InputAllocation)?;
        for (local, source) in inputs.iter().enumerate() {
            result.push(ProjectionRow {
                binding: binding.identity(),
                origin: origin.clone(),
                context,
                layer,
                role,
                source,
                provider: provider.clone(),
                values: None,
                retained: Some((shared.clone(), local)),
            });
        }
        return Ok(result);
    }
    let outputs = numeric(
        context,
        matrix,
        &columns,
        role.rows(),
        tokens,
        cache.chunk_modules(binding, context)?,
    )?;
    validate_values(
        &outputs,
        tokens.checked_mul(role.rows()).ok_or(Error::Overflow)?,
    )?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(tokens)
        .map_err(|_| Error::InputAllocation)?;
    for (source, values) in inputs.iter().zip(outputs.chunks_exact(role.rows())) {
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(role.rows())
            .map_err(|_| Error::InputAllocation)?;
        owned.extend_from_slice(values);
        result.push(ProjectionRow {
            binding: binding.identity(),
            origin: origin.clone(),
            context,
            layer,
            role,
            source,
            provider: provider.clone(),
            values: Some(owned.into_boxed_slice()),
            retained: None,
        });
    }
    Ok(result)
}
