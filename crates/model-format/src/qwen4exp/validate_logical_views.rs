//! Moved out of the parent module by STRA-338: fn validate_logical_views.

#[allow(unused_imports)]
use super::*;


pub(super) fn validate_logical_views(
    mut shards: [LogicalShardView<'_>; 2],
) -> Result<ValidatedBindingView, BindingError> {
    for (number, shard) in shards.iter().enumerate() {
        let (expected_no, expected_count) = (number as u64, 2);
        if shard.index.summary.split_no != Some(expected_no)
            || shard.metadata.split_no != Some(expected_no)
        {
            return Err(BindingError::Split("split.no"));
        }
        if shard.index.summary.split_count != Some(expected_count)
            || shard.metadata.split_count != Some(expected_count)
        {
            return Err(BindingError::Split("split.count"));
        }
        if shard.index.summary.split_tensors_count != Some(1224)
            || shard.metadata.split_tensors_count != Some(1224)
        {
            return Err(BindingError::Split("split.tensors.count"));
        }
    }
    for (number, shard) in shards.iter().enumerate() {
        let expected_tensors = if number == 0 { 1223 } else { 1 };
        if shard.index.tensors.len() != expected_tensors {
            return Err(BindingError::Split("indexed_tensor_count"));
        }
    }
    if shards[0].metadata.architecture.as_deref() != Some("qwen4exp") {
        return Err(BindingError::Metadata("general.architecture"));
    }
    if shards[1]
        .metadata
        .architecture
        .as_deref()
        .is_some_and(|value| value != "qwen4exp")
    {
        return Err(BindingError::Metadata("general.architecture"));
    }
    let topology = topology(&shards[0].metadata)?;
    let tokenizer = gguf::validate_tokenizer_metadata(
        shards[0]
            .metadata
            .tokenizer
            .take()
            .ok_or(BindingError::Tokenizer("required_fields"))?,
    )
    .map_err(|_| BindingError::Tokenizer("invalid_metadata"))?;
    validate_tokenizer(&tokenizer)?;
    let roles = validate_role_inventory(&shards)?;
    Ok(ValidatedBindingView {
        topology,
        tokenizer,
        roles,
    })
}
