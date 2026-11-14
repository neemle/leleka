//! Cross-shard validation of the two logical shard views: split numbers and tensor counts, architecture,
//! topology, tokenizer and the tensor role inventory; yields the validated binding view.

use super::{
    BindingError, LogicalShardView, ValidatedBindingView, gguf, topology, validate_role_inventory, validate_tokenizer,
};

pub(super) fn validate_logical_views(
    mut shards: [LogicalShardView<'_>; 2],
) -> Result<ValidatedBindingView, BindingError> {
    check_split_numbers(&shards)?;
    check_tensor_counts(&shards)?;
    if shards[0].metadata.architecture.as_deref() != Some("qwen4exp") {
        return Err(BindingError::Metadata("general.architecture"));
    }
    if shards[1].metadata.architecture.as_deref().is_some_and(|value| value != "qwen4exp") {
        return Err(BindingError::Metadata("general.architecture"));
    }
    let topology = topology(&shards[0].metadata)?;
    let tokenizer = gguf::validate_tokenizer_metadata(
        shards[0].metadata.tokenizer.take().ok_or(BindingError::Tokenizer("required_fields"))?,
    )
    .map_err(|_| BindingError::Tokenizer("invalid_metadata"))?;
    validate_tokenizer(&tokenizer)?;
    let roles = validate_role_inventory(&shards)?;
    Ok(ValidatedBindingView { topology, tokenizer, roles })
}

/// Both the index and the metadata of each shard carry the split numbers of a two-shard model.
fn check_split_numbers(shards: &[LogicalShardView<'_>; 2]) -> Result<(), BindingError> {
    for (number, shard) in shards.iter().enumerate() {
        let (expected_no, expected_count) = (number as u64, 2);
        if shard.index.summary.split_no != Some(expected_no) || shard.metadata.split_no != Some(expected_no) {
            return Err(BindingError::Split("split.no"));
        }
        if shard.index.summary.split_count != Some(expected_count) || shard.metadata.split_count != Some(expected_count)
        {
            return Err(BindingError::Split("split.count"));
        }
        if shard.index.summary.split_tensors_count != Some(1224) || shard.metadata.split_tensors_count != Some(1224) {
            return Err(BindingError::Split("split.tensors.count"));
        }
    }
    Ok(())
}

fn check_tensor_counts(shards: &[LogicalShardView<'_>; 2]) -> Result<(), BindingError> {
    for (number, shard) in shards.iter().enumerate() {
        let expected_tensors = if number == 0 { 1223 } else { 1 };
        if shard.index.tensors.len() != expected_tensors {
            return Err(BindingError::Split("indexed_tensor_count"));
        }
    }
    Ok(())
}
