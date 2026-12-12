//! Reading rows of a tensor that holds several matrices (the Qwen4 file fuses qkv with the gate, beta with alpha and
//! the hc down with its inject rows). The artifact streams more than 64 rows only as one whole matrix, so a part of a
//! fused tensor is read in runs of at most 64 rows and a whole tensor in one call.

use super::Qwen4ExpArtifact;
use leleka_model_format::qwen4exp::{BindingError, TensorRole};

/// The most rows the artifact streams of a tensor that is not read whole.
const RUN_ROWS: usize = 64;

/// Stream the rows `[first, first + count)` of the tensor `role`, which has `tensor_rows` rows, to `consume`.
pub(super) fn stream_part_rows(
    artifact: &mut Qwen4ExpArtifact,
    role: TensorRole,
    (first, count): (usize, usize),
    tensor_rows: usize,
    mut consume: impl FnMut(&[u8]) -> std::io::Result<()>,
) -> Result<(), BindingError> {
    if first == 0 && count == tensor_rows {
        return artifact.stream_rows(role, 0, count as u64, consume);
    }
    let end = first + count;
    let mut at = first;
    while at < end {
        let run = RUN_ROWS.min(end - at);
        artifact.stream_rows(role, at as u64, run as u64, &mut consume)?;
        at += run;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::RUN_ROWS;

    #[test]
    fn a_run_is_what_the_artifact_streams_of_a_part() {
        assert_eq!(RUN_ROWS, 64);
    }
}
