//! `TargetStepProduct` of a committed prefill chunk (only the checked joint publisher supplies its final source) and
//! the `chunk_diagnostic` tracer, which prints the stage, layer and rows of a failure in test builds only.

use super::{Result, TargetStepProduct};

impl TargetStepProduct {
    // Only the already checked joint chunk publisher supplies this owned
    // actual final source. Intermediate rows never have predicted IDs.
    pub(in crate::qwen_forward) fn from_chunk_commit(
        commit: super::super::super::session::chunk::ChunkCommit,
    ) -> Option<Self> {
        let (binding, token, position, output, streams, origin) = commit.into_parts();
        output.map(|predicted| Self { binding, token, position, predicted, streams, origin })
    }
}

pub(super) fn chunk_diagnostic<T>(
    _stage: &'static str,
    _layer: Option<u32>,
    _first: usize,
    _rows: usize,
    result: Result<T>,
) -> Result<T> {
    #[cfg(test)]
    {
        result.inspect_err(|_error| {
            eprintln!("PUBLIC target stage={_stage} layer={_layer:?} first={_first} rows={_rows} error={_error:?}");
        })
    }
    #[cfg(not(test))]
    result
}
