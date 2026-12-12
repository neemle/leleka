//! Accessors of the input step: `ResidualStreams` (one embedding broadcast to the four residual streams, checked for
//! shape and finiteness) and the read-only view of `InputReady` (binding, token, position, streams, PLE rows).

use super::{
    BindingIdentity, Error, InputError, InputReady, Position, ResidualStreams, Result, StagedInput, TokenId,
    binding_error,
};

impl ResidualStreams {
    /// The embedding of one token copied to the four residual streams; `width` is the model's hidden width.
    pub(super) fn broadcast(embedding: &[f32], width: usize) -> Result<Self> {
        if embedding.len() != width {
            return Err(Error::InvalidDimension);
        }
        if embedding.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let mut values = Vec::new();
        values.try_reserve_exact(4 * width).map_err(|_| Error::InputAllocation)?;
        for _ in 0..4 {
            values.extend_from_slice(embedding);
        }
        Ok(Self { values: values.into_boxed_slice() })
    }
    pub(in super::super) fn values(&self) -> &[f32] {
        &self.values
    }
}
impl InputReady {
    pub(in super::super) fn binding_identity(&self) -> &BindingIdentity {
        &self.binding
    }
    pub(in super::super) fn token(&self) -> TokenId {
        self.token
    }
    pub(in super::super) fn position(&self) -> Position {
        self.position
    }
    pub(in super::super) fn streams(&self) -> &ResidualStreams {
        &self.streams
    }
    pub(in super::super) fn ple_embedding(&self) -> &[f32] {
        &self.ple
    }
    pub(in super::super) fn ple_rows(&self) -> &[u64; 16] {
        &self.ple_rows
    }
    pub(in super::super) fn is_deferred(&self) -> bool {
        self.deferred
    }
}
impl StagedInput {
    pub(in super::super) fn embedding_rows(&self) -> &[u8] {
        &self.embedding_bytes
    }
    pub(in super::super) fn embedding_index(&self) -> &[u32] {
        &self.index
    }
    pub(in super::super) fn ple_rows(&self) -> &[[u64; 16]] {
        &self.rows
    }
    pub(in super::super) fn len(&self) -> usize {
        self.rows.len()
    }
}
impl From<InputError> for Error {
    fn from(error: InputError) -> Self {
        match error {
            InputError::Binding(error) => binding_error(error),
            InputError::Validation(error) => error,
        }
    }
}
