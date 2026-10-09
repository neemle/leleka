#![allow(dead_code)]

use super::contract::{Dimension, Error, Position, Result, Stage, TokenId};
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, EMBEDDING_VALUES, InputBindingError, ModelBinding, PLE_ROW_VALUES, VOCABULARY,
};

#[path = "input_hash.rs"]
mod hash;

pub(super) struct InputReady {
    binding: BindingIdentity,
    token: TokenId,
    position: Position,
    streams: ResidualStreams,
    ple: Box<[f32]>,
    ple_rows: [u64; 16],
}

pub(super) struct ResidualStreams {
    values: Box<[f32]>,
}
impl ResidualStreams {
    fn broadcast(embedding: &[f32]) -> Result<Self> {
        if embedding.len() != EMBEDDING_VALUES {
            return Err(Error::InvalidDimension);
        }
        if embedding.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(4 * EMBEDDING_VALUES)
            .map_err(|_| Error::InputAllocation)?;
        for _ in 0..4 {
            values.extend_from_slice(embedding);
        }
        Ok(Self {
            values: values.into_boxed_slice(),
        })
    }
    pub(super) fn values(&self) -> &[f32] {
        &self.values
    }
}
impl InputReady {
    pub(super) fn binding_identity(&self) -> &BindingIdentity {
        &self.binding
    }
    pub(super) fn token(&self) -> TokenId {
        self.token
    }
    pub(super) fn position(&self) -> Position {
        self.position
    }
    pub(super) fn streams(&self) -> &ResidualStreams {
        &self.streams
    }
    pub(super) fn ple_embedding(&self) -> &[f32] {
        &self.ple
    }
    pub(super) fn ple_rows(&self) -> &[u64; 16] {
        &self.ple_rows
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum InputError {
    Binding(InputBindingError),
    Validation(Error),
}
impl From<InputError> for Error {
    fn from(error: InputError) -> Self {
        match error {
            InputError::Binding(error) => binding_error(error),
            InputError::Validation(error) => error,
        }
    }
}

pub(crate) struct InputStage;
impl InputStage {
    pub(super) fn consume(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        txn: &mut QwenStepTxn,
    ) -> Result<InputReady> {
        Self::prepare(binding, token, pos, txn).map_err(Error::from)
    }
    fn prepare(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        txn: &mut QwenStepTxn,
    ) -> std::result::Result<InputReady, InputError> {
        validate_ids(binding.input_constants(), token, pos).map_err(InputError::Validation)?;
        txn.validate_binding(&binding.identity())
            .map_err(InputError::Validation)?;
        txn.validate_input(token, pos)
            .map_err(InputError::Validation)?;
        let prior = txn.input_predecessors().map_err(InputError::Validation)?;
        let rows = hash::rows(token.get(), prior, binding.input_constants())
            .map_err(InputError::Validation)?;
        let embedding = binding
            .embedding_row(token.get())
            .map_err(InputError::Binding)?;
        let ple = gather_ple(binding, &rows)?;
        let streams = ResidualStreams::broadcast(&embedding).map_err(InputError::Validation)?;
        Ok(InputReady {
            binding: binding.identity(),
            token,
            position: pos,
            streams,
            ple,
            ple_rows: rows,
        })
    }
}
fn validate_ids(
    constants: &crate::model_binding::qwen4exp_input::InputConstants,
    token: TokenId,
    pos: Position,
) -> Result<()> {
    let vocabulary = Dimension::new(u64::from(VOCABULARY))?;
    let context = Dimension::new(u64::from(constants.context_length()))?;
    if token != TokenId::new(u64::from(token.get()), vocabulary)?
        || pos != Position::new(pos.get(), context)?
    {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
fn gather_ple(
    binding: &ModelBinding,
    rows: &[u64; 16],
) -> std::result::Result<Box<[f32]>, InputError> {
    gather_rows(rows, |row| binding.ple_row(row))
}
fn gather_rows(
    rows: &[u64; 16],
    mut read: impl FnMut(u64) -> crate::model_binding::qwen4exp_input::InputResult<Box<[f32]>>,
) -> std::result::Result<Box<[f32]>, InputError> {
    if rows
        .iter()
        .any(|&row| row >= crate::model_binding::qwen4exp_input::PLE_ROWS)
    {
        return Err(InputError::Binding(InputBindingError::Range));
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(EMBEDDING_VALUES)
        .map_err(|_| InputError::Binding(InputBindingError::Allocation))?;
    for &row in rows {
        let decoded = read(row).map_err(InputError::Binding)?;
        if decoded.len() != PLE_ROW_VALUES {
            return Err(InputError::Validation(Error::InvalidDimension));
        }
        if decoded.iter().any(|v| !v.is_finite()) {
            return Err(InputError::Validation(Error::NonFinite));
        }
        output.extend_from_slice(&decoded);
    }
    Ok(output.into_boxed_slice())
}
fn binding_error(error: InputBindingError) -> Error {
    match error {
        InputBindingError::NonFinite => Error::NonFinite,
        InputBindingError::Allocation => Error::InputAllocation,
        InputBindingError::Range => Error::InvalidToken,
        InputBindingError::Geometry | InputBindingError::Metadata => Error::InvalidDimension,
        InputBindingError::Read | InputBindingError::Busy => Error::InputRead,
        InputBindingError::UnsupportedKind => Error::Unsupported(Stage::Binding),
    }
}

#[cfg(test)]
impl InputReady {
    pub(super) fn test_fixture(
        token: TokenId,
        position: Position,
        binding: BindingIdentity,
    ) -> Self {
        Self {
            binding,
            token,
            position,
            streams: ResidualStreams {
                values: vec![0.0; 4 * EMBEDDING_VALUES].into_boxed_slice(),
            },
            ple: vec![0.0; EMBEDDING_VALUES].into_boxed_slice(),
            ple_rows: [0; 16],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_binding::qwen4exp_input::{InputConstants, PLE_ROWS};
    #[test]
    fn head_major_gather_keeps_all_sixteen_read_ranges_in_order() {
        let rows = std::array::from_fn(|head| 1000 + 7 * head as u64);
        let mut calls = Vec::new();
        let actual = gather_rows(&rows, |row| {
            calls.push(row);
            Ok(vec![calls.len() as f32; PLE_ROW_VALUES].into_boxed_slice())
        })
        .unwrap();
        assert_eq!(calls, rows);
        for (head, chunk) in actual.as_chunks::<PLE_ROW_VALUES>().0.iter().enumerate() {
            assert_eq!(*chunk, [head as f32 + 1.0; PLE_ROW_VALUES]);
        }
    }
    #[test]
    fn gather_refuses_bounds_before_read_and_drops_failed_partial_results() {
        let mut calls = 0;
        let mut rows = [0; 16];
        rows[15] = PLE_ROWS;
        assert_eq!(
            gather_rows(&rows, |_| {
                calls += 1;
                Ok(vec![0.0; 160].into_boxed_slice())
            }),
            Err(InputError::Binding(InputBindingError::Range))
        );
        assert_eq!(calls, 0);
        rows[15] = 0;
        assert_eq!(
            gather_rows(&rows, |_| {
                calls += 1;
                if calls == 7 {
                    Err(InputBindingError::Read)
                } else {
                    Ok(vec![0.0; 160].into_boxed_slice())
                }
            }),
            Err(InputError::Binding(InputBindingError::Read))
        );
        assert_eq!(calls, 7);
    }
    #[test]
    fn gather_refuses_bad_shape_and_nonfinite_rows_before_publication() {
        for (values, expected) in [
            (vec![0.0; 159], Error::InvalidDimension),
            (vec![f32::NAN; 160], Error::NonFinite),
        ] {
            assert_eq!(
                gather_rows(&[0; 16], |_| Ok(values.clone().into_boxed_slice())),
                Err(InputError::Validation(expected))
            );
        }
        assert_eq!(binding_error(InputBindingError::Read), Error::InputRead);
        assert_eq!(
            binding_error(InputBindingError::Allocation),
            Error::InputAllocation
        );
    }
    #[test]
    fn validated_ids_cannot_substitute_another_vocabulary_or_context() {
        let constants = InputConstants::test_fixture();
        let vocabulary = Dimension::new(248320).unwrap();
        let context = Dimension::new(262144).unwrap();
        let token = TokenId::new(0, vocabulary).unwrap();
        let pos = Position::new(0, context).unwrap();
        assert_eq!(validate_ids(&constants, token, pos), Ok(()));
        let alien_token = TokenId::new(0, Dimension::new(99).unwrap()).unwrap();
        assert_eq!(
            validate_ids(&constants, alien_token, pos),
            Err(Error::IdentityMismatch)
        );
        let alien_pos = Position::new(0, Dimension::new(99).unwrap()).unwrap();
        assert_eq!(
            validate_ids(&constants, token, alien_pos),
            Err(Error::IdentityMismatch)
        );
    }
    #[test]
    fn broadcast_is_exact_and_has_no_partial_acceptance_for_invalid_embedding() {
        let embedding: Vec<_> = (0..2560).map(|n| n as f32 * 0.25).collect();
        let streams = ResidualStreams::broadcast(&embedding).unwrap();
        for stream in streams.values().as_chunks::<2560>().0 {
            assert_eq!(stream.as_slice(), embedding);
        }
        assert!(ResidualStreams::broadcast(&[0.0; 2559]).is_err());
        assert!(ResidualStreams::broadcast(&[f32::INFINITY; 2560]).is_err());
    }
}
