//! Pins the output head's rules: weights refused across bindings before extents, greedy ties take the lowest id, a
//! late strictly greater logit wins, incomplete or non-finite vectors are refused and cleanup errors take precedence.

use super::{
    BindingIdentity, Dimension, Error, FiniteF32, FiniteLogits, LOGIT_BYTES, LogitValues, OutputWeights, Position,
    TokenId, VOCABULARY, combine, decode_logits, greedy, validate_weight_owner,
};

fn finite_values(fill: f32) -> Vec<FiniteF32> {
    vec![FiniteF32::new(fill).expect("finite fixture"); VOCABULARY]
}

fn logits(values: Vec<FiniteF32>) -> FiniteLogits {
    let vocabulary = Dimension::new(VOCABULARY as u64).expect("fixed vocabulary");
    FiniteLogits {
        binding: BindingIdentity::test_identity(),
        token: TokenId::new(7, vocabulary).expect("bounded token"),
        position: Position::new(0, vocabulary).expect("bounded position"),
        values: LogitValues::Full(values.into_boxed_slice()),
    }
}

#[test]
fn output_weights_refuse_cross_binding_before_invalid_extent() {
    let owner = BindingIdentity::test_identity();
    let weights = OutputWeights::test_empty(owner.clone());
    assert_eq!(validate_weight_owner(&weights, &owner), Err(Error::InvalidDimension));
    assert_eq!(validate_weight_owner(&weights, &BindingIdentity::test_identity()), Err(Error::IdentityMismatch));
    assert!(weights.bytes().is_empty());
    assert!(weights.matches(&owner));
}

#[test]
fn greedy_ties_choose_the_lowest_vocabulary_id() {
    let mut values = finite_values(0.0);
    values[3] = FiniteF32::new(9.0).expect("finite max");
    values[VOCABULARY - 1] = FiniteF32::new(9.0).expect("finite tie");
    assert_eq!(greedy(logits(values)).map(TokenId::get), Ok(3));
}

#[test]
fn greedy_selects_a_strictly_greater_late_logit() {
    let mut values = finite_values(0.0);
    values[VOCABULARY - 1] = FiniteF32::new(1.0).expect("finite max");
    assert_eq!(greedy(logits(values)).map(TokenId::get), Ok((VOCABULARY - 1) as u32));
}

#[test]
fn greedy_refuses_an_incomplete_vector() {
    let values = finite_values(0.0);
    let mut incomplete = logits(values);
    if let LogitValues::Full(values) = &mut incomplete.values {
        *values = values[..VOCABULARY - 1].into();
    }
    assert_eq!(greedy(incomplete), Err(Error::InvalidDimension));
}

#[test]
fn decoding_requires_the_full_finite_vocabulary_before_publication() {
    let mut bytes = vec![0; LOGIT_BYTES];
    assert_eq!(decode_logits(&bytes).map(|values| values.len()), Ok(VOCABULARY));

    bytes.truncate(LOGIT_BYTES - 1);
    assert_eq!(decode_logits(&bytes), Err(Error::InvalidDimension));

    bytes.resize(LOGIT_BYTES, 0);
    bytes[(VOCABULARY - 1) * 4..VOCABULARY * 4].copy_from_slice(&f32::INFINITY.to_bits().to_le_bytes());
    assert_eq!(decode_logits(&bytes), Err(Error::NonFinite));
}

#[test]
fn cleanup_failure_takes_precedence_over_a_host_validation_error() {
    assert_eq!(combine::<()>(Err(Error::NonFinite), Err(Error::CudaExecution)), Err(Error::CudaExecution));
    assert_eq!(combine::<()>(Err(Error::NonFinite), Ok(())), Err(Error::NonFinite));
}
