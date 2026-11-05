#![allow(dead_code)]

use super::contract::{Dimension, Error, Position, Result, Stage, TokenId};
use super::dense_weight_cache::{DenseWeightCache, PleResident};
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, EMBEDDING_VALUES, InputBindingError, ModelBinding, PLE_ROW_VALUES, VOCABULARY,
};

#[path = "input_hash.rs"]
mod hash;
use super::kar_ple_cache as kar_cache;

pub(super) struct InputReady {
    binding: BindingIdentity,
    token: TokenId,
    position: Position,
    streams: ResidualStreams,
    ple: Box<[f32]>,
    ple_rows: [u64; 16],
    /// The batched prefill stages the row values on the device (`StagedInput`): `streams` and `ple` are empty, and
    /// only the Original prompt path (`PromptDeviceRows::initialize`) may consume such an input.
    deferred: bool,
}

pub(super) struct ResidualStreams {
    values: Box<[f32]>,
}

/// The chunk-wide form of the prompt inputs that `consume_kar_deferred` collects: each distinct token's embedding
/// row once (little-endian f32 bytes), the per-row index into them and the sixteen PLE rows of every position.
/// The device broadcasts the embeddings to the four residual streams and decodes the PLE rows itself.
#[derive(Default)]
pub(super) struct StagedInput {
    unique: std::collections::HashMap<u32, u32>,
    embedding_bytes: Vec<u8>,
    index: Vec<u32>,
    rows: Vec<[u64; 16]>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum InputError {
    Binding(InputBindingError),
    Validation(Error),
}

pub(crate) struct InputStage;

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
        let context = crate::qwen_forward::contract::position_dimension();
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

// Floating PLE remains separate from token/hash preparation and runs only at
// layer one, before its GR read. Session owns the eventual atomic publication.
use super::contract::{LayerId, TokenLayer};
use super::gr::InjectedResidual;
use crate::model_binding::qwen4exp_input::{GrRole, PleMatrixRole, PleWeights};
use leleka_cuda_driver::{Bf16ProjectionShape, Context, DeviceBuffer, Error as DriverError};
use std::rc::Rc;
#[path = "ple_transport.rs"]
mod ple_transport;
const PLE_HC: usize = 10240;
const PLE_HISTORY: usize = 9 * PLE_HC;
// Conservative simultaneous charge includes both histories, all disjoint
// vectors, norms, convolution, the legacy bounded matrix block and the larger
// cached Key output. Resident weights are already charged to the Context.
const PLE_DEVICE_PEAK: usize =
    2 * PLE_HISTORY * 4 + 12 * PLE_HC * 4 + 64 * 2560 * 2 + 2560 * 4 + PLE_HC * 4 + 4 * PLE_HC * 2;

#[derive(Clone)]
pub(super) struct PleOwner(Rc<()>);
struct PleState {
    binding: BindingIdentity,
    owner: PleOwner,
    next_position: u64,
    history: Box<[f32]>,
}
#[derive(Clone)]
pub(super) struct PlePrior(Rc<PleState>);
pub(super) struct PlePending {
    prior: PlePrior,
    next: PlePrior,
    identity: TokenLayer,
}
pub(super) struct PleReady {
    binding: BindingIdentity,
    identity: TokenLayer,
    streams: Box<[f32]>,
    pending: Option<PlePending>,
}
/// Actual immutable sources prepared from a genuine layer-one transaction.
/// Construction validates the original layer-zero residual and KAR embedding;
/// copying these bounded inputs does not grant history or completion evidence.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) struct PleMicroInput {
    binding: BindingIdentity,
    identity: TokenLayer,
    embedding: Box<[f32]>,
    streams: Box<[f32]>,
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) struct PleMicroBatchReady<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    prior: PlePrior,
    sources: Vec<PleMicroInput>,
    rows: Vec<Option<leleka_cuda_driver::PleBatchRow>>,
    next: usize,
}
struct PleCandidate {
    streams: Box<[f32]>,
    history: Box<[f32]>,
}
#[cfg(test)]
mod ple_tests {
    use super::*;
    #[test]
    fn ple_prior_rejects_alien_reset_identity_and_pending_cannot_publish_failure() {
        let binding = BindingIdentity::test_identity();
        let owner = PleOwner::new();
        let prior = PlePrior::zero(binding.clone(), &owner).unwrap();
        let position = Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap();
        assert_eq!(prior.validate(&binding, &owner, position), Ok(()));
        assert_eq!(
            prior.validate(&binding, &PleOwner::new(), position),
            Err(Error::IdentityMismatch)
        );
        let token = TokenId::new(0, Dimension::new(248320).unwrap()).unwrap();
        let layer = LayerId::new(1, Dimension::new(48).unwrap()).unwrap();
        let identity = TokenLayer::new(token, position, layer);
        let mut bad = ple_zeros(PLE_HISTORY).unwrap();
        bad[7] = f32::NAN;
        assert!(matches!(
            PlePending::new(&prior, identity, bad),
            Err(Error::NonFinite)
        ));
        assert_eq!(prior.next_position(), 0);
        assert!(prior.0.history.iter().all(|v| v.to_bits() == 0));
        let pending = PlePending::test_next(&prior, &identity).unwrap();
        assert_eq!(pending.validate(&prior, identity), Ok(()));
        let alien = PlePrior::zero(binding, &owner).unwrap();
        assert_eq!(
            pending.validate(&alien, identity),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(pending.into_prior().next_position(), 1);
        assert_eq!(prior.next_position(), 0);
    }
    #[test]
    fn ple_finite_shape_preflight_rejects_before_any_candidate() {
        assert_eq!(ple_values(&[0.0; 4], 4), Ok(()));
        assert_eq!(ple_values(&[0.0; 3], 4), Err(Error::InvalidDimension));
        assert_eq!(ple_values(&[f32::INFINITY; 4], 4), Err(Error::NonFinite));
        const { assert!(PLE_DEVICE_PEAK < 2 * 1024 * 1024) };
    }
}

mod impl_residualstreams;
mod impl_inputstage;
#[allow(unused_imports)]
use impl_inputstage::trace_ple;
#[allow(unused_imports)]
use impl_inputstage::validate_ids;
#[allow(unused_imports)]
use impl_inputstage::gather_ple;
mod gather_rows_fn;
#[allow(unused_imports)]
use gather_rows_fn::gather_rows;
#[allow(unused_imports)]
pub(super) use gather_rows_fn::binding_error;
mod impl_inputstage_2;
#[allow(unused_imports)]
use impl_inputstage_2::ple_cuda_cached;
mod ple_cuda_fn;
#[allow(unused_imports)]
use ple_cuda_fn::ple_cuda;
#[allow(unused_imports)]
use ple_cuda_fn::ple_project;
#[allow(unused_imports)]
use ple_cuda_fn::ple_budget;
#[allow(unused_imports)]
use ple_cuda_fn::ple_values;
#[allow(unused_imports)]
use ple_cuda_fn::ple_zeros;
#[allow(unused_imports)]
use ple_cuda_fn::ple_upload;
mod ple_upload_f32_fn;
#[allow(unused_imports)]
use ple_upload_f32_fn::ple_upload_f32;
#[allow(unused_imports)]
use ple_upload_f32_fn::ple_upload_u16;
#[allow(unused_imports)]
use ple_upload_f32_fn::ple_download;
#[allow(unused_imports)]
use ple_upload_f32_fn::ple_driver_error;
