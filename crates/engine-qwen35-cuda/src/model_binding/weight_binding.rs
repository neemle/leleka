#![allow(dead_code)]

use leleka_cuda_driver::ServingContext;
use leleka_model_format::qwen4exp::{GlobalRole, LayerRole, Qwen4ExpArtifact, ResolvedTensor, TensorRole};
use std::{cell::RefCell, fmt, rc::Rc};

mod decode;

mod served_artifact;
mod part_rows;
pub(crate) use served_artifact::ServedArtifact;

mod gr;
pub(crate) use gr::{GrRole, GrWeights};

mod output;
pub(crate) use output::{OutputBindingError, OutputWeights};

mod gdn;
pub(crate) use gdn::{GdnMatrixKind, GdnMatrixRole, GdnWeights};

mod ple;
pub(crate) use ple::{PleMatrixRole, PleWeights};

mod mtp;
pub(crate) use mtp::{MtpKind, MtpRole, MtpWeights, pinned_dense_bytes, rt_dense_name, rt_dense_roles, rt_dense_shape};

mod ple_reader;
pub(crate) use ple_reader::PlePending;

mod moe_route;
pub(crate) use moe_route::MoeRouteWeights;

mod moe_expert;
mod qsa;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) use moe_expert::MoeRoutedSourceScope;
pub(crate) use moe_expert::{
    MoeExpertBlock, MoeExpertSelection, MoeExpertWeights, MoeMatrixKind, MoeMatrixRole, MoeRows, MoeWeightDescriptor,
    RoutedShape,
};
pub(crate) use qsa::{QsaMatrixKind, QsaMatrixRole, QsaWeights};

pub(crate) const EMBEDDING_VALUES: usize = 2560;
pub(crate) const PLE_ROW_VALUES: usize = 160;
pub(crate) const VOCABULARY: u32 = 248_320;
pub(crate) const PLE_ROWS: u64 = 320_001_536;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BindingError {
    Unsupported,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum InputBindingError {
    Geometry,
    UnsupportedKind,
    Range,
    Metadata,
    Read,
    Busy,
    Allocation,
    NonFinite,
}
pub(crate) type InputResult<T> = Result<T, InputBindingError>;

/// The kind, shape and byte length of a tensor: what the artifact publishes, or what a matrix must have.
#[derive(Clone, Copy)]
pub(crate) struct TensorSignature<'a> {
    pub(crate) kind: u32,
    pub(crate) shape: &'a [u64],
    pub(crate) bytes: u64,
}
impl<'a> TensorSignature<'a> {
    /// What the artifact publishes for `tensor`.
    pub(crate) fn of(tensor: &'a ResolvedTensor) -> Self {
        Self { kind: tensor.kind(), shape: tensor.dimensions(), bytes: tensor.byte_length() }
    }
}

/// What one binding stamps on everything built from it: the serving context in cells, fixed when the model is bound.
pub(crate) struct BindingSeal {
    serving_cells: u64,
    dims: leleka_cuda_driver::Dims,
}

/// The identity of one model binding: two identities match only when they are clones of the same one.
#[derive(Clone)]
pub(crate) struct BindingIdentity(Rc<BindingSeal>);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BoundLayerKind {
    Gdn,
    Qsa,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct BoundLayer {
    index: u32,
    kind: BoundLayerKind,
}

pub(crate) struct InputConstants {
    offsets: [u64; 16],
    vocabularies: [u64; 16],
    multipliers: [u64; 3],
    eos: u32,
    context_length: u32,
    /// The serving context in cells (the bound of every `Position`), fixed when the model is bound.
    serving_cells: u32,
    /// Rows of the n-gram table the file holds.
    ple_rows: u64,
}

pub(crate) struct ModelBinding {
    artifact: RefCell<Qwen4ExpArtifact>,
    constants: InputConstants,
    embedding_kind: u32,
    embedding_bytes: usize,
    identity: BindingIdentity,
    /// The serving context (cells, RoPE) the model is bound under: the one the composition root made.
    serving: ServingContext,
    /// The operator settings the composition root captured: what every read of the engine's switches goes through.
    settings: std::sync::Arc<crate::settings::Settings>,
    layers: Box<[BoundLayer]>,
    expert_count: u32,
    expert_used_count: u32,
    kar_ple: Option<super::kar_ple_source::KarPleBinding>,
    kar_experts: Option<super::kar_expert_source::KarExpertSource>,
    mtp: Option<MtpWeights>,
    /// Lazily opened batched PLE reader; `None` inside means synchronous reads.
    ple_reader: std::cell::OnceCell<Option<leleka_model_format::ple_reader::PleReader>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn constants_reject_invalid_ranges_and_wrapped_extents() {
        let mut constants = InputConstants::test_fixture();
        assert_eq!(constants.validate(), Ok(()));
        constants.offsets[15] = u64::MAX;
        assert_eq!(constants.validate(), Err(InputBindingError::Metadata));
        constants = InputConstants::test_fixture();
        constants.vocabularies[0] = 0;
        assert_eq!(constants.validate(), Err(InputBindingError::Metadata));
        constants = InputConstants::test_fixture();
        constants.eos = 248046;
        assert_eq!(constants.validate(), Err(InputBindingError::Metadata));
    }
    #[test]
    fn exact_model_identity_is_retained_and_not_reconstructible_from_value() {
        let dims = leleka_cuda_driver::FLASH_NEXT.geometry.dims();
        let first = BindingIdentity::new(262_144, dims);
        let second = BindingIdentity::new(262_144, dims);
        assert!(first.matches(&first.clone()));
        assert!(!first.matches(&second));
    }
}

mod resident_expert_source;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod original_file_expert_source;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod native_output;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use native_output::NativeOutputRole;

mod binding_identity;
mod model_binding;
mod validate_ple_descriptor;
#[cfg(test)]
mod qwen4_real_shards_tests;
use validate_ple_descriptor::bind_layers;
use validate_ple_descriptor::validate_ple_descriptor;
