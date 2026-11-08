#![allow(dead_code)]

use leleka_model_format::qwen4exp::{GlobalRole, LayerRole, Qwen4ExpArtifact, ResolvedTensor, TensorRole};
use std::{cell::RefCell, fmt, rc::Rc};

#[path = "qwen4exp_input_decode.rs"]
mod decode;

#[path = "qwen4exp_gr.rs"]
mod gr;
pub(crate) use gr::{GrRole, GrWeights};

#[path = "qwen4exp_output.rs"]
mod output;
pub(crate) use output::{OutputBindingError, OutputWeights};

#[path = "qwen4exp_gdn.rs"]
mod gdn;
pub(crate) use gdn::{GdnMatrixKind, GdnMatrixRole, GdnWeights};

#[path = "qwen4exp_ple.rs"]
mod ple;
pub(crate) use ple::{PleMatrixRole, PleWeights};

#[path = "qwen4exp_mtp.rs"]
mod mtp;
pub(crate) use mtp::{MtpKind, MtpRole, MtpWeights, pinned_dense_bytes, rt_dense_name, rt_dense_roles, rt_dense_shape};

#[path = "qwen4exp_ple_reader.rs"]
mod ple_reader;
pub(crate) use ple_reader::PlePending;

#[path = "qwen4exp_moe_route.rs"]
mod moe_route;
pub(crate) use moe_route::MoeRouteWeights;

#[path = "qwen4exp_moe_expert.rs"]
mod moe_expert;
#[path = "qwen4exp_qsa.rs"]
mod qsa;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) use moe_expert::MoeRoutedSourceScope;
pub(crate) use moe_expert::{
    MoeExpertBlock, MoeExpertSelection, MoeExpertWeights, MoeMatrixKind, MoeMatrixRole, MoeRows, MoeWeightDescriptor,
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

#[derive(Clone)]
pub(crate) struct BindingIdentity(Rc<()>);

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
}

pub(crate) struct ModelBinding {
    artifact: RefCell<Qwen4ExpArtifact>,
    constants: InputConstants,
    embedding_kind: u32,
    embedding_bytes: usize,
    identity: BindingIdentity,
    layers: Box<[BoundLayer]>,
    expert_count: u32,
    expert_used_count: u32,
    kar_ple: Option<super::qwen4exp_kar_ple::KarPleBinding>,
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
        let first = BindingIdentity(Rc::new(()));
        let second = BindingIdentity(Rc::new(()));
        assert!(first.matches(&first.clone()));
        assert!(!first.matches(&second));
    }
}

#[path = "qwen4exp_resident_expert_source.rs"]
mod resident_expert_source;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "qwen4exp_original_file_source.rs"]
mod original_file_expert_source;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[path = "qwen4exp_native_head.rs"]
mod native_output;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use native_output::NativeOutputRole;

mod impl_fmt_display_for;
mod impl_modelbinding;
#[allow(unused_imports)]
use impl_modelbinding::bind_expert_counts;
mod validate_ple_descriptor_fn;
#[allow(unused_imports)]
use validate_ple_descriptor_fn::bind_layer;
#[allow(unused_imports)]
use validate_ple_descriptor_fn::bind_layers;
#[allow(unused_imports)]
use validate_ple_descriptor_fn::validate_ple_descriptor;
