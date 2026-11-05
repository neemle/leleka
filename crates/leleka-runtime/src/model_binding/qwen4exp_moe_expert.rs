//! Selected packed MoE rows from the original verified artifact owners.
use super::{
    BindingIdentity, InputBindingError as E, InputResult, LayerRole, ModelBinding, TensorRole,
};

#[path = "qwen4exp_moe_encoded_finite.rs"]
mod encoded_finite;

const N: usize = 2560;
const FF: usize = 640;
const EXPERTS: usize = 512;
const SELECTED: usize = 10;
const TILE: usize = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MoeMatrixRole {
    Gate,
    Up,
    Down,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MoeExpertSelection {
    Routed { slot: usize },
    Shared,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MoeMatrixKind {
    Iq3Xxs,
    Iq3S,
    Iq2S,
    RoutedIq4Xs,
    RoutedIq4Nl,
    Q2_0,
    Q4K,
    Q5K,
    Q6K,
    DenseIq4Xs,
    Q8_0,
    DenseIq4Nl,
}
#[derive(Clone, Copy)]
struct Matrix {
    role: TensorRole,
    kind: MoeMatrixKind,
    raw_kind: u32,
    columns: usize,
    rows: usize,
    row_bytes: usize,
}
pub(crate) struct MoeExpertWeights {
    binding: BindingIdentity,
    layer: u32,
    selected: [u32; SELECTED],
    routed: [Matrix; 3],
    shared: [Matrix; 3],
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct MoeWeightDescriptor {
    pub(crate) layer: u32,
    pub(crate) expert: Option<u32>,
    pub(crate) role: u8,
    pub(crate) raw_kind: u32,
    pub(crate) columns: usize,
    pub(crate) rows: usize,
    pub(crate) bytes: usize,
}
pub(crate) struct MoeExpertBlock {
    kind: MoeMatrixKind,
    columns: usize,
    rows: usize,
    bytes: Box<[u8]>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selected_ids_and_last_row_ranges_are_bounded() {
        let mut ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 511];
        assert_eq!(validate_selected(&ids), Ok(()));
        ids[9] = 8;
        assert_eq!(validate_selected(&ids), Err(E::Range));
        ids[9] = 512;
        assert_eq!(validate_selected(&ids), Err(E::Range));
        assert_eq!(validate_range(576, 64, FF), Ok(()));
        assert_eq!(validate_range(2496, 64, N), Ok(()));
        for (first, count) in [(640, 1), (0, 0), (0, 65), (usize::MAX, 1)] {
            assert_eq!(validate_range(first, count, FF), Err(E::Range));
        }
    }
    #[test]
    fn expert_roles_cannot_reinterpret_rank_format_or_packed_extent() {
        assert_eq!(
            descriptor(21, &[2560, 640, 512], 360448000, true, false),
            Ok((MoeMatrixKind::Iq3S, 1100))
        );
        assert_eq!(
            descriptor(20, &[640, 2560, 512], 471859200, true, true),
            Ok((MoeMatrixKind::RoutedIq4Nl, 360))
        );
        assert_eq!(
            descriptor(42, &[640, 2560, 512], 235929600, true, true),
            Ok((MoeMatrixKind::Q2_0, 180))
        );
        assert_eq!(
            descriptor(13, &[2560, 640], 1126400, false, false),
            Ok((MoeMatrixKind::Q5K, 1760))
        );
        assert_eq!(
            descriptor(8, &[640, 2560], 1740800, false, true),
            Ok((MoeMatrixKind::Q8_0, 680))
        );
        for (raw, dims, bytes) in [
            (21, &[640, 2560, 512][..], 360448000),
            (21, &[2560, 640][..], 360448000),
            (21, &[2560, 640, 512][..], 360447999),
        ] {
            assert_eq!(descriptor(raw, dims, bytes, true, false), Err(E::Geometry));
        }
        assert_eq!(matrix_kind(21, false, false), Err(E::UnsupportedKind));
        assert_eq!(matrix_kind(14, true, false), Err(E::UnsupportedKind));
        assert_eq!(matrix_kind(23, true, true), Err(E::UnsupportedKind));
    }
}

#[cfg(test)]
mod owned_payload_handoff {
    use super::{MoeExpertBlock, MoeMatrixKind};

    #[test]
    fn consumed_encoded_block_retains_allocation_and_whole_payload() {
        // Ownership-only synthetic bytes; not a model/finite/descriptor proof.
        // Multiple rows and every byte value exercise the entire moved span.
        let expected: Vec<u8> = (0..62_720)
            .map(|index| ((index * 37 + index / 256) % 256) as u8)
            .collect();
        let source = expected.clone().into_boxed_slice();
        let pointer = source.as_ptr();
        let block = MoeExpertBlock {
            kind: MoeMatrixKind::Iq3Xxs,
            columns: 2560,
            rows: 64,
            bytes: source,
        };
        assert_eq!(block.kind(), MoeMatrixKind::Iq3Xxs);
        assert_eq!(block.columns(), 2560);
        assert_eq!(block.rows(), 64);
        assert_eq!(block.bytes(), expected.as_slice());
        let payload = block.into_bytes();
        assert_eq!(payload.as_ptr(), pointer);
        assert_eq!(payload.len(), expected.len());
        assert_eq!(&*payload, expected.as_slice());
        // Only the moved owner remains; ordinary Drop releases it once.
        drop(payload);
    }
}

/// Stage1 source/binding-only group loan. Runtime current-row/Context/epoch
/// authority remains in the real qwen_forward caller; this is never its witness.
/// The actual artifact RefMut remains borrowed by the outer callback throughout.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) struct MoeRoutedSourceScope<'source, 'group> {
    binding: &'group ModelBinding,
    members: &'group [(&'group MoeExpertWeights, usize)],
    expert: u32,
    layer: u32,
    source: Option<leleka_model_format::qwen4exp::RoutedMoeSourceScope<'source>>,
    finished: bool,
}

#[path = "qwen4exp_moe_expert/impl_moeexpertweights.rs"]
mod impl_moeexpertweights;
#[allow(unused_imports)]
use impl_moeexpertweights::index;
#[allow(unused_imports)]
use impl_moeexpertweights::matrix_kind;
#[allow(unused_imports)]
use impl_moeexpertweights::descriptor;
#[allow(unused_imports)]
use impl_moeexpertweights::validate_selected;
#[allow(unused_imports)]
use impl_moeexpertweights::validate_range;
#[path = "qwen4exp_moe_expert/impl_modelbinding.rs"]
mod impl_modelbinding;
#[path = "qwen4exp_moe_expert/routed_source_descriptor_fn.rs"]
mod routed_source_descriptor_fn;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
use routed_source_descriptor_fn::routed_source_descriptor;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
use routed_source_descriptor_fn::routed_source_role;
#[path = "qwen4exp_moe_expert/impl_moeroutedsourcescope.rs"]
mod impl_moeroutedsourcescope;
