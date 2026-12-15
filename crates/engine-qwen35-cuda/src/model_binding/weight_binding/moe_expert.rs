//! Selected packed MoE rows from the original verified artifact owners.
use super::{BindingIdentity, InputBindingError as E, InputResult, LayerRole, ModelBinding, TensorRole};

mod encoded_finite;

mod routed_shape;
pub(crate) use routed_shape::RoutedShape;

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
    Iq2Xxs,
    Iq2Xs,
    Iq1M,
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
    /// Trellis experts of weight files, each row its code blocks and then their scales.
    TrellisRows,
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
    selected: Box<[u32]>,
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
/// The rows `[first, first + count)` of a matrix.
#[derive(Clone, Copy)]
pub(crate) struct MoeRows {
    pub(crate) first: usize,
    pub(crate) count: usize,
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
    use leleka_cuda_driver::{FLASH_NEXT, QWEN4_35B};

    fn flash() -> RoutedShape {
        RoutedShape::of(FLASH_NEXT.geometry.dims())
    }
    fn qwen4() -> RoutedShape {
        RoutedShape::of(QWEN4_35B.geometry.dims())
    }
    #[test]
    fn selected_ids_and_last_row_ranges_are_bounded() {
        let mut ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 511];
        assert_eq!(validate_selected(flash(), &ids), Ok(()));
        ids[9] = 8;
        assert_eq!(validate_selected(flash(), &ids), Err(E::Range));
        ids[9] = 512;
        assert_eq!(validate_selected(flash(), &ids), Err(E::Range));
        assert_eq!(validate_selected(flash(), &ids[..9]), Err(E::Range));
        assert_eq!(validate_range(flash(), 576, 64, 640), Ok(()));
        assert_eq!(validate_range(flash(), 2496, 64, 2560), Ok(()));
        for (first, count) in [(640, 1), (0, 0), (0, 65), (usize::MAX, 1)] {
            assert_eq!(validate_range(flash(), first, count, 640), Err(E::Range));
        }
    }
    #[test]
    fn qwen4_selects_eight_of_256_and_its_rows_end_at_512_and_2048() {
        let ids = [0, 1, 2, 3, 4, 5, 6, 255];
        assert_eq!(validate_selected(qwen4(), &ids), Ok(()));
        assert_eq!(validate_selected(qwen4(), &[0, 1, 2, 3, 4, 5, 6, 256]), Err(E::Range));
        assert_eq!(validate_selected(qwen4(), &[0, 1, 2, 3, 4, 5, 6, 6]), Err(E::Range));
        assert_eq!(validate_selected(qwen4(), &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), Err(E::Range));
        assert_eq!(validate_range(qwen4(), 448, 64, 512), Ok(()));
        assert_eq!(validate_range(qwen4(), 1984, 64, 2048), Ok(()));
        assert_eq!(validate_range(qwen4(), 512, 1, 512), Err(E::Range));
        assert_eq!(validate_range(qwen4(), 0, 640, 640), Err(E::Range));
    }
    #[test]
    fn qwen4_expert_roles_admit_the_published_kinds_and_extents() {
        // (gate/up raw kind, row bytes of 2048 values), per published layer type.
        for (raw, kind, row_bytes) in [
            (16, MoeMatrixKind::Iq2Xxs, 528),
            (17, MoeMatrixKind::Iq2Xs, 592),
            (29, MoeMatrixKind::Iq1M, 448),
            (18, MoeMatrixKind::Iq3Xxs, 784),
            (21, MoeMatrixKind::Iq3S, 880),
            (22, MoeMatrixKind::Iq2S, 656),
        ] {
            let bytes = (row_bytes * 512 * 256) as u64;
            assert_eq!(descriptor(qwen4(), (raw, &[2048, 512, 256], bytes), (true, false)), Ok((kind, row_bytes)));
        }
        // Down rows are 512 values wide: IQ3_S 2 blocks of 110 bytes, IQ2_S 2 of 82, IQ3_XXS 2 of 98.
        for (raw, kind, row_bytes) in
            [(21, MoeMatrixKind::Iq3S, 220), (22, MoeMatrixKind::Iq2S, 164), (18, MoeMatrixKind::Iq3Xxs, 196)]
        {
            let bytes = (row_bytes * 2048 * 256) as u64;
            assert_eq!(descriptor(qwen4(), (raw, &[512, 2048, 256], bytes), (true, true)), Ok((kind, row_bytes)));
        }
        assert_eq!(descriptor(qwen4(), (21, &[2560, 640, 256], 880 * 640 * 256), (true, false)), Err(E::Geometry));
        assert_eq!(descriptor(qwen4(), (21, &[2048, 512, 512], 880 * 512 * 512), (true, false)), Err(E::Geometry));
    }
    #[test]
    fn expert_roles_cannot_reinterpret_rank_format_or_packed_extent() {
        let flash = flash();
        let iq3_s = descriptor(flash, (21, &[2560, 640, 512], 360448000), (true, false));
        assert_eq!(iq3_s, Ok((MoeMatrixKind::Iq3S, 1100)));
        assert_eq!(
            descriptor(flash, (20, &[640, 2560, 512], 471859200), (true, true)),
            Ok((MoeMatrixKind::RoutedIq4Nl, 360))
        );
        assert_eq!(descriptor(flash, (42, &[640, 2560, 512], 235929600), (true, true)), Ok((MoeMatrixKind::Q2_0, 180)));
        assert_eq!(descriptor(flash, (13, &[2560, 640], 1126400), (false, false)), Ok((MoeMatrixKind::Q5K, 1760)));
        assert_eq!(descriptor(flash, (8, &[640, 2560], 1740800), (false, true)), Ok((MoeMatrixKind::Q8_0, 680)));
        for (raw, dims, bytes) in [
            (21, &[640, 2560, 512][..], 360448000),
            (21, &[2560, 640][..], 360448000),
            (21, &[2560, 640, 512][..], 360447999),
        ] {
            assert_eq!(descriptor(flash, (raw, dims, bytes), (true, false)), Err(E::Geometry));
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
        let expected: Vec<u8> = (0..62_720).map(|index| ((index * 37 + index / 256) % 256) as u8).collect();
        let source = expected.clone().into_boxed_slice();
        let pointer = source.as_ptr();
        let block = MoeExpertBlock { kind: MoeMatrixKind::Iq3Xxs, columns: 2560, rows: 64, bytes: source };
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

mod moe_expert_weights;
use moe_expert_weights::descriptor;
use moe_expert_weights::index;
#[cfg(test)]
use moe_expert_weights::matrix_kind;
use moe_expert_weights::validate_range;
use moe_expert_weights::validate_selected;
mod model_binding;
mod routed_source_descriptor;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use routed_source_descriptor::routed_source_descriptor;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use routed_source_descriptor::routed_source_role;
mod moe_routed_source_scope;
