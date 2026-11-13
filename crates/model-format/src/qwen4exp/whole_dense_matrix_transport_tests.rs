//! Functions: `two_byte_tensor`, `assert_partial_matrices_are_refused`, `assert_edited_tensor_is_refused`, `assert_p...
//! Split out of `qwen4exp` to keep its files under the line limit.

use super::*;

fn two_byte_tensor(name: &str, kind: u32, columns: u64, rows: u64) -> ResolvedTensor {
    let bytes = columns * rows * 2;
    ResolvedTensor {
        shard: 0,
        tensor_number: 0,
        name: name.into(),
        kind,
        dimensions: vec![columns, rows],
        absolute_start: 4096,
        byte_length: bytes,
        file_size: 4096 + bytes,
    }
}

/// Spans that do not cover exactly the whole matrix, or name an expert, are refused.
fn assert_partial_matrices_are_refused(tensor: &ResolvedTensor, role: TensorRole, rows: u64) {
    for (first, count, expert) in
        [(1, rows, None), (0, rows - 1, None), (0, rows + 1, None), (0, rows, Some(0)), (u64::MAX, rows, None)]
    {
        assert!(plan_stream_rows(tensor, role, first, count, expert).is_err());
    }
}

fn assert_edited_tensor_is_refused(
    tensor: &ResolvedTensor,
    role: TensorRole,
    rows: u64,
    edit: impl FnOnce(&mut ResolvedTensor),
) {
    let mut changed = tensor.clone();
    edit(&mut changed);
    assert!(plan_stream_rows(&changed, role, 0, rows, None).is_err());
}

fn assert_ple_tiles_are_exact(tensor: &ResolvedTensor, closed: TensorRole, columns: u64, rows: u64) {
    assert_eq!(plan_stream_rows(tensor, closed, 0, rows, None).unwrap(), (0, columns * rows * 2));
    for first in (0..rows).step_by(64) {
        assert_eq!(plan_rows(tensor, first, 64, None).unwrap(), (first * columns * 2, 64 * columns * 2));
    }
}

#[test]
fn closed_ple_spans_keep_exact_tile_offsets_and_original_formats() {
    for (role, kind, columns, rows) in [
        (LayerRole::PleKey, 30, 2560_u64, 10240_u64),
        (LayerRole::PleValue, 30, 2560, 2560),
        (LayerRole::PleConv1d, 1, 4, 10240),
    ] {
        let tensor = two_byte_tensor("closed.ple.test", kind, columns, rows);
        let closed = TensorRole::Layer { layer: 1, role };
        assert_ple_tiles_are_exact(&tensor, closed, columns, rows);
        assert_partial_matrices_are_refused(&tensor, closed, rows);
        assert!(plan_stream_rows(&tensor, TensorRole::Layer { layer: 0, role }, 0, rows, None).is_err());
        assert_edited_tensor_is_refused(&tensor, closed, rows, |t| t.kind = if kind == 30 { 1 } else { 30 });
        assert_edited_tensor_is_refused(&tensor, closed, rows, |t| t.dimensions[0] += 1);
        assert_edited_tensor_is_refused(&tensor, closed, rows, |t| t.byte_length -= 1);
        assert_edited_tensor_is_refused(&tensor, closed, rows, |t| t.file_size -= 1);
    }
}

/// Fixed native topology, BF16 row stride.
fn dense_shapes() -> Vec<(TensorRole, u64, u64)> {
    use LayerRole as L;
    vec![
        (TensorRole::Layer { layer: 0, role: L::AttnQkv }, 2560, 10240),
        (TensorRole::Layer { layer: 0, role: L::AttnGate }, 2560, 6144),
        (TensorRole::Layer { layer: 0, role: L::SsmOut }, 6144, 2560),
        (TensorRole::Layer { layer: 3, role: L::AttnQ }, 2560, 12288),
        (TensorRole::Layer { layer: 3, role: L::AttnK }, 2560, 512),
        (TensorRole::Layer { layer: 3, role: L::AttnV }, 2560, 512),
        (TensorRole::Layer { layer: 3, role: L::IndexerQProj }, 2560, 512),
        (TensorRole::Layer { layer: 3, role: L::IndexerKProj }, 2560, 128),
        (TensorRole::Layer { layer: 3, role: L::AttnOutput }, 6144, 2560),
        (TensorRole::Layer { layer: 0, role: L::FfnGateInp }, 2560, 512),
        (TensorRole::Layer { layer: 0, role: L::HcAttnDown }, 10240, 320),
        (TensorRole::Layer { layer: 0, role: L::HcFfnDown }, 10240, 320),
        (TensorRole::Layer { layer: 0, role: L::HcAttnUp }, 320, 10240),
        (TensorRole::Layer { layer: 0, role: L::HcFfnUp }, 320, 10240),
        (TensorRole::Global(GlobalRole::OutputHcDown), 10240, 320),
        (TensorRole::Global(GlobalRole::OutputHcUp), 320, 10240),
    ]
}

/// Every legacy tile, including tails, concatenates to the whole matrix.
fn assert_legacy_tiles_concatenate(tensor: &ResolvedTensor, columns: u64, rows: u64) {
    let mut concatenated = 0;
    for first in (0..rows).step_by(64) {
        let count = (rows - first).min(64);
        let legacy = plan_rows(tensor, first, count, None).unwrap();
        assert_eq!(legacy, (first * columns * 2, count * columns * 2));
        assert_eq!(legacy.0, concatenated);
        concatenated += legacy.1;
    }
    assert_eq!(concatenated, tensor.byte_length);
}

#[test]
fn closed_dense_spans_preserve_legacy_offsets_and_refuse_partial_matrices() {
    use LayerRole as L;
    // Fixed native topology, BF16 row stride; compare every legacy tile,
    // including tails, rather than calculating expected via the new planner.
    for (role, columns, rows) in dense_shapes() {
        let tensor = two_byte_tensor("closed.dense.test", 30, columns, rows);
        assert_eq!(plan_stream_rows(&tensor, role, 0, rows, None).unwrap(), (0, tensor.byte_length));
        assert_legacy_tiles_concatenate(&tensor, columns, rows);
        assert_partial_matrices_are_refused(&tensor, role, rows);
        assert_edited_tensor_is_refused(&tensor, role, rows, |t| t.dimensions[0] += 1);
        assert_edited_tensor_is_refused(&tensor, role, rows, |t| t.file_size -= 1);
        let scalar_role = TensorRole::Layer { layer: 0, role: L::HcFfnNorm };
        assert!(plan_stream_rows(&tensor, scalar_role, 0, rows, None).is_err());
    }
}
