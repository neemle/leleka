//! Moved out of the parent file by STRA-338 (same module path as before).

use super::*;

#[test]
fn closed_ple_spans_keep_exact_tile_offsets_and_original_formats() {
    for (role, kind, columns, rows) in [
        (LayerRole::PleKey, 30, 2560_u64, 10240_u64),
        (LayerRole::PleValue, 30, 2560, 2560),
        (LayerRole::PleConv1d, 1, 4, 10240),
    ] {
        let bytes = columns * rows * 2;
        let tensor = ResolvedTensor {
            shard: 0,
            tensor_number: 0,
            name: "closed.ple.test".into(),
            kind,
            dimensions: vec![columns, rows],
            absolute_start: 4096,
            byte_length: bytes,
            file_size: 4096 + bytes,
        };
        let closed = TensorRole::Layer { layer: 1, role };
        assert_eq!(
            plan_stream_rows(&tensor, closed, 0, rows, None).unwrap(),
            (0, bytes)
        );
        for first in (0..rows).step_by(64) {
            assert_eq!(
                plan_rows(&tensor, first, 64, None).unwrap(),
                (first * columns * 2, 64 * columns * 2)
            );
        }
        for (first, count, expert) in [
            (1, rows, None),
            (0, rows - 1, None),
            (0, rows + 1, None),
            (0, rows, Some(0)),
            (u64::MAX, rows, None),
        ] {
            assert!(plan_stream_rows(&tensor, closed, first, count, expert).is_err());
        }
        assert!(
            plan_stream_rows(&tensor, TensorRole::Layer { layer: 0, role }, 0, rows, None)
                .is_err()
        );
        let mut wrong = tensor.clone();
        wrong.kind = if kind == 30 { 1 } else { 30 };
        assert!(plan_stream_rows(&wrong, closed, 0, rows, None).is_err());
        wrong = tensor.clone();
        wrong.dimensions[0] += 1;
        assert!(plan_stream_rows(&wrong, closed, 0, rows, None).is_err());
        wrong = tensor.clone();
        wrong.byte_length -= 1;
        assert!(plan_stream_rows(&wrong, closed, 0, rows, None).is_err());
        wrong = tensor.clone();
        wrong.file_size -= 1;
        assert!(plan_stream_rows(&wrong, closed, 0, rows, None).is_err());
    }
}

#[test]
fn closed_dense_spans_preserve_legacy_offsets_and_refuse_partial_matrices() {
    use LayerRole as L;
    // Fixed native topology, BF16 row stride; compare every legacy tile,
    // including tails, rather than calculating expected via the new planner.
    let shapes = [
        (
            TensorRole::Layer {
                layer: 0,
                role: L::AttnQkv,
            },
            2560,
            10240,
        ),
        (
            TensorRole::Layer {
                layer: 0,
                role: L::AttnGate,
            },
            2560,
            6144,
        ),
        (
            TensorRole::Layer {
                layer: 0,
                role: L::SsmOut,
            },
            6144,
            2560,
        ),
        (
            TensorRole::Layer {
                layer: 3,
                role: L::AttnQ,
            },
            2560,
            12288,
        ),
        (
            TensorRole::Layer {
                layer: 3,
                role: L::AttnK,
            },
            2560,
            512,
        ),
        (
            TensorRole::Layer {
                layer: 3,
                role: L::AttnV,
            },
            2560,
            512,
        ),
        (
            TensorRole::Layer {
                layer: 3,
                role: L::IndexerQProj,
            },
            2560,
            512,
        ),
        (
            TensorRole::Layer {
                layer: 3,
                role: L::IndexerKProj,
            },
            2560,
            128,
        ),
        (
            TensorRole::Layer {
                layer: 3,
                role: L::AttnOutput,
            },
            6144,
            2560,
        ),
        (
            TensorRole::Layer {
                layer: 0,
                role: L::FfnGateInp,
            },
            2560,
            512,
        ),
        (
            TensorRole::Layer {
                layer: 0,
                role: L::HcAttnDown,
            },
            10240,
            320,
        ),
        (
            TensorRole::Layer {
                layer: 0,
                role: L::HcFfnDown,
            },
            10240,
            320,
        ),
        (
            TensorRole::Layer {
                layer: 0,
                role: L::HcAttnUp,
            },
            320,
            10240,
        ),
        (
            TensorRole::Layer {
                layer: 0,
                role: L::HcFfnUp,
            },
            320,
            10240,
        ),
        (TensorRole::Global(GlobalRole::OutputHcDown), 10240, 320),
        (TensorRole::Global(GlobalRole::OutputHcUp), 320, 10240),
    ];
    for (role, columns, rows) in shapes {
        let bytes = columns * rows * 2;
        let tensor = ResolvedTensor {
            shard: 0,
            tensor_number: 0,
            name: "closed.dense.test".into(),
            kind: 30,
            dimensions: vec![columns, rows],
            absolute_start: 4096,
            byte_length: bytes,
            file_size: 4096 + bytes,
        };
        assert_eq!(
            plan_stream_rows(&tensor, role, 0, rows, None).unwrap(),
            (0, bytes)
        );
        let mut concatenated = 0;
        for first in (0..rows).step_by(64) {
            let count = (rows - first).min(64);
            let legacy = plan_rows(&tensor, first, count, None).unwrap();
            assert_eq!(legacy, (first * columns * 2, count * columns * 2));
            assert_eq!(legacy.0, concatenated);
            concatenated += legacy.1;
        }
        assert_eq!(concatenated, bytes);
        for (first, count, expert) in [
            (1, rows, None),
            (0, rows - 1, None),
            (0, rows + 1, None),
            (0, rows, Some(0)),
            (u64::MAX, rows, None),
        ] {
            assert!(plan_stream_rows(&tensor, role, first, count, expert).is_err());
        }
        let mut changed = tensor.clone();
        changed.dimensions[0] += 1;
        assert!(plan_stream_rows(&changed, role, 0, rows, None).is_err());
        changed = tensor.clone();
        changed.file_size -= 1;
        assert!(plan_stream_rows(&changed, role, 0, rows, None).is_err());
        let scalar_role = TensorRole::Layer {
            layer: 0,
            role: L::HcFfnNorm,
        };
        assert!(plan_stream_rows(&tensor, scalar_role, 0, rows, None).is_err());
    }
}
