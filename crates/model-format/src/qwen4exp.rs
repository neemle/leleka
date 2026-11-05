//! Closed Qwen4Exp artifact admission over two already-verified GGUF owners.
//!
//! This module validates metadata and tensor layout only. It does not decode
//! quantized values, allocate device memory, or execute model operations.

use crate::gguf::{
    self, MetadataSnapshot, MetadataValue, TensorIndex, TokenizerMetadata, VerifiedGgufFile,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt, io,
};

const PINNED_IDENTITIES: [(u64, [u8; 32]); 2] = [
    (
        54_817_524_224,
        [
            0x4c, 0x1e, 0xb2, 0xce, 0xb4, 0x91, 0x5e, 0x11, 0x92, 0xf4, 0xf3, 0x86, 0x02, 0x18,
            0x97, 0xbd, 0xe5, 0x6a, 0x97, 0xf4, 0x0a, 0x0b, 0xb7, 0x8b, 0xb8, 0x64, 0x65, 0xe0,
            0xf7, 0xd2, 0xac, 0xa3,
        ],
    ),
    (
        28_800_138_432,
        [
            0x31, 0x6b, 0x46, 0xf3, 0xa2, 0xdb, 0xd6, 0x8c, 0x90, 0x0f, 0x43, 0x13, 0x6a, 0xb9,
            0x44, 0x9f, 0x9d, 0xcc, 0x37, 0x25, 0xdf, 0xd8, 0xc7, 0x94, 0x84, 0x7c, 0x20, 0x4b,
            0xc1, 0x61, 0xe1, 0x13,
        ],
    ),
];

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum GlobalRole {
    TokenEmbedding,
    Output,
    OutputHcDown,
    OutputHcNorm,
    OutputHcUp,
    PerLayerTokenEmbedding,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum LayerRole {
    HcAttnDown,
    HcAttnUp,
    HcAttnInject,
    HcAttnNorm,
    HcFfnDown,
    HcFfnUp,
    HcFfnInject,
    HcFfnNorm,
    FfnGateInp,
    FfnGateInpShared,
    FfnGateShared,
    FfnUpShared,
    FfnDownShared,
    FfnGateExperts,
    FfnUpExperts,
    FfnDownExperts,
    AttnQkv,
    AttnGate,
    SsmOut,
    SsmConv1d,
    SsmAlpha,
    SsmBeta,
    SsmA,
    SsmDtBias,
    SsmNorm,
    AttnQ,
    AttnK,
    AttnV,
    AttnOutput,
    AttnQNorm,
    AttnKNorm,
    IndexerQProj,
    IndexerKProj,
    IndexerQNorm,
    IndexerKNorm,
    PleConv1d,
    PleKey,
    PleNormConv,
    PleNormKey,
    PleNormQuery,
    PleValue,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum TensorRole {
    Global(GlobalRole),
    Layer { layer: u8, role: LayerRole },
}

/// Stable, path-free admission failures. The display text intentionally names
/// only a category and a fixed metadata/role identifier.
#[derive(Debug)]
pub enum BindingError {
    Identity(u8),
    Split(&'static str),
    Metadata(&'static str),
    Tokenizer(&'static str),
    Role(&'static str),
    Geometry(&'static str),
    Range(&'static str),
    Io(Box<dyn Error>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4ExpTopology {
    architecture: String,
    block_count: u32,
    embedding_length: u32,
    context_length: u32,
    compression_ratios: Vec<u64>,
    full_attention_interval: u32,
    expert_count: u32,
    expert_used_count: u32,
    expert_feed_forward_length: u32,
    expert_shared_feed_forward_length: u32,
    attention_head_count: u32,
    attention_head_count_kv: u32,
    attention_key_length: u32,
    attention_value_length: u32,
    rms_epsilon: f64,
    hc_count: u32,
    hc_low_rank: u32,
    rope_dimension_count: u32,
    rope_dimension_sections: Vec<u64>,
    rope_frequency_base: f64,
    indexer_head_count: u32,
    indexer_key_length: u32,
    indexer_top_k: u32,
    ssm_conv_kernel: u32,
    ssm_state_size: u32,
    ssm_group_count: u32,
    ssm_time_step_rank: u32,
    ssm_inner_size: u32,
    per_layer_embedding_length: u32,
    ple_layers: Vec<u64>,
    ple_ngram_size: u32,
    ple_heads_per_ngram: u32,
    ple_conv_kernel: u32,
    ple_eos_token_id: u32,
    ple_image_token_id: u32,
    ple_head_offsets: Vec<u64>,
    ple_head_vocab_sizes: Vec<u64>,
    ple_layer_multipliers: Vec<u64>,
}

macro_rules! topology_u32_accessors {
    ($($method:ident => $field:ident),+ $(,)?) => {$(
        pub fn $method(&self) -> u32 { self.$field }
    )+};
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedTensor {
    shard: u8,
    tensor_number: usize,
    name: String,
    kind: u32,
    dimensions: Vec<u64>,
    absolute_start: u64,
    byte_length: u64,
    file_size: u64,
}

/// A row table inside a verified shard, readable by position.
#[derive(Debug)]
pub struct RowTableSource {
    pub file: std::fs::File,
    /// Absolute byte offset of row 0.
    pub table_offset: u64,
    pub n_rows: u64,
    pub row_bytes: u64,
    /// The size the shard was verified at.
    pub file_size: u64,
}

/// Fully admitted model-specific view. File owners are retained for the entire
/// lifetime of locations and row streams.
pub struct Qwen4ExpArtifact {
    shards: [VerifiedGgufFile; 2],
    topology: Qwen4ExpTopology,
    tokenizer: TokenizerMetadata,
    roles: BTreeMap<TensorRole, ResolvedTensor>,
    resident_experts: Option<expert_source_bank::ResidentExpertBank>,
}

struct LogicalShardView<'a> {
    index: &'a TensorIndex,
    metadata: MetadataSnapshot,
}

struct ValidatedBindingView {
    topology: Qwen4ExpTopology,
    tokenizer: TokenizerMetadata,
    roles: BTreeMap<TensorRole, ResolvedTensor>,
}

struct ExpectedTensor {
    role: TensorRole,
    name: String,
    dimensions: Vec<u64>,
    shard: u8,
    kind: Option<u32>,
}

#[cfg(test)]
#[path = "../tests/qwen_artifact_binding/mod.rs"]
mod qwen_artifact_binding_tests;

#[cfg(test)]
mod whole_moe_matrix_sdet {
    use super::*;

    #[test]
    fn complete_moe_spans_match_literal_legacy_tiles_and_refuse_boundary_crossing() {
        // Independent layout literals from upstream gguf_reader.hpp:
        // GU has ten 256-element blocks; Down has twenty 32-element
        // blocks or ten 64-element blocks. These are logical planner
        // descriptors, never admitted artifact identities or file fixtures.
        // kind, routed, Down, encoded row bytes, 64-row bytes, matrix bytes.
        let layouts = [
            (18, true, false, 980, 62_720, 627_200),
            (21, true, false, 1100, 70_400, 704_000),
            (22, true, false, 820, 52_480, 524_800),
            (23, true, false, 1360, 87_040, 870_400),
            (20, true, true, 360, 23_040, 921_600),
            (42, true, true, 180, 11_520, 460_800),
            (12, false, false, 1440, 92_160, 921_600),
            (13, false, false, 1760, 112_640, 1_126_400),
            (14, false, false, 2100, 134_400, 1_344_000),
            (23, false, false, 1360, 87_040, 870_400),
            (20, false, true, 360, 23_040, 921_600),
            (8, false, true, 680, 43_520, 1_740_800),
        ];
        for (kind, routed, down, stride, tile_bytes, matrix_bytes) in layouts {
            let (columns, rows) = if down { (640, 2560) } else { (2560, 640) };
            let dimensions = if routed {
                vec![columns, rows, 512]
            } else {
                vec![columns, rows]
            };
            let byte_length = matrix_bytes * if routed { 512 } else { 1 };
            let tensor = ResolvedTensor {
                shard: 0,
                tensor_number: 0,
                name: "independent.logical.moe.span".to_owned(),
                kind,
                dimensions,
                absolute_start: 4096,
                byte_length,
                file_size: 4096 + byte_length,
            };
            let roles: &[LayerRole] = match (routed, down) {
                (true, false) => &[LayerRole::FfnGateExperts, LayerRole::FfnUpExperts],
                (true, true) => &[LayerRole::FfnDownExperts],
                (false, false) => &[LayerRole::FfnGateShared, LayerRole::FfnUpShared],
                (false, true) => &[LayerRole::FfnDownShared],
            };
            let experts: &[Option<u64>] = if routed {
                &[Some(0), Some(1), Some(511)]
            } else {
                &[None]
            };
            for &layer_role in roles {
                let role = TensorRole::Layer {
                    layer: 47,
                    role: layer_role,
                };
                for &expert in experts {
                    let base = expert.unwrap_or(0) * matrix_bytes;
                    assert_eq!(
                        plan_stream_rows(&tensor, role, 0, rows, expert).unwrap(),
                        (base, matrix_bytes)
                    );
                    // The literal legacy offsets cover every byte once, in order,
                    // with no expert transition, tail, padding or hidden gap.
                    for tile in 0..rows / 64 {
                        let expected = (base + tile * tile_bytes, tile_bytes);
                        assert_eq!(plan_rows(&tensor, tile * 64, 64, expert).unwrap(), expected);
                        assert_eq!(
                            plan_stream_rows(&tensor, role, tile * 64, 64, expert).unwrap(),
                            expected
                        );
                    }
                    assert_eq!(
                        plan_row(&tensor, rows - 1, expert).unwrap(),
                        (base + matrix_bytes - stride, stride)
                    );
                    for (first, count) in [
                        (0, 0),
                        (0, 65),
                        (0, rows - 1),
                        (0, rows + 1),
                        (1, rows),
                        (rows - 63, 64),
                        (rows, 1),
                        (u64::MAX, 64),
                        (1, u64::MAX),
                    ] {
                        assert!(plan_stream_rows(&tensor, role, first, count, expert).is_err());
                    }
                    let other_role = TensorRole::Layer {
                        layer: 47,
                        role: LayerRole::HcFfnNorm,
                    };
                    assert!(plan_stream_rows(&tensor, other_role, 0, rows, expert).is_err());
                    assert!(plan_rows(&tensor, 0, rows, expert).is_err());

                    let mut malformed = tensor.clone();
                    malformed.dimensions[0] += 1;
                    assert!(plan_stream_rows(&malformed, role, 0, rows, expert).is_err());
                    malformed = tensor.clone();
                    malformed.dimensions[1] -= 1;
                    assert!(plan_stream_rows(&malformed, role, 0, rows, expert).is_err());
                    malformed = tensor.clone();
                    malformed.byte_length -= 1;
                    assert!(plan_stream_rows(&malformed, role, 0, rows, expert).is_err());
                    malformed = tensor.clone();
                    malformed.file_size = 4096 + base + matrix_bytes - 1;
                    assert!(plan_stream_rows(&malformed, role, 0, rows, expert).is_err());
                    malformed = tensor.clone();
                    malformed.absolute_start = u64::MAX - matrix_bytes + 1;
                    malformed.file_size = u64::MAX;
                    assert!(plan_stream_rows(&malformed, role, 0, rows, expert).is_err());
                }
                let wrong_selector = if routed { None } else { Some(0) };
                assert!(plan_stream_rows(&tensor, role, 0, rows, wrong_selector).is_err());
                if routed {
                    assert!(plan_stream_rows(&tensor, role, 0, rows, Some(512)).is_err());
                    let mut malformed = tensor.clone();
                    malformed.dimensions[2] = 511;
                    assert!(plan_stream_rows(&malformed, role, 0, rows, Some(0)).is_err());
                }
            }
        }
    }
}

#[cfg(test)]
mod whole_dense_matrix_transport_tests {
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
}

/// Noncloneable, fixed routed Gate/Up/Down source loan. No arbitrary tensor,
/// source FD, span, buffer or success certificate is exposed. It validates
/// source/binding metadata only, never a runtime row, Context or session epoch.
pub struct RoutedMoeSourceScope<'source> {
    source: gguf::GgufSourceFence<'source>,
    roles: &'source BTreeMap<TensorRole, ResolvedTensor>,
    layer: u8,
    expert: u32,
    expert_count: u32,
    resident_experts: Option<&'source expert_source_bank::ResidentExpertBank>,
}

#[path = "qwen4exp_expert_source_bank.rs"]
mod expert_source_bank;
pub use expert_source_bank::{
    ResidentExpertBankLease, ResidentExpertBankMember, ResidentExpertBankSpan,
    ResidentExpertSourceError, ResidentExpertSourceReport,
};

#[cfg(test)]
pub(crate) use expert_source_bank::test_resident_source_memory_admission;

pub use expert_source_bank::ProvisionalExpertSource;

#[path = "qwen4exp_file_expert_source.rs"]
mod file_expert_source;
pub use file_expert_source::{FileExpertExtent, FileExpertSourceLease};

mod impl_fmt_display_for;
#[allow(unused_imports)]
pub use impl_fmt_display_for::*;
mod impl_qwen4expartifact;
#[allow(unused_imports)]
pub use impl_qwen4expartifact::*;
mod validate_owner_index_split;
#[allow(unused_imports)]
pub use validate_owner_index_split::*;
mod validate_logical_views;
#[allow(unused_imports)]
pub use validate_logical_views::*;
mod expected_inventory;
#[allow(unused_imports)]
pub use expected_inventory::*;
mod validate_role_inventory;
#[allow(unused_imports)]
pub use validate_role_inventory::*;
mod plan_stream_rows;
#[allow(unused_imports)]
pub use plan_stream_rows::*;
mod impl_qwen4expartifact_2;
#[allow(unused_imports)]
pub use impl_qwen4expartifact_2::*;
