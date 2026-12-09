//! The engine-side serve plan of Qwen4-35B-A3B built on the CPU from its geometry and the real per-layer expert types
//! of the published file: the sizes of the routed tables, the per-layer expert blobs, the expert formats of the
//! verifier, the tier's swaps and group split. Nothing here may refuse for a shape reason; where a piece is absent
//! (the fixed 512x10 routers, the native CPU expert kernels) the exact typed refusal is pinned instead. The Flash-Next
//! plan is pinned next to it so the two cannot drift together.

use super::contract::{Error, Stage};
use super::moe_route::admit_fixed_router;
use super::original_serve_config::ExpertBlobSizes;
use super::original_serve_pool::native_cpu_shape;
use super::original_serve_residency::{AdaptTuning, RoutedGroup, choose_swaps, split_group};
use crate::model_binding::weight_binding::RoutedShape;
use leleka_cuda_driver::{FLASH_NEXT, OriginalVerifyExpertFormats, QWEN4_35B};

const LAYERS: usize = 40;
/// ggml types of the published file: IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ1_M.
const IQ2_XXS: u32 = 16;
const IQ2_XS: u32 = 17;
const IQ3_XXS: u32 = 18;
const IQ3_S: u32 = 21;
const IQ2_S: u32 = 22;
const IQ1_M: u32 = 29;

fn qwen4() -> RoutedShape {
    RoutedShape::of(QWEN4_35B.geometry.dims())
}

/// (gate/up, down) ggml types of the trunk layers, as measured on the published shard 1.
fn expert_types() -> Vec<(u32, u32)> {
    let mut types = vec![(IQ3_S, IQ3_S); LAYERS];
    types[0] = (IQ2_XXS, IQ3_S);
    types[1] = (IQ1_M, IQ3_S);
    types[2] = (IQ2_XXS, IQ2_S);
    types[3] = (IQ2_XS, IQ3_S);
    for layer in [4, 22] {
        types[layer] = (IQ2_S, IQ3_S);
    }
    for layer in [8, 9, 11, 12, 13, 18, 37] {
        types[layer] = (IQ3_XXS, IQ3_S);
    }
    for layer in [15, 35] {
        types[layer] = (IQ3_S, IQ3_XXS);
    }
    types
}

/// Bytes of one 256-value block of a ggml type.
fn block_bytes(kind: u32) -> usize {
    match kind {
        IQ1_M => 56,
        IQ2_XXS => 66,
        IQ2_XS => 74,
        IQ3_XXS => 98,
        IQ3_S => 110,
        IQ2_S => 82,
        other => panic!("type {other} is not in the published file"),
    }
}

/// Gate, up and down bytes of one expert: each matrix holds 512 x 2048 values, that is 4096 blocks.
fn role_bytes() -> Vec<[usize; 3]> {
    let matrix = |kind| block_bytes(kind) * 4096;
    expert_types().into_iter().map(|(gate_up, down)| [matrix(gate_up), matrix(gate_up), matrix(down)]).collect()
}

#[test]
fn the_routed_tables_of_qwen4_are_forty_layers_of_256_experts_with_eight_used() {
    let shape = qwen4();
    assert_eq!((shape.layers, shape.n, shape.ff, shape.experts, shape.selected), (40, 2048, 512, 256, 8));
    assert_eq!(shape.table_len(), 10_240);
    assert_eq!(shape.slot(39, 255), Some(10_239));
    assert_eq!(shape.slot(40, 0), None);
    assert_eq!(shape.slot(0, 256), None);
    let flash = RoutedShape::of(FLASH_NEXT.geometry.dims());
    assert_eq!((flash.layers, flash.n, flash.ff, flash.experts, flash.selected), (48, 2560, 640, 512, 10));
}

#[test]
fn the_per_layer_expert_blobs_of_the_published_types_size_the_window_layout() {
    let sizes = ExpertBlobSizes::from_layer_bytes(QWEN4_35B.geometry.dims(), role_bytes()).unwrap();
    // layer 2: IQ2_XXS gate and up, IQ2_S down
    assert_eq!(sizes.blob_bytes(2), Some(2 * 4096 * 66 + 4096 * 82));
    // layer 1: IQ1_M gate and up, IQ3_S down
    assert_eq!(sizes.blob_bytes(1), Some(2 * 4096 * 56 + 4096 * 110));
    // an ordinary layer (IQ3_S everywhere) is the largest
    assert_eq!(sizes.blob_bytes(5), Some(3 * 4096 * 110));
    assert_eq!(sizes.max_blob(), 3 * 4096 * 110);
    assert_eq!((sizes.gate_up_max(), sizes.down_max()), (2 * 4096 * 110, 4096 * 110));
    assert_eq!(sizes.blob_bytes(LAYERS), None);
    assert!(sizes.spans_tile_blobs() && sizes.layout().is_ok());
    // the 48 layers of the Flash-Next roles do not describe this model
    let flash_layers = vec![[4096usize; 3]; 48];
    let refused = ExpertBlobSizes::from_layer_bytes(QWEN4_35B.geometry.dims(), flash_layers);
    assert_eq!(refused.err(), Some(Error::InvalidDimension));
}

#[test]
fn the_verifier_accepts_the_published_expert_types_at_the_qwen4_widths() {
    assert!(OriginalVerifyExpertFormats::new(expert_types(), 2048, 512).is_ok());
}

#[test]
fn the_tier_swaps_stay_inside_forty_layers_of_256_experts() {
    let shape = qwen4();
    let mut usage = vec![0.0f32; shape.table_len()];
    // the last layer's last expert is hot and not resident; expert 0 of that layer is resident and cold
    usage[39 * 256 + 255] = 9.0;
    usage[39 * 256 + 3] = 5.0;
    let resident = |layer: usize, expert: usize| layer == 39 && expert < 4;
    let swaps = choose_swaps(shape, &usage, resident, 96, AdaptTuning::default());
    assert_eq!(swaps.len(), 1);
    let swap = swaps[0];
    assert_eq!((swap.layer, swap.incoming, swap.outgoing), (39, 255, 0));
    assert!(swaps.iter().all(|s| s.layer < shape.layers && s.incoming < shape.experts && s.outgoing < shape.experts));
}

#[test]
fn a_qwen4_group_of_eight_routes_splits_between_vram_and_pcie_and_refuses_ids_past_256() {
    let shape = qwen4();
    // two rows of eight experts; expert 9 is resident in slot 40
    let ids: Vec<i32> = [1, 2, 3, 4, 5, 6, 7, 9, 9, 10, 11, 12, 13, 14, 15, 16].to_vec();
    let resident = |e: u32| (e == 9).then_some(40usize);
    let split = split_group(RoutedGroup::new(&ids, shape, 16), resident, 256, 16).unwrap();
    assert_eq!(split.plan.vram(), &[(40, vec![7, 8])]);
    // pcie_num 256: every distinct miss goes over PCIe
    assert_eq!(split.pcie_experts.len(), 14);
    assert_eq!(split.kinds.iter().filter(|&&k| k == 0).count(), 2);
    assert_eq!(split.kinds.iter().filter(|&&k| k == 1).count(), 14);
    // a group of a different width is not a group of this model
    assert!(split_group(RoutedGroup::new(&ids[..9], shape, 16), resident, 0, 16).is_err());
    // an id past the experts of the layer stays with the CPU, which reports it, whatever the cache says
    let mut bad = ids.clone();
    bad[0] = 300;
    let split = split_group(RoutedGroup::new(&bad, shape, 16), |_| Some(1usize), 256, 16).unwrap();
    assert_eq!(split.kinds[0], -1);
}

#[test]
fn what_qwen4_has_no_kernel_for_refuses_with_its_own_typed_error() {
    // the fixed 512-expert top-10 routers
    assert_eq!(admit_fixed_router(256, 8), Err(Error::Unsupported(Stage::MoeRoute)));
    assert_eq!(admit_fixed_router(512, 8), Err(Error::Unsupported(Stage::MoeRoute)));
    assert_eq!(admit_fixed_router(256, 10), Err(Error::Unsupported(Stage::MoeRoute)));
    assert_eq!(admit_fixed_router(512, 10), Ok(()));
    // the native CPU expert kernels
    assert!(native_cpu_shape(RoutedShape::of(FLASH_NEXT.geometry.dims())));
    assert!(!native_cpu_shape(qwen4()));
}
