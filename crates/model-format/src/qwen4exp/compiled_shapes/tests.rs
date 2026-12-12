use super::super::expected_inventory::expected_inventory;
use super::super::pinned_model::PinnedModel;
use super::super::{LayerRole, TensorRole};
use super::{expert_layers, is_expert_bank, layer_matrix};
use leleka_model_profile::{FLASH_NEXT, KERNEL_SETS, QWEN4_35B};

#[test]
fn each_set_admits_its_own_routed_banks_only() {
    use LayerRole::{FfnDownExperts as Down, FfnGateExperts as Gate};
    let qwen = [2048, 512, 256];
    assert!(is_expert_bank(1, Gate, 29, &qwen));
    assert!(is_expert_bank(39, Down, 22, &[512, 2048, 256]));
    assert!(!is_expert_bank(40, Gate, 21, &qwen), "the predictor block has no routed bank");
    assert!(!is_expert_bank(0, Down, 20, &[512, 2048, 256]));
    assert!(is_expert_bank(47, Gate, 23, &[2560, 640, 512]));
    assert!(!is_expert_bank(0, Gate, 16, &[2560, 640, 512]));
    assert_eq!(expert_layers(48, 512, 2560), Some(48));
    assert_eq!(expert_layers(41, 256, 2048), Some(40));
    assert_eq!(expert_layers(41, 512, 2560), None);
}

#[test]
fn every_streamed_matrix_has_the_dimensions_the_inventory_pins() {
    for set in KERNEL_SETS {
        let mut checked = 0;
        for tensor in expected_inventory(&PinnedModel::of_set(set)) {
            let TensorRole::Layer { layer, role } = tensor.role else { continue };
            let Some(matrix) = layer_matrix(set, layer, role, tensor.kind.unwrap_or_default()) else { continue };
            assert_eq!(matrix.dimensions, tensor.dimensions, "{} {}", set.id, tensor.name);
            checked += 1;
        }
        assert!(checked >= set.geometry.trunk_layers * 8, "{}: {checked}", set.id);
    }
    assert_eq!([FLASH_NEXT.geometry.trunk_layers, QWEN4_35B.geometry.trunk_layers], [48, 40]);
}
