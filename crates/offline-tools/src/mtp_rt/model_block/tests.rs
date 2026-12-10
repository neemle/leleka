use leleka_model_profile::{DraftShape, QWEN4_35B};

use super::*;

#[test]
fn every_dense_tensor_of_the_pack_has_a_source_in_the_model_block() {
    let shape = DraftShape::of(&QWEN4_35B.geometry);
    for tensor in shape.dense_tensors(false) {
        assert!(source_of(tensor.name, &shape).is_ok(), "{}", tensor.name);
    }
    assert!(source_of("self_attn.indexer.k_layernorm.weight", &shape).is_err());
}

#[test]
fn a_dense_kind_decides_the_stored_bytes() {
    let values = [1.0f32; 32];
    assert_eq!(encode(DraftKind::Q8_0, &values).len(), 34);
    assert_eq!(encode(DraftKind::Bf16, &values).len(), 64);
    assert_eq!(encode(DraftKind::F32, &values).len(), 128);
}
