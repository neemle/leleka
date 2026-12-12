//! The prompt chunk's routed-row counts per (layer, expert): the table is laid out `layer * experts + expert`, with the
//! model's own expert count, so a Qwen4 route of 8 experts of 256 lands in a 40 x 256 table and Flash-Next's 10 of 512
//! in its 48 x 512 one.

use super::{LayerId, record_routing};
use crate::model_binding::weight_binding::RoutedShape;
use leleka_cuda_driver::{FLASH_NEXT, QWEN4_35B};
use crate::qwen_forward::contract::Dimension;

fn layer(index: u64, layers: usize) -> LayerId {
    LayerId::new(index, Dimension::new(layers as u64).unwrap()).unwrap()
}

fn captured(shape: RoutedShape, layer_index: u64, experts: &[u32], counts: &[u32]) -> Vec<f32> {
    let mut routing = (vec![0f32; shape.table_len()], 1.0f32);
    record_routing(Some(&mut routing), (layer(layer_index, shape.layers), shape.experts), experts, counts);
    routing.0
}

#[test]
fn eight_of_256_experts_land_in_a_40_by_256_table() {
    let shape = RoutedShape::of(QWEN4_35B.geometry.dims());
    assert_eq!((shape.layers, shape.experts, shape.selected, shape.table_len()), (40, 256, 8, 10_240));
    let experts = [0, 3, 17, 100, 128, 200, 254, 255];
    let counts = [5, 1, 2, 7, 3, 4, 6, 8];
    let table = captured(shape, 39, &experts, &counts);
    assert_eq!(table.len(), 10_240);
    for (expert, rows) in experts.iter().zip(counts) {
        assert_eq!(table[39 * 256 + *expert as usize], rows as f32);
    }
    assert_eq!(table.iter().sum::<f32>(), counts.iter().sum::<u32>() as f32);
    assert_eq!(shape.slot(39, 255), Some(10_239));
    assert_eq!(shape.slot(39, 256), None);
    assert_eq!(shape.slot(40, 0), None);
}

#[test]
fn ten_of_512_experts_keep_their_flash_next_slots() {
    let shape = RoutedShape::of(FLASH_NEXT.geometry.dims());
    assert_eq!((shape.layers, shape.experts, shape.selected, shape.table_len()), (48, 512, 10, 24_576));
    let experts = [0, 1, 2, 3, 4, 5, 6, 7, 8, 511];
    let counts = [1; 10];
    let table = captured(shape, 47, &experts, &counts);
    assert_eq!(table.len(), 24_576);
    assert_eq!(table[47 * 512 + 511], 1.0);
    assert_eq!(table[47 * 512], 1.0);
    assert_eq!(table.iter().sum::<f32>(), 10.0);
}

#[test]
fn the_first_layer_of_a_chunk_fades_the_earlier_counts() {
    let shape = RoutedShape::of(QWEN4_35B.geometry.dims());
    let mut routing = (vec![0f32; shape.table_len()], 0.5f32);
    routing.0[7] = 8.0;
    record_routing(Some(&mut routing), (layer(0, 40), 256), &[1], &[2]);
    assert_eq!((routing.0[7], routing.0[1]), (4.0, 2.0));
}
