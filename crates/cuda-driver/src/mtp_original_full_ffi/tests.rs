//! Tests that pin the q-split copy2d descriptor: it stays inside both tail owners for every T, device-to-device only.

use super::*;
use leleka_cuda_model::DraftShape;
/// `copy2d` hands the driver a raw descriptor of fixed extents; the two owners it names (`TailLayout` roles
/// 0 = qfull and 1 = qcur, both whole device owners) must cover the last byte it touches for every T.
#[test]
fn q_split_descriptor_stays_inside_both_tail_owners() {
    for shape in [DraftShape::FLASH_NEXT, DraftShape::QWEN4_35B] {
        let d = Copy2D::q_split(0x1000, 0x2000_0000, &shape);
        assert!(d.width <= d.src_pitch && d.width <= d.dst_pitch);
        let src_end = (d.height - 1) * d.src_pitch + d.width;
        let dst_end = (d.height - 1) * d.dst_pitch + d.width;
        for t in 1..=8 {
            let layout = super::super::TailLayout::new(&shape, 248_320, t, false).expect("tail layout");
            assert!(src_end <= layout.sizes[0], "T={t}: source span {src_end} > {}", layout.sizes[0]);
            assert!(dst_end <= layout.sizes[1], "T={t}: destination span {dst_end} > {}", layout.sizes[1]);
        }
    }
    let d = Copy2D::q_split(0x1000, 0x2000_0000, &DraftShape::FLASH_NEXT);
    // device -> device through UVA addresses only: no host pointer or array may be smuggled in.
    assert_eq!((d.src_type, d.dst_type), (2, 2));
    assert!(d.src_host.is_null() && d.dst_host.is_null() && d.src_array.is_null() && d.dst_array.is_null());
    assert_eq!((d.src_x, d.src_y, d.dst_x, d.dst_y), (0, 0, 0, 0));
}
