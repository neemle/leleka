//! The MMQ layout admission of the MoE cache: the sealed Flash-Next layouts are unchanged, and every expert kind the
//! published Qwen4 files store declines the chunk (no layout) instead of failing it.

use super::validate_ranked_profile::{dual_layout, integer_iq3_triplet, original_dual_layout, original_mmq_triplet};
use super::{Error, MmqFormat, MoeWeightDescriptor};

fn key(role: u8, raw_kind: u32, (columns, rows): (usize, usize), bytes: usize) -> MoeWeightDescriptor {
    MoeWeightDescriptor { layer: 5, expert: Some(7), role, raw_kind, columns, rows, bytes }
}

/// The three matrices of one Qwen4 expert: gate/up 2048 wide by 512 rows, down 512 wide by 2048 rows.
fn qwen4_triplet(gate_up: (u32, usize), down: (u32, usize)) -> [MoeWeightDescriptor; 3] {
    let gate = key(0, gate_up.0, (2048, 512), gate_up.1);
    [gate, MoeWeightDescriptor { role: 1, ..gate }, key(2, down.0, (512, 2048), down.1)]
}

#[test]
fn the_sealed_flash_layouts_are_unchanged() {
    assert_eq!(original_dual_layout(key(0, 21, (2560, 640), 704_000)), Ok(Some((MmqFormat::Iq3SGateUp, 704_000))));
    assert_eq!(dual_layout(key(0, 18, (2560, 640), 627_200)), Ok(Some((MmqFormat::Iq3XxsGateUp, 627_200))));
    assert_eq!(dual_layout(key(2, 20, (640, 2560), 921_600)), Ok(Some((MmqFormat::Iq4NlDown, 921_816))));
    assert_eq!(dual_layout(key(0, 18, (2560, 640), 1)), Err(Error::InvalidDimension));
}

#[test]
fn every_published_qwen4_expert_kind_declines_mmq_instead_of_failing() {
    // Gate/up kinds of the published files (IQ2_XXS, IQ2_XS, IQ1_M, IQ3_XXS, IQ3_S, IQ2_S) with the bytes of 512
    // rows of 2048 values, and their down kinds (IQ3_S, IQ3_XXS, IQ2_S) with the bytes of 2048 rows of 512 values.
    let gate_up = [
        (16, 528 * 512),
        (17, 592 * 512),
        (29, 448 * 512),
        (18, 784 * 512),
        (21, 880 * 512),
        (22, 656 * 512),
    ];
    let down = [(21, 220 * 2048), (18, 196 * 2048), (22, 164 * 2048)];
    for gu in gate_up {
        for dn in down {
            let keys = qwen4_triplet(gu, dn);
            assert_eq!(original_mmq_triplet(&keys), Ok(false), "{gu:?} {dn:?}");
            assert_eq!(integer_iq3_triplet(&keys), Ok(false), "{gu:?} {dn:?}");
            assert!(keys.iter().all(|k| dual_layout(*k) == Ok(None) && original_dual_layout(*k) == Ok(None)));
        }
    }
}
