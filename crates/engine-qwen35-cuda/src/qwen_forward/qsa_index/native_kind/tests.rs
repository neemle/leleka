//! The kind mapping and the role shapes under each kernel set.

use super::{native_input, native_out, role_shapes};
use crate::model_binding::weight_binding::{QsaMatrixKind as M, QsaMatrixRole as R};
use crate::qwen_forward::contract::{Error, Stage};
use leleka_cuda_driver::{FLASH_NEXT, QWEN4_35B, QsaNativeKind as N, QsaWidths};

#[test]
fn k_v_and_q_may_be_bf16_or_any_quantized_kind() {
    assert_eq!(native_input(M::Bf16).unwrap(), None);
    assert_eq!(native_input(M::Q8_0).unwrap(), Some(N::Q8_0));
    assert_eq!(native_input(M::Q4K).unwrap(), Some(N::Q4K));
    assert_eq!(native_input(M::Q5K).unwrap(), Some(N::Q5K));
    assert_eq!(native_input(M::Q6K).unwrap(), Some(N::Q6K));
    assert_eq!(native_input(M::Iq4Xs).unwrap(), Some(N::Iq4Xs));
}

#[test]
fn out_may_be_any_quantized_kind_and_a_bf16_out_is_refused_for_want_of_a_bf16_gate_kernel() {
    assert_eq!(native_out(M::Q8_0).unwrap(), N::Q8_0);
    assert_eq!(native_out(M::Q4K).unwrap(), N::Q4K);
    assert_eq!(native_out(M::Iq4Xs).unwrap(), N::Iq4Xs);
    assert_eq!(native_out(M::Bf16), Err(Error::Unsupported(Stage::QsaIndex)));
}

#[test]
fn the_role_shapes_are_the_flash_literals_and_the_qwen4_widths() {
    let flash = role_shapes(QsaWidths::of(FLASH_NEXT.geometry.dims()));
    let literals = [(R::K, (2560, 512)), (R::V, (2560, 512)), (R::Q, (2560, 12288))];
    assert_eq!(flash[..3], literals);
    assert_eq!(flash[3..], [(R::IndexK, (2560, 128)), (R::IndexQ, (2560, 512)), (R::Out, (6144, 2560))]);
    let qwen4 = role_shapes(QsaWidths::of(QWEN4_35B.geometry.dims()));
    assert_eq!(qwen4[..3], [(R::K, (2048, 512)), (R::V, (2048, 512)), (R::Q, (2048, 8192))]);
    assert_eq!(qwen4[3..], [(R::IndexK, (2048, 128)), (R::IndexQ, (2048, 512)), (R::Out, (4096, 2048))]);
}
