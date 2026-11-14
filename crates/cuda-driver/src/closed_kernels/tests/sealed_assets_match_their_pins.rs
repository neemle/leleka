//! Tests of tests by topic (moved out of the test file by STRA-338):
//! sealed_assets_match_their_pins_and_export_every_entry.

use super::{ExperimentalError, Program, PtxPin, admit, admit_ptx, qwen_ffi};

fn assert_pin_is_the_sealed_ptx(program: Program) {
    use crate::sealed_ptx::test_support::{assert_nvcc_13_2_86, assert_real_sm120_ptx};
    // Sealed with nvcc 13.2.86 on 2026-10-15; this checks structure and the pin only (no numerical claim,
    // GPU load is verified separately by the host smokes).
    let ptx = program.ptx();
    let names = program.entries().iter().map(|e| e.name.to_str().unwrap());
    assert_real_sm120_ptx(program.name(), ptx, names);
    assert_nvcc_13_2_86(program.name(), ptx);
    let pin = program.pin();
    assert_ne!(pin.source_sha256, [0; 32], "{}", program.name());
    assert_ne!(pin.ptx_sha256, [0; 32], "{}", program.name());
    assert_eq!(pin.ptx_sha256, qwen_ffi::sha256(&ptx[..ptx.len() - 1]), "{}", program.name());
    assert_eq!(pin.source_sha256, qwen_ffi::sha256(program.source().as_bytes()), "{}", program.name());
    assert_eq!(admit(program), Ok(()), "{}", program.name());
}

fn assert_guard_refuses_every_deviation(program: Program) {
    use crate::sealed_ptx::test_support::{
        one_byte_corrupted, one_byte_longer, one_byte_shorter, with_embedded_nul, without_terminator,
    };
    // the guard still refuses every deviation, on synthetic copies of the real PTX
    let (ptx, pin) = (program.ptx(), program.pin());
    let refuse = Err(ExperimentalError::Unpinned(program.name()));
    assert_eq!(admit_ptx(program, one_byte_corrupted(ptx), pin), refuse);
    assert_eq!(admit_ptx(program, one_byte_shorter(ptx), pin), refuse);
    assert_eq!(admit_ptx(program, one_byte_longer(ptx), pin), refuse);
    assert_eq!(admit_ptx(program, with_embedded_nul(ptx), pin), refuse);
    assert_eq!(admit_ptx(program, without_terminator(ptx), pin), refuse);
    let mut wrong_digest = *pin;
    wrong_digest.ptx_sha256[0] ^= 1;
    assert_eq!(admit_ptx(program, ptx, &wrong_digest), refuse);
    for zeroed in [PtxPin { source_sha256: [0; 32], ..*pin }, PtxPin { ptx_sha256: [0; 32], ..*pin }] {
        assert_eq!(admit_ptx(program, ptx, &zeroed), refuse);
    }
}

fn assert_a_matching_pin_admits_and_any_difference_refuses() {
    static GOOD: &[u8] = b".version 8.7\n.target sm_120\n\0";
    let pin = PtxPin { source_sha256: [1; 32], ptx_sha256: qwen_ffi::sha256(&GOOD[..GOOD.len() - 1]) };
    assert_eq!(admit_ptx(Program::DevicePoison, GOOD, &pin), Ok(()));
    let wrong = PtxPin { ptx_sha256: [2; 32], ..pin };
    assert!(admit_ptx(Program::DevicePoison, GOOD, &wrong).is_err());
    assert!(admit_ptx(Program::DevicePoison, GOOD, &PtxPin { source_sha256: [0; 32], ..pin }).is_err());
}

#[test]
fn sealed_assets_match_their_pins_and_export_every_entry() {
    for program in Program::ALL {
        assert_pin_is_the_sealed_ptx(program);
        assert_guard_refuses_every_deviation(program);
    }
    assert_a_matching_pin_admits_and_any_difference_refuses();
}
