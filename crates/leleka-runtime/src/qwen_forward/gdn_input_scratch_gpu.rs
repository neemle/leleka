//! New per-layer input lease parity; synthetic component, never ModelBinding.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::*;
use input_scratch::INPUT_BYTES;
use leleka_cuda_driver::Driver;
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

fn matrix_bytes(rows: usize, seed: usize) -> Vec<u8> {
    (0..rows)
        .flat_map(|row| {
            (0..2560).flat_map(move |column| {
                let value = ((row + 3 * column + seed) % 17) as f32 / 1024. - 8. / 1024.;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
        })
        .collect()
}

fn bytes_upload<'ctx>(context: &'ctx Context<'_>, bytes: &[u8]) -> DeviceBuffer<'ctx> {
    let mut output = context.allocate(bytes.len()).unwrap();
    output.copy_from(bytes).unwrap();
    output
}

fn exact(left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len());
    for (index, (left, right)) in left.iter().zip(right).enumerate() {
        assert!(left.is_finite() && right.is_finite());
        assert_eq!(left.to_bits(), right.to_bits(), "word{index}");
    }
}

#[test]
#[ignore = "root schedules one changed GDN input scratch proof"]
fn one_input_upload_matches_four_legacy_projections_and_preserves_lease_guards() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(160 * 1024 * 1024).unwrap();
    let binding = BindingIdentity::test_identity(); // Tag only, no artifact capability.
    let failed = Rc::new(Cell::new(false));
    let scratch =
        RefCell::new(GdnInputScratch::new(binding.clone(), &context, failed.clone()).unwrap());
    assert_eq!(context.allocated_bytes(), INPUT_BYTES);
    for zero in [false, true] {
        let input: Vec<f32> = (0..2560)
            .map(|i| {
                if zero {
                    if i % 2 == 0 { -0.0 } else { 0.0 }
                } else {
                    (i % 17) as f32 / 64. - 8. / 64.
                }
            })
            .collect();
        let source_bits: Vec<u32> = input.iter().map(|v| v.to_bits()).collect();
        let lease =
            GdnInputScratch::lease(scratch.borrow_mut(), &binding, &context, 0, &input).unwrap();
        assert!(scratch.try_borrow_mut().is_err()); // Actual exclusive RefCell lease.
        for (role, rows, seed) in [
            (GdnMatrixRole::Qkv, 10240, 0),
            (GdnMatrixRole::Alpha, 48, 1),
            (GdnMatrixRole::Beta, 48, 2),
            (GdnMatrixRole::Z, 6144, 3),
        ] {
            let bytes = matrix_bytes(rows, seed);
            let matrix = bytes_upload(&context, &bytes);
            let fresh = upload(&context, &input).unwrap();
            let mut output = allocate(&context, rows).unwrap();
            dispatch_projection(
                &context,
                &matrix,
                &fresh,
                &mut output,
                GdnMatrixKind::Bf16,
                2560,
                rows,
            )
            .unwrap();
            let expected = download(&output, rows).unwrap();
            output.release().unwrap();
            fresh.release().unwrap();
            let charged = context.allocated_bytes();
            let admitted = lease.buffer(&binding, &context, 0, role, &input).unwrap();
            let mut retained_input = vec![0; INPUT_BYTES];
            admitted.copy_to(&mut retained_input).unwrap();
            assert_eq!(
                retained_input,
                input
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>()
            );
            let actual =
                project_retained(&context, &matrix, GdnMatrixKind::Bf16, 2560, rows, &lease)
                    .unwrap();
            exact(&actual, &expected);
            assert_eq!(context.allocated_bytes(), charged);
            let mut unchanged = vec![0; bytes.len()];
            matrix.copy_to(&mut unchanged).unwrap();
            assert_eq!(unchanged, bytes);
            matrix.release().unwrap();
            println!("GDN_INPUT PAIR role={role:?} zero={zero} exact_words={rows}");
        }
        assert_eq!(
            input.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            source_bits
        );
        drop(lease);
        assert_eq!(scratch.borrow().uploads, if zero { 2 } else { 1 });
        assert_eq!(context.allocated_bytes(), INPUT_BYTES);
    }
    let foreign = device.create_context(160 * 1024 * 1024).unwrap();
    let input = vec![0.125; 2560];
    let rival = BindingIdentity::test_identity();
    for (candidate_binding, candidate_context, layer, expected) in [
        (&rival, &context, 0, Error::IdentityMismatch),
        (&binding, &foreign, 0, Error::IdentityMismatch),
        (&binding, &context, 48, Error::InvalidLayer),
    ] {
        assert_eq!(
            GdnInputScratch::lease(
                scratch.borrow_mut(),
                candidate_binding,
                candidate_context,
                layer,
                &input
            )
            .err(),
            Some(expected)
        );
    }
    let mut malformed = input.clone();
    malformed[2559] = f32::from_bits(0x7fc00001);
    assert_eq!(
        GdnInputScratch::lease(scratch.borrow_mut(), &binding, &context, 0, &malformed).err(),
        Some(Error::NonFinite)
    );
    assert_eq!(
        GdnInputScratch::lease(scratch.borrow_mut(), &binding, &context, 0, &input[..2559]).err(),
        Some(Error::InvalidDimension)
    );
    assert_eq!(scratch.borrow().uploads, 2);
    let lease =
        GdnInputScratch::lease(scratch.borrow_mut(), &binding, &context, 0, &input).unwrap();
    let copy = input.clone();
    for (candidate_binding, candidate_context, layer, role, source, expected) in [
        (
            &rival,
            &context,
            0,
            GdnMatrixRole::Qkv,
            input.as_slice(),
            Error::IdentityMismatch,
        ),
        (
            &binding,
            &foreign,
            0,
            GdnMatrixRole::Qkv,
            input.as_slice(),
            Error::IdentityMismatch,
        ),
        (
            &binding,
            &context,
            1,
            GdnMatrixRole::Qkv,
            input.as_slice(),
            Error::IdentityMismatch,
        ),
        (
            &binding,
            &context,
            0,
            GdnMatrixRole::Qkv,
            copy.as_slice(),
            Error::IdentityMismatch,
        ),
        (
            &binding,
            &context,
            0,
            GdnMatrixRole::Out,
            input.as_slice(),
            Error::InvalidDimension,
        ),
    ] {
        assert_eq!(
            lease
                .buffer(candidate_binding, candidate_context, layer, role, source)
                .err(),
            Some(expected)
        );
    }
    assert_eq!(
        lease.activation(&context, 6144).err(),
        Some(Error::InvalidDimension)
    );
    // A completed late NaN is withheld and output freed, while the finite
    // original input slot remains valid. No simulated numerical provider.
    let mut bytes = matrix_bytes(48, 4);
    let end = bytes.len();
    bytes[end - 2..].copy_from_slice(&0x7fc1u16.to_le_bytes());
    let matrix = bytes_upload(&context, &bytes);
    let charged = context.allocated_bytes();
    assert_eq!(
        project_retained(&context, &matrix, GdnMatrixKind::Bf16, 2560, 48, &lease).err(),
        Some(Error::NonFinite)
    );
    assert_eq!(context.allocated_bytes(), charged);
    assert!(!failed.get());
    matrix.release().unwrap();
    let matrix = bytes_upload(&context, &[0; 2]);
    let charged = context.allocated_bytes();
    assert_eq!(
        project_retained(&context, &matrix, GdnMatrixKind::Bf16, 2560, 48, &lease).err(),
        Some(Error::InvalidDimension)
    );
    assert_eq!(context.allocated_bytes(), charged);
    matrix.release().unwrap();
    drop(lease); // Abort releases exclusive ownership without releasing actor slot.
    assert_eq!(scratch.borrow().uploads, 3);
    let lease =
        GdnInputScratch::lease(scratch.borrow_mut(), &binding, &context, 1, &input).unwrap();
    assert!(
        lease
            .buffer(&binding, &context, 1, GdnMatrixRole::Z, &input)
            .is_ok()
    );
    lease.poison(); // Exercise explicit sticky policy, not an injected CUDA fault.
    assert_eq!(
        lease.activation(&context, 2560).err(),
        Some(Error::CudaExecution)
    );
    drop(lease);
    assert_eq!(scratch.borrow().uploads, 4);
    assert_eq!(
        GdnInputScratch::lease(scratch.borrow_mut(), &binding, &context, 1, &input).err(),
        Some(Error::CudaExecution)
    );
    assert!(failed.get());
    assert_eq!(scratch.into_inner().close(), Err(Error::CudaExecution));
    assert!(failed.get());
    assert_eq!(context.allocated_bytes(), 0);
    context.synchronize().unwrap();
    context.close().unwrap();
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
    let small = device
        .create_context(128 * 1024 * 1024 + INPUT_BYTES - 1)
        .unwrap();
    assert_eq!(
        GdnInputScratch::new(binding, &small, Rc::new(Cell::new(false))).err(),
        Some(Error::InputAllocation)
    );
    assert_eq!(small.allocated_bytes(), 0);
    small.close().unwrap();
    println!(
        "GDN_INPUT COMPLETE exact_words=32960 finite_leases=2 guard_refusals=17 uploads=4 allocated=0"
    );
}
