//! New QSA current-source lease parity; synthetic component, never ModelBinding.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::{
    BindingIdentity, Context, DeviceBuffer, Error, QsaInputLease, QsaInputScratch, QsaMatrixKind, QsaMatrixLayout,
    QsaMatrixRole, allocate, dispatch_projection, download, input_scratch, project_input_numeric, upload,
};
use crate::qwen_forward::gdn::LeaseClaim;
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
#[ignore = "root schedules one changed QSA input scratch proof"]
fn one_input_upload_matches_five_legacy_projections_and_preserves_lease_guards() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(208 * 1024 * 1024).unwrap();
    let binding = BindingIdentity::test_identity(); // Tag only, no artifact capability.
    let failed = Rc::new(Cell::new(false));
    let scratch = RefCell::new(QsaInputScratch::new(binding.clone(), &context, failed.clone()).unwrap());
    assert_eq!(context.allocated_bytes(), INPUT_BYTES);
    for zero in [false, true] {
        prove_parity(&context, &binding, &scratch, zero);
    }
    let foreign = device.create_context(208 * 1024 * 1024).unwrap();
    let input = vec![0.125; 2560];
    let rival = BindingIdentity::test_identity();
    prove_lease_refusals(&context, &foreign, (&binding, &rival), &scratch, &input);
    let lease = QsaInputScratch::lease(scratch.borrow_mut(), &binding, &context, 3, &input).unwrap();
    prove_buffer_refusals(&context, &foreign, (&binding, &rival), &lease, &input);
    prove_late_nan(&context, &failed, &lease);
    drop(lease); // Abort releases exclusive ownership without releasing actor slot.
    assert_eq!(scratch.borrow().uploads, 3);
    prove_sticky_close(&context, &binding, (&scratch, &failed), &input);
    prove_failed_close(&context, scratch, &failed);
    context.synchronize().unwrap();
    context.close().unwrap();
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
    prove_small_context(&device, binding);
    println!("QSA_INPUT COMPLETE exact_words=27904 finite_leases=2 guard_refusals=18 uploads=4 allocated=0");
}

/// A context one byte short of the scratch plus the transient peak refuses it and holds nothing.
fn prove_small_context(device: &leleka_cuda_driver::Device<'_>, binding: BindingIdentity) {
    let small = device.create_context(128 * 1024 * 1024 + INPUT_BYTES - 1).unwrap();
    assert_eq!(QsaInputScratch::new(binding, &small, Rc::new(Cell::new(false))).err(), Some(Error::InputAllocation));
    assert_eq!(small.allocated_bytes(), 0);
    small.close().unwrap();
}

/// The sticky flag fails the close, stays set, and nothing is left allocated.
fn prove_failed_close(context: &Context<'_>, scratch: RefCell<QsaInputScratch<'_>>, failed: &Rc<Cell<bool>>) {
    assert_eq!(scratch.into_inner().close(), Err(Error::CudaExecution));
    assert!(failed.get());
    assert_eq!(context.allocated_bytes(), 0);
}

/// One lease of the scratch serves all five legacy projections bit for bit and leaves the source untouched.
fn prove_parity(context: &Context<'_>, binding: &BindingIdentity, scratch: &RefCell<QsaInputScratch<'_>>, zero: bool) {
    let input: Vec<f32> = (0..2560)
        .map(|i| if zero { if i % 2 == 0 { -0.0 } else { 0.0 } } else { (i % 17) as f32 / 64. - 8. / 64. })
        .collect();
    let source_bits: Vec<u32> = input.iter().map(|v| v.to_bits()).collect();
    let lease = QsaInputScratch::lease(scratch.borrow_mut(), binding, context, 3, &input).unwrap();
    if !zero {
        assert!(scratch.try_borrow_mut().is_err());
    } // Actual exclusive RefCell lease.
    for role in [
        (QsaMatrixRole::IndexK, 128, 0),
        (QsaMatrixRole::K, 512, 1),
        (QsaMatrixRole::V, 512, 2),
        (QsaMatrixRole::Q, 12288, 3),
        (QsaMatrixRole::IndexQ, 512, 4),
    ] {
        prove_role(context, binding, &lease, ParityInput { values: &input, zero }, role);
    }
    assert_eq!(input.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), source_bits);
    drop(lease);
    assert_eq!(scratch.borrow().uploads, if zero { 2 } else { 1 });
    assert_eq!(context.allocated_bytes(), INPUT_BYTES);
}

/// A BF16 projection through 2560 columns and `rows` rows.
fn bf16_layout(rows: usize) -> QsaMatrixLayout {
    QsaMatrixLayout { kind: QsaMatrixKind::Bf16, columns: 2560, rows }
}

/// The input row of the parity proof and whether it is the signed-zero variant.
#[derive(Clone, Copy)]
struct ParityInput<'a> {
    values: &'a [f32],
    zero: bool,
}

fn prove_role(
    context: &Context<'_>,
    binding: &BindingIdentity,
    lease: &QsaInputLease<'_, '_, '_>,
    source: ParityInput<'_>,
    (role, rows, seed): (QsaMatrixRole, usize, usize),
) {
    let ParityInput { values: input, zero } = source;
    let bytes = matrix_bytes(rows, seed);
    let matrix = bytes_upload(context, &bytes);
    let fresh = upload(context, input).unwrap();
    let mut output = allocate(context, rows).unwrap();
    dispatch_projection(context, &matrix, &fresh, &mut output, bf16_layout(rows)).unwrap();
    let expected = download(&output, rows).unwrap();
    output.release().unwrap();
    fresh.release().unwrap();
    let charged = context.allocated_bytes();
    let admitted = lease.buffer(&LeaseClaim { binding, context, layer: 3, source: input }, role).unwrap();
    let mut retained_input = vec![0; INPUT_BYTES];
    admitted.copy_to(&mut retained_input).unwrap();
    assert_eq!(retained_input, input.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let actual = project_input_numeric(context, &matrix, bf16_layout(rows), lease).unwrap();
    exact(&actual, &expected);
    assert_eq!(context.allocated_bytes(), charged);
    let mut unchanged = vec![0; bytes.len()];
    matrix.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, bytes);
    matrix.release().unwrap();
    println!("QSA_INPUT PAIR role={role:?} zero={zero} exact_words={rows}");
}

/// A lease for another binding, context or layer, or over a malformed source, is refused without an upload.
fn prove_lease_refusals(
    context: &Context<'_>,
    foreign: &Context<'_>,
    (binding, rival): (&BindingIdentity, &BindingIdentity),
    scratch: &RefCell<QsaInputScratch<'_>>,
    input: &[f32],
) {
    for (candidate_binding, candidate_context, layer, expected) in [
        (rival, context, 3, Error::IdentityMismatch),
        (binding, foreign, 3, Error::IdentityMismatch),
        (binding, context, 48, Error::InvalidLayer),
        (binding, context, 0, Error::InvalidLayer),
    ] {
        assert_eq!(
            QsaInputScratch::lease(scratch.borrow_mut(), candidate_binding, candidate_context, layer, input).err(),
            Some(expected)
        );
    }
    let mut malformed = input.to_vec();
    malformed[2559] = f32::from_bits(0x7fc00001);
    assert_eq!(
        QsaInputScratch::lease(scratch.borrow_mut(), binding, context, 3, &malformed).err(),
        Some(Error::NonFinite)
    );
    assert_eq!(
        QsaInputScratch::lease(scratch.borrow_mut(), binding, context, 3, &input[..2559]).err(),
        Some(Error::InvalidDimension)
    );
    assert_eq!(scratch.borrow().uploads, 2);
}

/// A live lease hands its buffer only to its own binding, context, layer and source, and only for an input role.
fn prove_buffer_refusals(
    context: &Context<'_>,
    foreign: &Context<'_>,
    (binding, rival): (&BindingIdentity, &BindingIdentity),
    lease: &QsaInputLease<'_, '_, '_>,
    input: &[f32],
) {
    let copy = input.to_vec();
    for (candidate_binding, candidate_context, layer, role, source, expected) in [
        (rival, context, 3, QsaMatrixRole::IndexK, input, Error::IdentityMismatch),
        (binding, foreign, 3, QsaMatrixRole::IndexK, input, Error::IdentityMismatch),
        (binding, context, 7, QsaMatrixRole::IndexK, input, Error::IdentityMismatch),
        (binding, context, 3, QsaMatrixRole::IndexK, copy.as_slice(), Error::IdentityMismatch),
        (binding, context, 3, QsaMatrixRole::Out, input, Error::InvalidDimension),
    ] {
        let claim = LeaseClaim { binding: candidate_binding, context: candidate_context, layer, source };
        assert_eq!(lease.buffer(&claim, role).err(), Some(expected));
    }
    assert_eq!(lease.activation(context, 6144).err(), Some(Error::InvalidDimension));
}

/// A completed late NaN is withheld and output freed, while the finite
/// original input slot remains valid. No simulated numerical provider.
fn prove_late_nan(context: &Context<'_>, failed: &Rc<Cell<bool>>, lease: &QsaInputLease<'_, '_, '_>) {
    let mut bytes = matrix_bytes(128, 5);
    let end = bytes.len();
    bytes[end - 2..].copy_from_slice(&0x7fc1u16.to_le_bytes());
    let matrix = bytes_upload(context, &bytes);
    let charged = context.allocated_bytes();
    assert_eq!(project_input_numeric(context, &matrix, bf16_layout(128), lease).err(), Some(Error::NonFinite));
    assert_eq!(context.allocated_bytes(), charged);
    assert!(!failed.get());
    matrix.release().unwrap();
    let matrix = bytes_upload(context, &[0; 2]);
    let charged = context.allocated_bytes();
    assert_eq!(project_input_numeric(context, &matrix, bf16_layout(128), lease).err(), Some(Error::InvalidDimension));
    assert_eq!(context.allocated_bytes(), charged);
    matrix.release().unwrap();
}

/// A later lease overwrites the slot; the explicit sticky flag refuses everything after it and fails the close.
fn prove_sticky_close(
    context: &Context<'_>,
    binding: &BindingIdentity,
    (scratch, failed): (&RefCell<QsaInputScratch<'_>>, &Rc<Cell<bool>>),
    input: &[f32],
) {
    let replacement = vec![-0.0625; 2560];
    let lease = QsaInputScratch::lease(scratch.borrow_mut(), binding, context, 7, &replacement).unwrap();
    let claim = LeaseClaim { binding, context, layer: 7, source: &replacement };
    assert!(lease.buffer(&claim, QsaMatrixRole::IndexQ).is_ok());
    let mut overwritten = vec![0; INPUT_BYTES];
    lease.activation(context, 2560).unwrap().copy_to(&mut overwritten).unwrap();
    assert_eq!(overwritten, (-0.0625_f32).to_le_bytes().repeat(2560));
    lease.failure_flag().set(true); // Exercise explicit sticky policy, not an injected CUDA fault.
    assert_eq!(lease.activation(context, 2560).err(), Some(Error::CudaExecution));
    drop(lease);
    assert_eq!(scratch.borrow().uploads, 4);
    assert_eq!(
        QsaInputScratch::lease(scratch.borrow_mut(), binding, context, 7, input).err(),
        Some(Error::CudaExecution)
    );
    assert!(failed.get());
}
