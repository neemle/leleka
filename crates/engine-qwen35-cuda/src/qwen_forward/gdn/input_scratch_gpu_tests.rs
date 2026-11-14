//! New per-layer input lease parity; synthetic component, never ModelBinding.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::{
    BindingIdentity, Context, DeviceBuffer, Error, GdnInputLease, GdnInputScratch, GdnMatrixKind, GdnMatrixLayout,
    GdnMatrixRole, LeaseClaim, allocate, dispatch_projection, download, input_scratch, project_retained, upload,
};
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

type Scratch<'c> = RefCell<GdnInputScratch<'c>>;

// One finite input (zero or ramp): the lease serves all four legacy projections byte for byte.
fn finite_case<'c>(context: &'c Context<'c>, scratch: &Scratch<'c>, binding: &BindingIdentity, zero: bool) {
    let input: Vec<f32> = (0..2560)
        .map(|i| if zero { if i % 2 == 0 { -0.0 } else { 0.0 } } else { (i % 17) as f32 / 64. - 8. / 64. })
        .collect();
    let source_bits: Vec<u32> = input.iter().map(|v| v.to_bits()).collect();
    let lease = GdnInputScratch::lease(scratch.borrow_mut(), binding, context, 0, &input).unwrap();
    assert!(scratch.try_borrow_mut().is_err()); // Actual exclusive RefCell lease.
    for (role, rows, seed) in [
        (GdnMatrixRole::Qkv, 10240, 0),
        (GdnMatrixRole::Alpha, 48, 1),
        (GdnMatrixRole::Beta, 48, 2),
        (GdnMatrixRole::Z, 6144, 3),
    ] {
        projection_pair(context, binding, &lease, &input, (role, rows, seed));
        println!("GDN_INPUT PAIR role={role:?} zero={zero} exact_words={rows}");
    }
    assert_eq!(input.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), source_bits);
    drop(lease);
    assert_eq!(scratch.borrow().uploads, if zero { 2 } else { 1 });
    assert_eq!(context.allocated_bytes(), INPUT_BYTES);
}

fn projection_pair<'c>(
    context: &'c Context<'c>,
    binding: &BindingIdentity,
    lease: &GdnInputLease<'_, '_, 'c>,
    input: &[f32],
    (role, rows, seed): (GdnMatrixRole, usize, usize),
) {
    let bytes = matrix_bytes(rows, seed);
    let matrix = bytes_upload(context, &bytes);
    let fresh = upload(context, input).unwrap();
    let mut output = allocate(context, rows).unwrap();
    let layout = GdnMatrixLayout { kind: GdnMatrixKind::Bf16, columns: 2560, rows };
    dispatch_projection(context, &matrix, &fresh, &mut output, layout).unwrap();
    let expected = download(&output, rows).unwrap();
    output.release().unwrap();
    fresh.release().unwrap();
    let charged = context.allocated_bytes();
    let admitted = lease.buffer(&LeaseClaim { binding, context, layer: 0, source: input }, role).unwrap();
    let mut retained_input = vec![0; INPUT_BYTES];
    admitted.copy_to(&mut retained_input).unwrap();
    assert_eq!(retained_input, input.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let actual = project_retained(context, &matrix, layout, lease).unwrap();
    exact(&actual, &expected);
    assert_eq!(context.allocated_bytes(), charged);
    let mut unchanged = vec![0; bytes.len()];
    matrix.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, bytes);
    matrix.release().unwrap();
}

// Lease refusals: a rival tag, a foreign context, a bad layer, a malformed or short source.
fn lease_refusals<'c>(
    scratch: &Scratch<'c>,
    (binding, rival): (&BindingIdentity, &BindingIdentity),
    (context, foreign): (&'c Context<'c>, &Context<'_>),
    input: &[f32],
) {
    for (candidate_binding, candidate_context, layer, expected) in [
        (rival, context, 0, Error::IdentityMismatch),
        (binding, foreign, 0, Error::IdentityMismatch),
        (binding, context, 48, Error::InvalidLayer),
    ] {
        assert_eq!(
            GdnInputScratch::lease(scratch.borrow_mut(), candidate_binding, candidate_context, layer, input).err(),
            Some(expected)
        );
    }
    let mut malformed = input.to_vec();
    malformed[2559] = f32::from_bits(0x7fc00001);
    assert_eq!(
        GdnInputScratch::lease(scratch.borrow_mut(), binding, context, 0, &malformed).err(),
        Some(Error::NonFinite)
    );
    assert_eq!(
        GdnInputScratch::lease(scratch.borrow_mut(), binding, context, 0, &input[..2559]).err(),
        Some(Error::InvalidDimension)
    );
}

// Buffer admission refusals of a live lease: tag, context, layer, source identity and role.
fn buffer_refusals<'c>(
    lease: &GdnInputLease<'_, '_, 'c>,
    (binding, rival): (&BindingIdentity, &BindingIdentity),
    (context, foreign): (&'c Context<'c>, &Context<'_>),
    input: &[f32],
) {
    let copy = input.to_vec();
    for (candidate_binding, candidate_context, layer, role, source, expected) in [
        (rival, context, 0, GdnMatrixRole::Qkv, input, Error::IdentityMismatch),
        (binding, foreign, 0, GdnMatrixRole::Qkv, input, Error::IdentityMismatch),
        (binding, context, 1, GdnMatrixRole::Qkv, input, Error::IdentityMismatch),
        (binding, context, 0, GdnMatrixRole::Qkv, copy.as_slice(), Error::IdentityMismatch),
        (binding, context, 0, GdnMatrixRole::Out, input, Error::InvalidDimension),
    ] {
        let claim = LeaseClaim { binding: candidate_binding, context: candidate_context, layer, source };
        assert_eq!(lease.buffer(&claim, role).err(), Some(expected));
    }
    assert_eq!(lease.activation(context, 6144).err(), Some(Error::InvalidDimension));
}

// A completed late NaN is withheld and output freed, while the finite
// original input slot remains valid. No simulated numerical provider.
fn projection_refusals<'c>(context: &'c Context<'c>, lease: &GdnInputLease<'_, '_, 'c>, failed: &Cell<bool>) {
    let mut bytes = matrix_bytes(48, 4);
    let end = bytes.len();
    bytes[end - 2..].copy_from_slice(&0x7fc1u16.to_le_bytes());
    let matrix = bytes_upload(context, &bytes);
    let charged = context.allocated_bytes();
    let layout = GdnMatrixLayout { kind: GdnMatrixKind::Bf16, columns: 2560, rows: 48 };
    assert_eq!(project_retained(context, &matrix, layout, lease).err(), Some(Error::NonFinite));
    assert_eq!(context.allocated_bytes(), charged);
    assert!(!failed.get());
    matrix.release().unwrap();
    let matrix = bytes_upload(context, &[0; 2]);
    let charged = context.allocated_bytes();
    assert_eq!(project_retained(context, &matrix, layout, lease).err(), Some(Error::InvalidDimension));
    assert_eq!(context.allocated_bytes(), charged);
    matrix.release().unwrap();
}

// The explicit sticky policy: a poisoned lease makes the whole actor cache refuse later leases.
fn sticky_policy<'c>(
    scratch: &Scratch<'c>,
    (binding, failed): (&BindingIdentity, &Cell<bool>),
    context: &'c Context<'c>,
    input: &[f32],
) {
    let lease = GdnInputScratch::lease(scratch.borrow_mut(), binding, context, 1, input).unwrap();
    assert!(lease.buffer(&LeaseClaim { binding, context, layer: 1, source: input }, GdnMatrixRole::Z).is_ok());
    lease.poison(); // Exercise explicit sticky policy, not an injected CUDA fault.
    assert_eq!(lease.activation(context, 2560).err(), Some(Error::CudaExecution));
    drop(lease);
    assert_eq!(scratch.borrow().uploads, 4);
    assert_eq!(
        GdnInputScratch::lease(scratch.borrow_mut(), binding, context, 1, input).err(),
        Some(Error::CudaExecution)
    );
    assert!(failed.get());
}

fn close_contexts(context: Context<'_>, foreign: Context<'_>) {
    context.synchronize().unwrap();
    context.close().unwrap();
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
}

// One byte below the scratch plus the mandatory reserve refuses the whole actor scratch.
fn small_budget_refusal(device: &leleka_cuda_driver::Device<'_>, binding: BindingIdentity) {
    let small = device.create_context(128 * 1024 * 1024 + INPUT_BYTES - 1).unwrap();
    assert_eq!(GdnInputScratch::new(binding, &small, Rc::new(Cell::new(false))).err(), Some(Error::InputAllocation));
    assert_eq!(small.allocated_bytes(), 0);
    small.close().unwrap();
}

#[test]
#[ignore = "root schedules one changed GDN input scratch proof"]
fn one_input_upload_matches_four_legacy_projections_and_preserves_lease_guards() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(160 * 1024 * 1024).unwrap();
    let binding = BindingIdentity::test_identity(); // Tag only, no artifact capability.
    let failed = Rc::new(Cell::new(false));
    let scratch = RefCell::new(GdnInputScratch::new(binding.clone(), &context, failed.clone()).unwrap());
    assert_eq!(context.allocated_bytes(), INPUT_BYTES);
    for zero in [false, true] {
        finite_case(&context, &scratch, &binding, zero);
    }
    let foreign = device.create_context(160 * 1024 * 1024).unwrap();
    let input = vec![0.125; 2560];
    let rival = BindingIdentity::test_identity();
    lease_refusals(&scratch, (&binding, &rival), (&context, &foreign), &input);
    assert_eq!(scratch.borrow().uploads, 2);
    let lease = GdnInputScratch::lease(scratch.borrow_mut(), &binding, &context, 0, &input).unwrap();
    buffer_refusals(&lease, (&binding, &rival), (&context, &foreign), &input);
    projection_refusals(&context, &lease, &failed);
    drop(lease); // Abort releases exclusive ownership without releasing actor slot.
    assert_eq!(scratch.borrow().uploads, 3);
    sticky_policy(&scratch, (&binding, &failed), &context, &input);
    assert_eq!(scratch.into_inner().close(), Err(Error::CudaExecution));
    assert!(failed.get());
    assert_eq!(context.allocated_bytes(), 0);
    close_contexts(context, foreign);
    small_budget_refusal(&device, binding);
    println!("GDN_INPUT COMPLETE exact_words=32960 finite_leases=2 guard_refusals=17 uploads=4 allocated=0");
}
