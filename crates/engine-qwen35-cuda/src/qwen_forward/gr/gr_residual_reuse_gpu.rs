//! New GR residual transport parity through actual private serving helpers.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::{
    BindingIdentity, Cell, Context, DeviceBuffer, Error, GrScratch, Rc, download_f32, inject_cached_cuda,
    read_cached_cuda, upload_bf16, upload_f32,
};
use leleka_cuda_driver::Driver;
use std::cell::RefCell;

struct Matrices<'ctx> {
    gamma: DeviceBuffer<'ctx>,
    down: DeviceBuffer<'ctx>,
    up: DeviceBuffer<'ctx>,
    inject: DeviceBuffer<'ctx>,
}
fn bf16(rows: usize, columns: usize, seed: usize) -> Vec<u16> {
    (0..rows)
        .flat_map(|row| {
            (0..columns).map(move |column| {
                let value = ((row + 3 * column + seed) % 17) as f32 / 4096. - 8. / 4096.;
                (value.to_bits() >> 16) as u16
            })
        })
        .collect()
}
impl<'ctx> Matrices<'ctx> {
    fn new(context: &'ctx Context<'_>) -> Self {
        Self {
            gamma: upload_f32(context, &[1.; 10240]).unwrap(),
            down: upload_bf16(context, &bf16(320, 10240, 0)).unwrap(),
            up: upload_bf16(context, &bf16(10240, 320, 1)).unwrap(),
            inject: upload_bf16(context, &bf16(4, 10240, 2)).unwrap(),
        }
    }
    fn resident(&self) -> [Option<&DeviceBuffer<'ctx>>; 4] {
        [Some(&self.gamma), Some(&self.down), Some(&self.up), Some(&self.inject)]
    }
    fn close(self) {
        for matrix in [self.inject, self.up, self.down, self.gamma] {
            matrix.release().unwrap();
        }
    }
}
fn exact(left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len());
    for (index, (left, right)) in left.iter().zip(right).enumerate() {
        assert!(left.is_finite() && right.is_finite());
        assert_eq!(left.to_bits(), right.to_bits(), "word{index}");
    }
}

fn original_trace(context: &Context<'_>, residual: &DeviceBuffer<'_>, matrices: &Matrices<'_>) -> Vec<Box<[f32]>> {
    // Original qualified source order, not a host exp/dot implementation.
    let mut xn = context.allocate(40960).unwrap();
    let mut down = context.allocate(1280).unwrap();
    let mut activated = context.allocate(1280).unwrap();
    let mut gates = context.allocate(40960).unwrap();
    let mut products = context.allocate(40960).unwrap();
    let mut mixed = context.allocate(10240).unwrap();
    let mut inject = context.allocate(16).unwrap();
    context.gr_norm_f32(residual, &matrices.gamma, 1e-6, &mut xn).unwrap();
    let mut trace = vec![download_f32(&xn, 10240).unwrap()];
    context.gr_down_projection_bf16_f32(&matrices.down, &xn, &mut down).unwrap();
    trace.push(download_f32(&down, 320).unwrap());
    context.gr_down_silu_hc_f32(&down, &mut activated).unwrap();
    trace.push(download_f32(&activated, 320).unwrap());
    context.gr_up_projection_bf16_f32(&matrices.up, &activated, &mut gates).unwrap();
    trace.push(download_f32(&gates, 10240).unwrap());
    context.gr_gate_mean_layer_fused_f32(&xn, &gates, &mut products, &mut mixed).unwrap();
    trace.push(download_f32(&products, 10240).unwrap());
    trace.push(download_f32(&mixed, 2560).unwrap());
    context.gr_inject_projection_bf16_f32(&matrices.inject, &xn, &mut inject).unwrap();
    trace.push(download_f32(&inject, 4).unwrap());
    for buffer in [inject, mixed, products, gates, activated, down, xn] {
        buffer.release().unwrap();
    }
    trace
}

fn original_inject(context: &Context<'_>, streams: &[f32], block: &[f32], inject: &[f32; 4]) -> Box<[f32]> {
    // Genuine previous stage re-uploaded the canonical host residual here.
    let residual = upload_f32(context, streams).unwrap();
    let block = upload_f32(context, block).unwrap();
    let inject = upload_f32(context, inject).unwrap();
    let mut output = context.allocate(40960).unwrap();
    context.gr_inject_residual_f32(&residual, &block, &inject, &mut output).unwrap();
    let values = download_f32(&output, 10240).unwrap();
    for buffer in [output, inject, block, residual] {
        buffer.release().unwrap();
    }
    values
}

type Scratch<'c> = RefCell<GrScratch<'c>>;

// Signed zeros for the zero case, else the ramp.
fn zero_or_ramp(count: usize, zero: bool, ramp: impl Fn(usize) -> f32) -> Vec<f32> {
    (0..count).map(|i| if zero { if i % 2 == 0 { -0.0 } else { 0.0 } } else { ramp(i) }).collect()
}

// The original chain's trace over a fresh upload of the streams, which is released again.
fn expected_trace<'c>(context: &'c Context<'c>, streams: &[f32], matrices: &Matrices<'c>) -> Vec<Box<[f32]>> {
    let old = upload_f32(context, streams).unwrap();
    let expected = original_trace(context, &old, matrices);
    old.release().unwrap();
    expected
}

// The original chain over the retained residual reproduces the trace of the fresh upload.
fn retained_trace_matches<'c>(
    context: &'c Context<'c>,
    retained: &DeviceBuffer<'c>,
    matrices: &Matrices<'c>,
    expected: &[Box<[f32]>],
) {
    let actual_trace = original_trace(context, retained, matrices);
    for (expected, actual) in expected.iter().zip(&actual_trace) {
        exact(actual, expected);
    }
}

// One finite case: the retained trace, read, injection and residual equal the original chain bit for bit.
fn finite_pair<'c>(
    context: &'c Context<'c>,
    (binding, scratch): (&BindingIdentity, &Scratch<'c>),
    (matrices, charged): (&Matrices<'c>, usize),
    zero: bool,
) {
    let streams = zero_or_ramp(10240, zero, |i| (i % 19) as f32 / 64. - 9. / 64.);
    let block = zero_or_ramp(2560, zero, |i| (i % 13) as f32 / 128. - 6. / 128.);
    let source_bits: Vec<u32> = streams.iter().map(|value| value.to_bits()).collect();
    let expected = expected_trace(context, &streams, matrices);
    let coefficients: [f32; 4] = expected[6].as_ref().try_into().unwrap();
    let expected_injected = original_inject(context, &streams, &block, &coefficients);
    assert_eq!(context.allocated_bytes(), charged);
    let mut lease = scratch.borrow_mut();
    lease.write(binding, context, &streams).unwrap();
    assert!(scratch.try_borrow_mut().is_err());
    retained_trace_matches(context, lease.buffer(context).unwrap(), matrices, &expected);
    let actual = read_cached_cuda(context, 1e-6, true, &lease, matrices.resident()).unwrap();
    exact(&actual.mixed, &expected[5]);
    exact(&actual.inject.unwrap(), &coefficients);
    let injected = inject_cached_cuda(context, &lease, &block, &coefficients).unwrap();
    exact(&injected, &expected_injected);
    exact(&download_f32(lease.buffer(context).unwrap(), 10240).unwrap(), &streams);
    assert_eq!(streams.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), source_bits);
    assert_eq!(context.allocated_bytes(), charged);
    drop(lease);
    println!("GR_RETAINED PAIR zero={zero} trace_words=33924 serving_read_words=2604 inject_words=10240 exact=true");
}

// Writes from a rival tag, a foreign context, a short or non-finite source are refused and leave the slot intact.
fn write_refusals<'c>(
    lease: &mut GrScratch<'c>,
    (context, foreign): (&'c Context<'c>, &Context<'_>),
    (binding, rival): (&BindingIdentity, &BindingIdentity),
    (streams, charged): (&[f32], usize),
) {
    let original = download_f32(lease.buffer(context).unwrap(), 10240).unwrap();
    assert_eq!(lease.write(rival, context, streams), Err(Error::IdentityMismatch));
    assert_eq!(lease.write(binding, foreign, streams), Err(Error::IdentityMismatch));
    assert_eq!(lease.write(binding, context, &streams[..10239]), Err(Error::InvalidDimension));
    for bits in [0x7fc00001u32, 0x7f800000] {
        let mut malformed = streams.to_vec();
        malformed[10239] = f32::from_bits(bits);
        assert_eq!(lease.write(binding, context, &malformed), Err(Error::NonFinite));
    }
    assert_eq!(lease.buffer(foreign).err(), Some(Error::IdentityMismatch));
    exact(&download_f32(lease.buffer(context).unwrap(), 10240).unwrap(), &original);
    assert_eq!(context.allocated_bytes(), charged);
}

// A missing weight is refused; a late actual kernel result must be withheld and every intermediate freed.
// Numerical refusal is not an ambiguous CUDA/context failure.
fn kernel_refusals<'c>(
    context: &'c Context<'c>,
    lease: &GrScratch<'c>,
    matrices: &mut Matrices<'c>,
    (failed, charged): (&Cell<bool>, usize),
) {
    let mut missing = matrices.resident();
    missing[0] = None;
    assert_eq!(read_cached_cuda(context, 1e-6, true, lease, missing).err(), Some(Error::IdentityMismatch));
    let mut gamma = vec![1.0f32; 10240];
    gamma[10239] = f32::from_bits(0x7fc00001);
    matrices.gamma.copy_from(&gamma.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    assert_eq!(read_cached_cuda(context, 1e-6, true, lease, matrices.resident()).err(), Some(Error::NonFinite));
    assert_eq!(context.allocated_bytes(), charged);
    assert!(!failed.get());
    matrices.gamma.copy_from(&[1.0f32.to_le_bytes(); 10240].concat()).unwrap();
    assert_eq!(inject_cached_cuda(context, lease, &[0.25; 2559], &[0.5; 4]).err(), Some(Error::InvalidDimension));
    let mut malformed_block = vec![0.25; 2560];
    malformed_block[2559] = f32::from_bits(0x7fc00001);
    assert_eq!(inject_cached_cuda(context, lease, &malformed_block, &[0.5; 4]).err(), Some(Error::NonFinite));
    assert_eq!(context.allocated_bytes(), charged);
    assert!(!failed.get());
}

// The explicit sticky policy: after it, reads and writes of the actor slot refuse.
fn sticky_policy<'c>(
    context: &'c Context<'c>,
    scratch: &Scratch<'c>,
    (binding, failed): (&BindingIdentity, &Cell<bool>),
    streams: &[f32],
) {
    let replacement = vec![-0.0625; 10240];
    let mut lease = scratch.borrow_mut();
    lease.write(binding, context, &replacement).unwrap();
    exact(&download_f32(lease.buffer(context).unwrap(), 10240).unwrap(), &replacement);
    failed.set(true); // Sticky policy only; no fake native failure injection.
    assert_eq!(lease.buffer(context).err(), Some(Error::CudaExecution));
    assert_eq!(lease.write(binding, context, streams), Err(Error::CudaExecution));
}

#[test]
#[ignore = "root schedules one changed GR residual retention proof"]
fn retained_residual_matches_original_read_inject_and_fences_abort_sticky_failure() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(160 * 1024 * 1024).unwrap();
    let binding = BindingIdentity::test_identity(); // Identity tag, not ModelBinding.
    let failed = Rc::new(Cell::new(false));
    let scratch = RefCell::new(GrScratch::new_identity(binding.clone(), &context, failed.clone()).unwrap());
    let mut matrices = Matrices::new(&context);
    let charged = context.allocated_bytes();
    for zero in [false, true] {
        finite_pair(&context, (&binding, &scratch), (&matrices, charged), zero);
    }
    let foreign = device.create_context(160 * 1024 * 1024).unwrap();
    let streams = vec![0.125; 10240];
    let rival = BindingIdentity::test_identity();
    let mut lease = scratch.borrow_mut();
    write_refusals(&mut lease, (&context, &foreign), (&binding, &rival), (&streams, charged));
    lease.write(&binding, &context, &streams).unwrap();
    kernel_refusals(&context, &lease, &mut matrices, (&failed, charged));
    drop(lease); // Abort releases actual exclusive slot ownership.
    sticky_policy(&context, &scratch, (&binding, &failed), &streams);
    matrices.close();
    assert_eq!(scratch.into_inner().close(), Err(Error::CudaExecution));
    assert!(failed.get());
    assert_eq!(context.allocated_bytes(), 0);
    close_contexts(context, foreign);
    small_budget_refusals(&device, binding);
    println!("GR_RETAINED COMPLETE exact_words=93536 finite_cases=2 guard_refusals=15 allocated=0");
}

fn close_contexts(context: Context<'_>, foreign: Context<'_>) {
    context.synchronize().unwrap();
    context.close().unwrap();
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
}

// One byte below the scratch plus the mandatory reserve, and an already failed flag, refuse the scratch.
fn small_budget_refusals(device: &leleka_cuda_driver::Device<'_>, binding: BindingIdentity) {
    let small = device.create_context(128 * 1024 * 1024 + 40960 - 1).unwrap();
    assert_eq!(
        GrScratch::new_identity(binding.clone(), &small, Rc::new(Cell::new(false))).err(),
        Some(Error::InputAllocation)
    );
    assert_eq!(GrScratch::new_identity(binding, &small, Rc::new(Cell::new(true))).err(), Some(Error::CudaExecution));
    assert_eq!(small.allocated_bytes(), 0);
    small.close().unwrap();
}
