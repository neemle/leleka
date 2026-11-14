//! Only the new actual attention-injection -> FFN GR ownership/transport seam.
//! Scalar host-roundtrip executes FIRST. No fabricated model/session proof.
use super::{
    BindingIdentity, Cell, Context, DeviceBuffer, Error, GrScratch, Rc, download_f32, inject_cached_cuda,
    inject_replace_residual, read_cached_cuda, replace_residual_buffer, upload_bf16, upload_f32,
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

type Scratch<'c> = RefCell<GrScratch<'c>>;
const COEFFICIENTS: [f32; 4] = [0.5, -0.25, 0., 1.];

// Signed zeros for the zero case, else the ramp.
fn zero_or_ramp(count: usize, zero: bool, ramp: impl Fn(usize) -> f32) -> Vec<f32> {
    (0..count).map(|i| if zero { if i % 2 == 0 { -0.0 } else { 0.0 } } else { ramp(i) }).collect()
}

// One finite case: the retained handoff equals the original host roundtrip and feeds the same FFN read.
fn handoff_pair<'c>(
    context: &'c Context<'c>,
    (identity, scratch): (&BindingIdentity, &Scratch<'c>),
    (matrices, charged, failed): (&Matrices<'c>, usize, &Cell<bool>),
    zero: bool,
) {
    let streams = zero_or_ramp(10240, zero, |i| (i % 19) as f32 / 64. - 9. / 64.);
    let block = zero_or_ramp(2560, zero, |i| (i % 13) as f32 / 128. - 6. / 128.);
    let mut lease = scratch.borrow_mut();
    // Original qualified producer FIRST, with the original extra upload.
    lease.write(identity, context, &streams).unwrap();
    let reference = inject_cached_cuda(context, &lease, &block, &COEFFICIENTS).unwrap();
    lease.write(identity, context, &reference).unwrap();
    let reference_ffn = read_cached_cuda(context, 1e-6, true, &lease, matrices.resident()).unwrap();
    assert_eq!(context.allocated_bytes(), charged);
    // SAME private numerical/ownership producer used by real new runtime.
    let candidate = inject_replace_residual(&mut lease, context, &streams, &block, &COEFFICIENTS).unwrap();
    exact(&reference, &candidate);
    exact(&reference, &download_f32(lease.buffer(context).unwrap(), 10240).unwrap());
    assert!(scratch.try_borrow_mut().is_err());
    // No scratch.write here: genuine candidate allocation feeds FFN GR.
    let candidate_ffn = read_cached_cuda(context, 1e-6, true, &lease, matrices.resident()).unwrap();
    exact(&reference_ffn.mixed, &candidate_ffn.mixed);
    exact(&reference_ffn.inject.unwrap(), &candidate_ffn.inject.unwrap());
    assert_eq!(context.allocated_bytes(), charged);
    assert!(!failed.get());
    drop(lease);
    println!("GR_HANDOFF PAIR zero={zero} host_residual_words=10240 ffn_words=2564 exact=true");
}

// The new producer's pre-mutation admission refusals only: short and non-finite streams, block and coefficients.
fn admission_refusals<'c>(
    lease: &mut GrScratch<'c>,
    context: &'c Context<'c>,
    (sentinel, charged, failed): (&[f32], usize, &Cell<bool>),
) {
    let streams = vec![0.125; 10240];
    let block = vec![0.0625; 2560];
    assert_eq!(
        inject_replace_residual(lease, context, &streams[..10239], &block, &COEFFICIENTS).err(),
        Some(Error::InvalidDimension)
    );
    assert_eq!(
        inject_replace_residual(lease, context, &streams, &block[..2559], &COEFFICIENTS).err(),
        Some(Error::InvalidDimension)
    );
    for bits in [0x7fc00001u32, 0x7f800000] {
        nonfinite_refusals(lease, context, bits);
    }
    exact(sentinel, &download_f32(lease.buffer(context).unwrap(), 10240).unwrap());
    assert_eq!(context.allocated_bytes(), charged);
    assert!(!failed.get());
}

// A non-finite word in the streams (three positions), the block or the coefficients is refused.
fn nonfinite_refusals<'c>(lease: &mut GrScratch<'c>, context: &'c Context<'c>, bits: u32) {
    let streams = vec![0.125; 10240];
    let block = vec![0.0625; 2560];
    for position in [0, 5120, 10239] {
        let mut malformed = streams.clone();
        malformed[position] = f32::from_bits(bits);
        assert_eq!(
            inject_replace_residual(lease, context, &malformed, &block, &COEFFICIENTS).err(),
            Some(Error::NonFinite)
        );
    }
    let mut malformed = block.clone();
    malformed[2559] = f32::from_bits(bits);
    assert_eq!(
        inject_replace_residual(lease, context, &streams, &malformed, &COEFFICIENTS).err(),
        Some(Error::NonFinite)
    );
    let mut malformed = COEFFICIENTS;
    malformed[3] = f32::from_bits(bits);
    assert_eq!(inject_replace_residual(lease, context, &streams, &block, &malformed).err(), Some(Error::NonFinite));
}

// Actual malformed allocation is withheld; old persistent bytes remain.
fn shape_move_refusal<'c>(lease: &mut GrScratch<'c>, context: &'c Context<'c>, sentinel: &[f32], charged: usize) {
    let mut malformed = Some(context.allocate(40956).unwrap());
    assert_eq!(replace_residual_buffer(&mut lease.residual, &mut malformed), Err(Error::InvalidDimension));
    assert_eq!(malformed.as_ref().unwrap().len(), 40956);
    exact(sentinel, &download_f32(lease.buffer(context).unwrap(), 10240).unwrap());
    malformed.take().unwrap().release().unwrap();
    drop(malformed);
    assert_eq!(context.allocated_bytes(), charged);
}

fn release_owners(matrices: Matrices<'_>, scratch: Scratch<'_>) {
    matrices.close();
    scratch.into_inner().close().unwrap();
}

#[test]
#[ignore = "root schedules only the new retained injection to FFN GR seam"]
fn retained_attention_injection_to_ffn_gr_matches_original_host_roundtrip() {
    assert_eq!(std::env::var("LELEKA_STRA169_RUN_GR_HANDOFF").as_deref(), Ok("yes"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(160 * 1024 * 1024).unwrap();
    // Identity tag for the actual scratch object; not a ModelBinding/session.
    let identity = BindingIdentity::test_identity();
    let failed = Rc::new(Cell::new(false));
    let scratch = RefCell::new(GrScratch::new_identity(identity.clone(), &context, failed.clone()).unwrap());
    let matrices = Matrices::new(&context);
    let charged = context.allocated_bytes();
    for zero in [false, true] {
        handoff_pair(&context, (&identity, &scratch), (&matrices, charged, &failed), zero);
    }
    let mut lease = scratch.borrow_mut();
    let sentinel = download_f32(lease.buffer(&context).unwrap(), 10240).unwrap();
    admission_refusals(&mut lease, &context, (&sentinel, charged, &failed));
    shape_move_refusal(&mut lease, &context, &sentinel, charged);
    drop(lease);
    release_owners(matrices, scratch);
    assert_eq!(context.allocated_bytes(), 0);
    context.synchronize().unwrap();
    context.close().unwrap();
    println!(
        "GR_HANDOFF COMPLETE exact_words=25608 finite_cases=2 pre_mutation_refusals=12 shape_move_refusal=1 \
         exclusive_lease=true allocated=0"
    );
}
