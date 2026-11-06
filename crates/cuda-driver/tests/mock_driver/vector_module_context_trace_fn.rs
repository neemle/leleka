//! Moved out of the parent module by STRA-338: fn vector_module_context_trace, fn f32_bytes, fn rounded_product, fn rounded_add, fn matvec_oracle, fn check_f32_output ....

#[allow(unused_imports)]
use super::*;

pub(super) fn vector_module_context_trace(rows: &[Row]) {
    for stage in ["load", "lookup", "unload", "launch"] {
        for row in rows.iter().filter(|r| r.stage == stage && r.code == 0) {
            assert!([0x22, 0x23].contains(&row.current));
            assert_eq!(row.depth, 1);
        }
    }
}

pub(super) fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
#[inline(never)]
pub(super) fn rounded_product(a: f32, b: f32) -> f32 {
    std::hint::black_box(a * b)
}
#[inline(never)]
pub(super) fn rounded_add(a: f32, b: f32) -> f32 {
    std::hint::black_box(a + b)
}
// Independent ascending binary32 oracle. Separate non-inlined operations
// publish f32 results, preventing multiplication from contracting into addition.
// Zero finite-bit tolerance; NaN payload/sign are intentionally unspecified.
pub(super) fn matvec_oracle(matrix: &[f32], vector: &[f32]) -> Vec<f32> {
    matrix
        .chunks_exact(vector.len())
        .map(|row| {
            row.iter()
                .zip(vector)
                .fold(0.0f32, |s, (&a, &b)| rounded_add(s, rounded_product(a, b)))
        })
        .collect()
}
pub(super) fn check_f32_output(bytes: &[u8], expected: &[f32]) {
    assert_eq!(bytes.len(), expected.len() * 4);
    for (actual, expected) in bytes.as_chunks::<4>().0.iter().zip(expected) {
        let actual = f32::from_ne_bytes(*actual);
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "zero finite-bit tolerance, including signed zero/infinity"
            );
        }
    }
}
pub(super) fn matvec_arithmetic() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    // These expected bits are recorded independently of mock/wrapper/PTX.
    assert_eq!(rounded_add(rounded_add(16777216.0, -16777216.0), 1.0), 1.0);
    assert_ne!(
        f32::from_bits(0x3f800001)
            .mul_add(f32::from_bits(0x3f7ffffe), -1.0)
            .to_bits(),
        0
    );
    for &(a, b, bits) in ARITHMETIC_FIXTURES {
        check_arithmetic_fixture(&device, a, b, bits);
    }
    assert_eq!(
        trace()
            .iter()
            .filter(|r| r.stage == "pending_matvec")
            .count(),
        13
    );
}
pub(super) fn check_arithmetic_fixture(
    device: &leleka_cuda_driver::Device<'_>,
    a: &[u32],
    b: &[u32],
    bits: u32,
) {
    let matrix: Vec<_> = a.iter().map(|&v| f32::from_bits(v)).collect();
    let vector: Vec<_> = b.iter().map(|&v| f32::from_bits(v)).collect();
    let expected = matvec_oracle(&matrix, &vector);
    if f32::from_bits(bits).is_nan() {
        assert!(expected[0].is_nan());
    } else {
        assert_eq!(expected[0].to_bits(), bits, "recorded recurrence fixture");
    }
    let budget = (matrix.len() + vector.len() + 1) * 4;
    let context = device.create_context(budget).unwrap();
    let mut a = context.allocate(matrix.len() * 4).unwrap();
    let mut b = context.allocate(vector.len() * 4).unwrap();
    let mut out = context.allocate(4).unwrap();
    a.copy_from(&f32_bytes(&matrix)).unwrap();
    b.copy_from(&f32_bytes(&vector)).unwrap();
    context
        .matvec_f32(&a, &b, &mut out, 1, vector.len())
        .unwrap();
    let mut bytes = [0u8; 4];
    out.copy_to(&mut bytes).unwrap();
    check_f32_output(&bytes, &expected);
    drop((a, b, out));
    context.close().unwrap();
}
pub(super) fn matvec_rows(case: &str) -> usize {
    if case == "matvec_same_input" {
        1
    } else {
        case.strip_prefix("matvec_").unwrap().parse().unwrap_or(129)
    }
}
pub(super) fn matvec_fixture<'a>(
    context: &'a leleka_cuda_driver::Context<'a>,
    case: &'a str,
) -> MatvecFixture<'a> {
    let rows = matvec_rows(case);
    let columns = if case == "matvec_n1" { 1 } else { 3 };
    let matrix: Vec<_> = (0..rows * columns)
        .map(|i| (i as i32 % 37 - 18) as f32 * 0.25)
        .collect();
    let vector: Vec<_> = (0..columns).map(|i| (i as f32 + 1.0) * 0.5).collect();
    let mut a = context.allocate(rows * columns * 4).unwrap();
    let mut b = context.allocate(columns * 4).unwrap();
    let out = context.allocate(rows * 4).unwrap();
    a.copy_from(&f32_bytes(&matrix)).unwrap();
    b.copy_from(&f32_bytes(&vector)).unwrap();
    MatvecFixture {
        context,
        case,
        a,
        b,
        out,
        matrix,
        vector,
        rows,
        columns,
    }
}
pub(super) fn matvec_call(f: &mut MatvecFixture<'_>) -> leleka_cuda_driver::Result<()> {
    f.context.matvec_f32(
        &f.a,
        if f.case == "matvec_same_input" {
            &f.a
        } else {
            &f.b
        },
        &mut f.out,
        f.rows,
        f.columns,
    )
}
pub(super) fn matvec_child(case: &str) {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(65536).unwrap();
    let mut f = matvec_fixture(&context, case);
    if case == "matvec_bounds" {
        matvec_bounds(&device, &mut f);
    }
    let result = matvec_call(&mut f);
    if MATVEC_EXECUTION_FAILURES.contains(&case) {
        check_matvec_error(case, result.unwrap_err());
    } else {
        result.unwrap();
        matvec_success(&device, &mut f);
    }
    if MATVEC_POISON.contains(&case) {
        matvec_poison_refusals(&mut f);
        release_poisoned_fixture(f);
        context.close().unwrap();
        check_poison_trace(case);
        return;
    }
    let dimensions = (f.rows, f.columns);
    drop(f);
    check_matvec_close(case, context.close());
    check_matvec_trace(case, dimensions);
}
pub(super) fn matvec_bounds(device: &leleka_cuda_driver::Device<'_>, f: &mut MatvecFixture<'_>) {
    f.out.copy_from(&vec![0x99; f.rows * 4]).unwrap();
    check_matvec_dimensions(f);
    check_matvec_foreign(device, f);
    check_matvec_lengths(f);
    assert!(!trace().iter().any(|r| r.stage == "load"));
    let mut untouched = vec![0; f.rows * 4];
    f.out.copy_to(&mut untouched).unwrap();
    assert_eq!(untouched, vec![0x99; f.rows * 4]);
}
pub(super) fn check_matvec_dimensions(f: &mut MatvecFixture<'_>) {
    let before = trace().len();
    let charged = f.context.allocated_bytes();
    let dimensions = [
        (0, f.columns),
        (f.rows, 0),
        (u32::MAX as usize + 1, f.columns),
        (f.rows, u32::MAX as usize + 1),
        (usize::MAX, usize::MAX),
        (1, f.columns),
        (f.rows, 1),
    ];
    for (m, n) in dimensions {
        assert!(f.context.matvec_f32(&f.a, &f.b, &mut f.out, m, n).is_err());
    }
    assert_eq!(trace().len(), before);
    assert_eq!(f.context.allocated_bytes(), charged);
}
pub(super) fn check_matvec_foreign(device: &leleka_cuda_driver::Device<'_>, f: &mut MatvecFixture<'_>) {
    use leleka_cuda_driver::Error;
    let foreign = device.create_context(65536).unwrap();
    let a = foreign.allocate(f.a.len()).unwrap();
    let b = foreign.allocate(f.b.len()).unwrap();
    let mut out = foreign.allocate(f.out.len()).unwrap();
    let before = trace().len();
    assert_eq!(
        f.context
            .matvec_f32(&a, &f.b, &mut f.out, f.rows, f.columns),
        Err(Error::ContextMismatch)
    );
    assert_eq!(
        f.context
            .matvec_f32(&f.a, &b, &mut f.out, f.rows, f.columns),
        Err(Error::ContextMismatch)
    );
    assert_eq!(
        f.context
            .matvec_f32(&f.a, &f.b, &mut out, f.rows, f.columns),
        Err(Error::ContextMismatch)
    );
    assert_eq!(trace().len(), before);
    drop((a, b, out));
    foreign.close().unwrap();
}
