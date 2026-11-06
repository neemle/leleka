//! Moved out of the parent module by STRA-338: fn vector_bounds, fn vector_error, fn vector_poison_refusals, fn vector_expected, fn vector_success, fn vector_second_context ....

#[allow(unused_imports)]
use super::*;

pub(super) fn vector_bounds(device: &leleka_cuda_driver::Device<'_>, f: &mut VectorFixture<'_>) {
    use leleka_cuda_driver::Error;
    let foreign = device.create_context(f.bytes * 3).unwrap();
    let foreign_input = foreign.allocate(f.bytes).unwrap();
    let short = f.context.allocate(4).unwrap();
    let odd = f.context.allocate(3).unwrap();
    let mut odd_out = f.context.allocate(3).unwrap();
    let before = trace().len();
    assert!(matches!(
        f.context.vector_add_f32(&foreign_input, &f.b, &mut f.out),
        Err(Error::ContextMismatch)
    ));
    assert!(f.context.vector_add_f32(&f.a, &short, &mut f.out).is_err());
    assert!(f.context.vector_add_f32(&odd, &odd, &mut odd_out).is_err());
    assert_eq!(trace().len(), before, "validation before ABI mutation");
    drop((foreign_input, short, odd, odd_out));
    foreign.close().unwrap();
}
pub(super) fn vector_error(case: &str, error: leleka_cuda_driver::Error) {
    use leleka_cuda_driver::Error;
    let expected = VECTOR_ERRORS
        .iter()
        .find(|r| r.0 == case)
        .map(|r| r.1)
        .unwrap_or(&[]);
    assert_eq!(
        cuda_errors(&error),
        expected.iter().map(|&s| (s, 700)).collect::<Vec<_>>()
    );
    if case == "vector_null_load" {
        assert!(matches!(
            error,
            Error::InvalidDriverValue("cuModuleLoadData")
        ));
    }
    if case == "vector_null_function" {
        assert!(matches!(
            error,
            Error::InvalidDriverValue("cuModuleGetFunction")
        ));
    }
    if case == "vector_wrong_pop" {
        assert_eq!(error, Error::UnexpectedContext);
    }
}
pub(super) fn vector_poison_refusals(f: &mut VectorFixture<'_>) {
    use leleka_cuda_driver::Error;
    let before = trace().len();
    assert!(vector_call(f).is_err());
    assert_eq!(
        f.context.matvec_f32(&f.a, &f.b, &mut f.out, 1, f.count),
        Err(Error::ContextPoisoned)
    );
    assert!(f.context.allocate(4).is_err());
    assert!(f.a.copy_from(&f32_bytes(&f.av)).is_err());
    assert!(f.context.synchronize().is_err());
    assert_eq!(trace().len(), before, "poison admits zero native work");
    let churn: Vec<_> = (0..1024).map(|_| Box::new([0xdeadbeefu64; 8])).collect();
    std::hint::black_box(churn);
}
pub(super) fn vector_expected(f: &VectorFixture<'_>) -> Vec<u32> {
    f.av.iter()
        .zip(if f.case == "vector_same_input" {
            &f.av
        } else {
            &f.bv
        })
        .map(|(a, b)| (a + b).to_bits())
        .collect()
}
pub(super) fn vector_success(device: &leleka_cuda_driver::Device<'_>, f: &mut VectorFixture<'_>) {
    if f.case == "vector_cache" {
        vector_call(f).unwrap();
    }
    let mut output = vec![0; f.bytes];
    f.out.copy_to(&mut output).unwrap();
    let actual: Vec<_> = output
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| u32::from_ne_bytes(*v))
        .collect();
    assert_eq!(
        actual,
        vector_expected(f),
        "independent exact finite f32 reference"
    );
    let mut unchanged = vec![0; f.bytes];
    f.a.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, f32_bytes(&f.av));
    f.b.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, f32_bytes(&f.bv));
    if f.case == "vector_contexts" {
        vector_second_context(device, f, &mut output);
    }
}
pub(super) fn vector_second_context(
    device: &leleka_cuda_driver::Device<'_>,
    f: &VectorFixture<'_>,
    output: &mut [u8],
) {
    let second = device.create_context(f.bytes * 3).unwrap();
    let mut x = second.allocate(f.bytes).unwrap();
    let mut y = second.allocate(f.bytes).unwrap();
    let mut z = second.allocate(f.bytes).unwrap();
    x.copy_from(&f32_bytes(&f.av)).unwrap();
    y.copy_from(&f32_bytes(&f.bv)).unwrap();
    second.vector_add_f32(&x, &y, &mut z).unwrap();
    z.copy_to(output).unwrap();
    assert_eq!(
        output,
        f32_bytes(
            &f.av
                .iter()
                .zip(&f.bv)
                .map(|(a, b)| a + b)
                .collect::<Vec<_>>()
        )
    );
    drop((x, y, z));
    second.close().unwrap();
}
pub(super) fn vector_close(case: &str, closed: leleka_cuda_driver::Result<()>) {
    let operation = match case {
        "vector_unload" => Some("cuModuleUnload"),
        "vector_close_pop" => Some("cuCtxPopCurrent_v2"),
        "vector_close_destroy" => Some("cuCtxDestroy_v2"),
        _ => None,
    };
    if let Some(operation) = operation {
        assert_eq!(cuda_errors(&closed.unwrap_err()), vec![(operation, 700)]);
    } else {
        closed.unwrap();
    }
}
pub(super) fn vector_trace(case: &str, count: usize, rows: &[Row]) {
    assert!(!rows.iter().any(|r| {
        [
            "unsafe_pending_free",
            "unsafe_pending_unload",
            "stack_arguments",
        ]
        .contains(&r.stage.as_str())
    }));
    vector_cache_trace(case, count, rows);
    vector_launch_sync(rows);
    vector_fault_trace(case, count, rows);
    vector_module_context_trace(rows);
    if case != "vector_close_destroy" {
        let last = rows
            .iter()
            .rev()
            .find(|r| r.stage == "destroy" && r.code == 0)
            .unwrap();
        assert_eq!(last.current, 0x11);
        assert_eq!(last.live, 0);
        assert_eq!(last.charged, 0);
    }
}
pub(super) fn vector_cache_trace(case: &str, count: usize, rows: &[Row]) {
    let modules = if case == "vector_contexts" { 2 } else { 1 };
    if !["vector_load", "vector_null_load", "vector_push"].contains(&case) {
        assert_eq!(
            rows.iter()
                .filter(|r| r.stage == "load" && r.code == 0)
                .count(),
            modules
        );
    }
    if !VECTOR_EXECUTION_FAILURES.contains(&case) {
        vector_successful_cache_trace(case, count, rows, modules);
    }
}
pub(super) fn vector_successful_cache_trace(case: &str, count: usize, rows: &[Row], modules: usize) {
    assert_eq!(
        rows.iter()
            .filter(|r| r.stage == "lookup" && r.code == 0)
            .count(),
        modules
    );
    let launches = if ["vector_cache", "vector_contexts"].contains(&case) {
        2
    } else {
        1
    };
    assert_eq!(
        rows.iter().filter(|r| r.stage == "launch").count(),
        launches
    );
    assert!(
        rows.iter()
            .filter(|r| r.stage == "geometry")
            .all(|r| r.bytes == count.div_ceil(128))
    );
    assert!(
        rows.iter()
            .filter(|r| r.stage == "arguments")
            .all(|r| r.bytes == count)
    );
}
pub(super) fn vector_launch_sync(rows: &[Row]) {
    for (i, row) in rows.iter().enumerate().filter(|(_, r)| r.stage == "launch") {
        assert!(
            rows[i + 1..]
                .iter()
                .take_while(|r| r.stage != "pop")
                .any(|r| r.stage == "sync"),
            "mandatory sync after any launch attempt"
        );
        assert!([0, 700].contains(&row.code));
    }
}
pub(super) fn vector_fault_trace(case: &str, count: usize, rows: &[Row]) {
    if [
        "vector_sync",
        "vector_launch_sync",
        "vector_launch_sync_pop",
    ]
    .contains(&case)
    {
        assert_eq!(rows.iter().filter(|r| r.stage == "unload").count(), 0);
        assert!(
            rows.iter()
                .any(|r| r.stage == "pending_launch" && r.bytes == count)
        );
    }
    if ["vector_unload", "vector_lookup_unload"].contains(&case) {
        assert_eq!(
            rows.iter().filter(|r| r.stage == "unload").count(),
            1,
            "failed handle consumed once"
        );
    }
}
