//! Moved out of the parent module by STRA-338: fn check_matvec_lengths, fn check_matvec_bad_length, fn check_matvec_error, fn matvec_poison_refusals, fn release_poisoned_fixture, fn check_poison_trace ....

#[allow(unused_imports)]
use super::*;

pub(super) fn check_matvec_lengths(f: &mut MatvecFixture<'_>) {
    for slot in 0..3 {
        let exact = [f.a.len(), f.b.len(), f.out.len()][slot];
        for bytes in [exact - 1, exact + 1, exact + 4] {
            check_matvec_bad_length(f, slot, bytes);
        }
    }
}
pub(super) fn check_matvec_bad_length(f: &mut MatvecFixture<'_>, slot: usize, bytes: usize) {
    let mut bad = f.context.allocate(bytes).unwrap();
    let before = trace().len();
    let charged = f.context.allocated_bytes();
    let error = match slot {
        0 => f
            .context
            .matvec_f32(&bad, &f.b, &mut f.out, f.rows, f.columns),
        1 => f
            .context
            .matvec_f32(&f.a, &bad, &mut f.out, f.rows, f.columns),
        _ => f
            .context
            .matvec_f32(&f.a, &f.b, &mut bad, f.rows, f.columns),
    };
    assert_eq!(error, Err(leleka_cuda_driver::Error::InvalidMatvecShape));
    assert_eq!(trace().len(), before);
    assert_eq!(f.context.allocated_bytes(), charged);
}
pub(super) fn check_matvec_error(case: &str, error: leleka_cuda_driver::Error) {
    use leleka_cuda_driver::Error;
    let expected = MATVEC_ERRORS
        .iter()
        .find(|r| r.0 == case)
        .map(|r| r.1)
        .unwrap_or(&[]);
    assert_eq!(
        cuda_errors(&error),
        expected.iter().map(|&s| (s, 700)).collect::<Vec<_>>()
    );
    match case {
        "matvec_null_load" => assert_eq!(error, Error::InvalidDriverValue("cuModuleLoadData")),
        "matvec_null_function" => {
            assert_eq!(error, Error::InvalidDriverValue("cuModuleGetFunction"))
        }
        "matvec_wrong_pop" => assert_eq!(error, Error::UnexpectedContext),
        _ => (),
    }
}
pub(super) fn matvec_poison_refusals(f: &mut MatvecFixture<'_>) {
    use leleka_cuda_driver::Error;
    let before = trace().len();
    assert_eq!(matvec_call(f), Err(Error::ContextPoisoned));
    assert_eq!(
        f.context.vector_add_f32(&f.a, &f.b, &mut f.out),
        Err(Error::ContextPoisoned)
    );
    assert!(matches!(f.context.allocate(4), Err(Error::ContextPoisoned)));
    assert_eq!(
        f.a.copy_from(&f32_bytes(&f.matrix)),
        Err(Error::ContextPoisoned)
    );
    assert_eq!(
        f.b.copy_to(&mut vec![0; f.columns * 4]),
        Err(Error::ContextPoisoned)
    );
    assert_eq!(f.context.synchronize(), Err(Error::ContextPoisoned));
    assert_eq!(trace().len(), before);
}
pub(super) fn release_poisoned_fixture(f: MatvecFixture<'_>) {
    let churn: Vec<_> = (0..2048).map(|_| Box::new([0xdeadbeefu64; 8])).collect();
    std::hint::black_box(&churn);
    let before = trace().len();
    let poison = Err(leleka_cuda_driver::Error::ContextPoisoned);
    assert_eq!(f.a.release(), poison);
    assert_eq!(f.b.release(), poison);
    assert_eq!(f.out.release(), poison);
    assert_eq!(trace().len(), before);
}
pub(super) fn check_poison_trace(case: &str) {
    let rows = trace();
    assert!(!rows.iter().any(|r| r.stage == "free"));
    assert_eq!(
        rows.iter().filter(|r| r.stage == "unload").count(),
        usize::from(case == "matvec_lookup_unload")
    );
    if case.contains("sync") {
        assert!(
            rows.iter()
                .any(|r| r.stage == "pending_matvec" && r.bytes == 3)
        );
    }
    check_launch_sync(&rows);
}
pub(super) fn matvec_success(device: &leleka_cuda_driver::Device<'_>, f: &mut MatvecFixture<'_>) {
    if f.case == "matvec_cache" {
        matvec_call(f).unwrap();
    }
    if f.case.contains("interleave") || f.case.starts_with("matvec_both_") {
        matvec_interleave(f);
    }
    let expected = matvec_oracle(
        &f.matrix,
        if f.case == "matvec_same_input" {
            &f.matrix
        } else {
            &f.vector
        },
    );
    let mut actual = vec![0; f.rows * 4];
    f.out.copy_to(&mut actual).unwrap();
    check_f32_output(&actual, &expected);
    let mut unchanged = vec![0; f.a.len()];
    f.a.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, f32_bytes(&f.matrix));
    let mut unchanged = vec![0; f.b.len()];
    f.b.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, f32_bytes(&f.vector));
    if f.case == "matvec_contexts" {
        matvec_second_context(device, f, &expected);
    }
}
pub(super) fn matvec_interleave(f: &mut MatvecFixture<'_>) {
    let mut add_out = f.context.allocate(f.rows * 4).unwrap();
    f.context
        .vector_add_f32(&f.out, &f.out, &mut add_out)
        .unwrap();
    matvec_call(f).unwrap();
    if f.case == "matvec_interleave_reverse" {
        f.context
            .vector_add_f32(&f.out, &f.out, &mut add_out)
            .unwrap();
    }
}
pub(super) fn matvec_second_context(
    device: &leleka_cuda_driver::Device<'_>,
    f: &MatvecFixture<'_>,
    expected: &[f32],
) {
    let second = device.create_context(65536).unwrap();
    let mut x = second.allocate(f.a.len()).unwrap();
    let mut y = second.allocate(f.b.len()).unwrap();
    let mut z = second.allocate(f.out.len()).unwrap();
    x.copy_from(&f32_bytes(&f.matrix)).unwrap();
    y.copy_from(&f32_bytes(&f.vector)).unwrap();
    second
        .matvec_f32(&x, &y, &mut z, f.rows, f.columns)
        .unwrap();
    let mut actual = vec![0; f.rows * 4];
    z.copy_to(&mut actual).unwrap();
    check_f32_output(&actual, expected);
    drop((x, y, z));
    second.close().unwrap();
}
pub(super) fn check_matvec_close(case: &str, closed: leleka_cuda_driver::Result<()>) {
    use leleka_cuda_driver::Error;
    let operation = if case.contains("unload") && case != "matvec_lookup_unload" {
        Some("cuModuleUnload")
    } else if case.contains("pop") && !case.contains("wrong") {
        Some("cuCtxPopCurrent_v2")
    } else if case.contains("push") && case != "matvec_push" {
        Some("cuCtxPushCurrent_v2")
    } else if case == "matvec_close_destroy" {
        Some("cuCtxDestroy_v2")
    } else {
        None
    };
    if case.contains("wrong_pop") {
        assert_eq!(closed, Err(Error::UnexpectedContext));
    } else if let Some(operation) = operation {
        let mut expected = vec![(operation, 700)];
        if case == "matvec_unload_destroy" {
            expected.push(("cuCtxDestroy_v2", 700));
        }
        assert_eq!(cuda_errors(&closed.unwrap_err()), expected);
    } else {
        closed.unwrap();
    }
}
pub(super) fn check_matvec_trace(case: &str, dimensions: (usize, usize)) {
    let rows = trace();
    check_launch_sync(&rows);
    if !MATVEC_EXECUTION_FAILURES.contains(&case) {
        check_matvec_cache_trace(case, dimensions, &rows);
    }
    if case.starts_with("matvec_both_") {
        check_matvec_both_cleanup(case, &rows);
    }
    if case.contains("interleave") {
        let order: Vec<_> = rows
            .iter()
            .filter(|r| ["unload_add", "unload_matvec"].contains(&r.stage.as_str()))
            .map(|r| r.stage.as_str())
            .collect();
        assert_eq!(order, ["unload_add", "unload_matvec"]);
    }
    if !["matvec_close_destroy", "matvec_unload_destroy"].contains(&case) {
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
pub(super) fn check_matvec_cache_trace(case: &str, (m, n): (usize, usize), rows: &[Row]) {
    let modules = if case == "matvec_contexts"
        || case.contains("interleave")
        || case.starts_with("matvec_both_")
    {
        2
    } else {
        1
    };
    assert_eq!(
        rows.iter()
            .filter(|r| r.stage == "load" && r.code == 0)
            .count(),
        modules
    );
    assert_eq!(
        rows.iter()
            .filter(|r| r.stage == "lookup" && r.code == 0)
            .count(),
        modules
    );
    check_matvec_geometry((m, n), rows);
    let launches = matvec_launch_count(case);
    assert_eq!(
        rows.iter().filter(|r| r.stage == "launch").count(),
        launches
    );
}
