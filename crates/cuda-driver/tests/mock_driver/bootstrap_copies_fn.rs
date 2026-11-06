//! Moved out of the parent module by STRA-338: fn bootstrap_copies, fn bootstrap_copy_errors, fn bootstrap_htod_fault, fn bootstrap_dtoh_fault, fn bootstrap_release, fn bootstrap_close ....

#[allow(unused_imports)]
use super::*;

pub(super) fn bootstrap_copies(
    context: &leleka_cuda_driver::Context<'_>,
    buffer: &mut leleka_cuda_driver::DeviceBuffer<'_>,
    case: &str,
) -> [u8; 8] {
    let mut input = [0, 1, 2, 3, 0xff, 0x80, 0x55, 0xaa];
    let mut output = [0x99; 8];
    if ["htod", "sync_htod", "htod_sync"].contains(&case) {
        bootstrap_htod_fault(context, buffer, case, &mut input);
    } else {
        buffer.copy_from(&input).unwrap();
        if ["dtoh", "sync_dtoh", "dtoh_sync"].contains(&case) {
            bootstrap_dtoh_fault(context, buffer, case, &mut output);
        } else {
            buffer.copy_to(&mut output).unwrap();
            assert_eq!(output, input);
        }
    }
    output
}
pub(super) fn bootstrap_copy_errors(case: &str, copy: &'static str) -> Vec<(&'static str, i32)> {
    if case.starts_with("sync_") {
        vec![("cuCtxSynchronize", 700)]
    } else if case.ends_with("_sync") {
        vec![(copy, 700), ("cuCtxSynchronize", 700)]
    } else {
        vec![(copy, 700)]
    }
}
pub(super) fn bootstrap_htod_fault(
    context: &leleka_cuda_driver::Context<'_>,
    buffer: &mut leleka_cuda_driver::DeviceBuffer<'_>,
    case: &str,
    input: &mut [u8; 8],
) {
    let error = buffer.copy_from(input).unwrap_err();
    assert_eq!(
        cuda_errors(&error),
        bootstrap_copy_errors(case, "cuMemcpyHtoD_v2"),
        "copy/completion errors retained in order"
    );
    input.fill(0);
    std::hint::black_box(*input);
    if ["sync_htod", "htod_sync"].contains(&case) {
        let before = trace().len();
        assert!(context.allocate(1).is_err());
        assert_eq!(trace().len(), before);
    }
}
pub(super) fn bootstrap_dtoh_fault(
    context: &leleka_cuda_driver::Context<'_>,
    buffer: &leleka_cuda_driver::DeviceBuffer<'_>,
    case: &str,
    output: &mut [u8; 8],
) {
    let error = buffer.copy_to(output).unwrap_err();
    assert_eq!(
        cuda_errors(&error),
        bootstrap_copy_errors(case, "cuMemcpyDtoH_v2"),
        "copy/completion errors retained in order"
    );
    assert_eq!(*output, [0x99; 8], "failed copy must not publish staging");
    if ["sync_dtoh", "dtoh_sync"].contains(&case) {
        let before = trace().len();
        assert!(context.synchronize().is_err());
        assert_eq!(trace().len(), before);
    }
}
pub(super) fn bootstrap_release(
    context: &leleka_cuda_driver::Context<'_>,
    buffer: leleka_cuda_driver::DeviceBuffer<'_>,
    case: &str,
) {
    if case == "free" {
        let error = buffer.release().unwrap_err();
        assert_eq!(cuda_errors(&error), vec![("cuMemFree_v2", 700)]);
        assert_eq!(context.allocated_bytes(), 8);
    } else if COPY_POISON.contains(&case) {
        drop(buffer);
    } else {
        buffer.release().unwrap();
        assert_eq!(context.allocated_bytes(), 0);
    }
}
pub(super) fn bootstrap_close(context: leleka_cuda_driver::Context<'_>, case: &str) {
    if case == "destroy" {
        assert_eq!(
            cuda_errors(&context.close().unwrap_err()),
            vec![("cuCtxDestroy_v2", 700)]
        );
    } else if COPY_POISON.contains(&case) {
        drop(context);
    } else {
        context.close().unwrap();
    }
}
pub(super) fn bootstrap_copy_trace(case: &str, rows: &[Row], output: [u8; 8]) {
    bootstrap_pending_trace(case, rows, output);
    bootstrap_failed_copy_sync(case, rows);
}
pub(super) fn bootstrap_pending_trace(case: &str, rows: &[Row], output: [u8; 8]) {
    if case == "sync_htod" {
        assert!(
            rows.iter()
                .any(|r| r.stage == "pending_htod" && r.code == 0 && r.bytes == 644),
            "delayed source retained original owned bytes after caller input changed"
        );
    }
    if case == "sync_dtoh" {
        assert!(
            rows.iter()
                .any(|r| r.stage == "pending_dtoh" && r.bytes == 8)
        );
        assert_eq!(
            output, [0x99; 8],
            "completion after failed sync targets retained staging, never caller output"
        );
    }
}
pub(super) fn bootstrap_failed_copy_sync(case: &str, rows: &[Row]) {
    if ["htod", "dtoh", "htod_sync", "dtoh_sync"].contains(&case) {
        let copy = if case.starts_with("htod") {
            "htod"
        } else {
            "dtoh"
        };
        let index = rows
            .iter()
            .position(|r| r.stage == copy && r.code == 700)
            .unwrap();
        assert_eq!(
            rows[index + 1].stage,
            "sync",
            "sync must be attempted after copy failure"
        );
        assert_eq!(
            rows[index + 1].code,
            if case.ends_with("_sync") { 700 } else { 0 }
        );
    }
}
pub(super) fn bootstrap_final_trace(case: &str, rows: &[Row]) {
    valid_context_trace(rows);
    assert!(
        rows.iter().any(|r| r.stage == "destroy"),
        "owned context cleanup attempted"
    );
    assert!(
        !rows.iter().any(|r| r.stage == "unsafe_pending_free"),
        "pending copy device freed early"
    );
    for r in rows.iter().filter(|r| r.stage == "alloc" && r.code == 0) {
        assert_eq!(r.bytes, 8);
        assert_eq!(r.charged, 8);
    }
    if case != "destroy" {
        let r = rows
            .iter()
            .rev()
            .find(|r| r.stage == "destroy" && r.code == 0)
            .unwrap();
        assert_eq!(r.live, 0);
        assert_eq!(r.charged, 0);
        assert_eq!(r.current, 0x11);
    }
}
pub(super) fn vector_count(case: &str) -> usize {
    case.strip_prefix("vector_").unwrap().parse().unwrap_or(129)
}
pub(super) fn vector_fixture<'a>(
    context: &'a leleka_cuda_driver::Context<'a>,
    case: &'a str,
) -> VectorFixture<'a> {
    let count = vector_count(case);
    let bytes = count * 4;
    let mut a = context.allocate(bytes).unwrap();
    let mut b = context.allocate(bytes).unwrap();
    let out = context.allocate(bytes).unwrap();
    let av: Vec<_> = (0..count)
        .map(|i| (i as i32 % 31 - 15) as f32 * 0.5)
        .collect();
    let bv: Vec<_> = (0..count)
        .map(|i| (i as i32 % 23 - 11) as f32 * 0.25)
        .collect();
    a.copy_from(&f32_bytes(&av)).unwrap();
    b.copy_from(&f32_bytes(&bv)).unwrap();
    VectorFixture {
        context,
        case,
        a,
        b,
        out,
        av,
        bv,
        count,
        bytes,
    }
}
pub(super) fn vector_call(f: &mut VectorFixture<'_>) -> leleka_cuda_driver::Result<()> {
    f.context.vector_add_f32(
        &f.a,
        if f.case == "vector_same_input" {
            &f.a
        } else {
            &f.b
        },
        &mut f.out,
    )
}
pub(super) fn vector_child(case: &str) {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let bytes = vector_count(case) * 4;
    let context = device.create_context(bytes * 4 + 16).unwrap();
    let mut f = vector_fixture(&context, case);
    if case == "vector_bounds" {
        vector_bounds(&device, &mut f);
    }
    let result = vector_call(&mut f);
    if VECTOR_EXECUTION_FAILURES.contains(&case) {
        vector_error(case, result.unwrap_err());
        if VECTOR_POISON.contains(&case) {
            vector_poison_refusals(&mut f);
        }
    } else {
        result.unwrap();
        vector_success(&device, &mut f);
    }
    let count = f.count;
    drop(f);
    vector_close(case, context.close());
    let rows = trace();
    vector_trace(case, count, &rows);
}
