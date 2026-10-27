//! New genuine Down/closed scalar/packed DOUBLE combine transport proof.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::{upload_bytes, upload_f32};
use super::*;
use leleka_cuda_driver::{DenseFormat, Driver, ProjectionKind, ProjectionSpec};

fn exact(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(a.is_finite() && b.is_finite());
        assert_eq!(a.to_bits(), b.to_bits(), "word{i}");
    }
}
fn down_weights(seed: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(1_740_800);
    for row in 0..N {
        for block in 0..20 {
            bytes.extend_from_slice(&0x1c00u16.to_le_bytes());
            for lane in 0..32 {
                bytes.push((((row + 3 * (block * 32 + lane) + seed) % 11) as i8 - 5) as u8);
            }
        }
    }
    assert_eq!(bytes.len(), 1_740_800);
    bytes
}
fn scalar_weights() -> Vec<u8> {
    (0..N)
        .flat_map(|i| {
            let v = ((i % 7) as f32 - 3.) / 1024.;
            ((v.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect()
}
fn project(
    ctx: &Context<'_>,
    weights: &DeviceBuffer<'_>,
    input: &DeviceBuffer<'_>,
    out: &mut DeviceBuffer<'_>,
) -> Result<()> {
    ctx.project_q8_1(
        weights,
        input,
        out,
        ProjectionSpec {
            rows: N,
            columns: 640,
            kind: ProjectionKind::Dense(DenseFormat::Q8_0),
        },
    )
    .map_err(driver_error)
}
fn original_down(ctx: &Context<'_>, input: &[f32], seed: usize) -> Box<[f32]> {
    let x = upload_f32(ctx, input).unwrap();
    let w = upload_bytes(ctx, &down_weights(seed)).unwrap();
    let mut y = ctx.allocate(N * 4).unwrap();
    project(ctx, &w, &x, &mut y).unwrap();
    let result = download_f32(&y, N).unwrap();
    y.release().unwrap();
    w.release().unwrap();
    x.release().unwrap();
    result
}
fn retained<'ctx>(
    scope: &DownScope<'ctx>,
    input: &DeviceBuffer<'_>,
    selection: DownSelection,
    seed: usize,
) -> RetainedDown<'ctx> {
    let weights = upload_bytes(scope.context, &down_weights(seed)).unwrap();
    let result = scope
        .project(selection, |out| {
            project(scope.context, &weights, input, out)
        })
        .unwrap();
    weights.release().unwrap();
    result
}
fn refused<T>(result: Result<T>, expected: Error, count: &Cell<usize>) {
    assert_eq!(result.err(), Some(expected));
    count.set(count.get() + 1);
}

#[test]
#[ignore = "root schedules one new retained Down/shared scalar/pack/DOUBLE combine proof"]
fn retained_down_pack_scale_combine_matches_old_uploads_and_fences_abort() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(144 * 1024 * 1024).unwrap();
    let failed = Rc::new(Cell::new(false));
    let refusals = Cell::new(0);
    let route: [f32; K] = std::array::from_fn(|i| if i < 6 { 0.125 } else { 0.0625 });
    for zero in [false, true] {
        let hidden: Vec<f32> = (0..640)
            .map(|i| {
                if zero {
                    if i % 2 == 0 { -0. } else { 0. }
                } else {
                    ((i % 17) as f32 - 8.) / 64.
                }
            })
            .collect();
        let input: Vec<f32> = (0..N)
            .map(|i| {
                if zero {
                    if i % 2 == 0 { -0. } else { 0. }
                } else {
                    ((i % 13) as f32 - 6.) / 128.
                }
            })
            .collect();
        let scalar_bytes = scalar_weights();
        // Independent genuine old path FIRST, complete host concatenation.
        let expected_parts: Vec<f32> = (0..K)
            .flat_map(|i| original_down(&ctx, &hidden, i).into_vec())
            .collect();
        let expected_shared = original_down(&ctx, &hidden, K);
        let scalar_input = upload_f32(&ctx, &input).unwrap();
        let scalar_matrix = upload_bytes(&ctx, &scalar_bytes).unwrap();
        let mut scalar = ctx.allocate(4).unwrap();
        ctx.moe_shared_scalar_f32_bf16(&scalar_input, &scalar_matrix, &mut scalar)
            .unwrap();
        let expected_scalar = download_f32(&scalar, 1).unwrap();
        assert!((0.0..=1.0).contains(&expected_scalar[0]));
        let old_shared = upload_f32(&ctx, &expected_shared).unwrap();
        let mut old_scaled = ctx.allocate(N * 4).unwrap();
        ctx.moe_shared_scale_f32(&old_shared, &scalar, &mut old_scaled)
            .unwrap();
        let expected_scaled = download_f32(&old_scaled, N).unwrap();
        let old_parts = upload_f32(&ctx, &expected_parts).unwrap();
        let weights = upload_f32(&ctx, &route).unwrap();
        let mut old_output = ctx.allocate(N * 4).unwrap();
        ctx.moe_combine_f64(&old_parts, &weights, &old_scaled, &mut old_output)
            .unwrap();
        let expected_out = download_f32(&old_output, N).unwrap();
        old_output.release().unwrap();
        old_parts.release().unwrap();
        old_scaled.release().unwrap();
        old_shared.release().unwrap();
        scalar.release().unwrap();
        let scope = DownScope::new(&ctx, failed.clone());
        let mut parts = PackedDown::new(&scope).unwrap();
        let x = upload_f32(&ctx, &hidden).unwrap();
        for slot in 0..K {
            let down = retained(&scope, &x, DownSelection::Routed(slot), slot);
            exact(down.values(), &expected_parts[slot * N..(slot + 1) * N]);
            parts.pack(&scope, down).unwrap();
            assert_eq!(parts.next, slot + 1);
        }
        exact(
            &download_f32(parts.output.buffer().unwrap(), K * N).unwrap(),
            &expected_parts,
        );
        let shared = retained(&scope, &x, DownSelection::Shared, K);
        exact(shared.values(), &expected_shared);
        let scalar = scope.shared_scalar(&scalar_input, &scalar_matrix).unwrap();
        exact(
            &download_f32(scalar.output.buffer().unwrap(), 1).unwrap(),
            &expected_scalar,
        );
        let scaled = shared.scale(&scope, &scalar).unwrap();
        exact(
            &download_f32(scaled.output.buffer().unwrap(), N).unwrap(),
            &expected_scaled,
        );
        exact(
            &parts.combine(&scope, &weights, &scaled).unwrap(),
            &expected_out,
        );
        if !zero {
            let wrong = DownScope::new(&ctx, failed.clone());
            refused(
                parts.combine(&wrong, &weights, &scaled),
                Error::IdentityMismatch,
                &refusals,
            );
            let malformed = upload_bytes(&ctx, &[0; 4]).unwrap();
            let charge = ctx.allocated_bytes();
            refused(
                parts.combine(&scope, &malformed, &scaled),
                Error::InvalidDimension,
                &refusals,
            );
            assert_eq!(ctx.allocated_bytes(), charge);
            malformed.release().unwrap();
            let mut bad_route = route;
            bad_route[K - 1] = f32::NAN;
            let bad = upload_bytes(
                &ctx,
                &bad_route
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let charge = ctx.allocated_bytes();
            refused(
                parts.combine(&scope, &bad, &scaled),
                Error::NonFinite,
                &refusals,
            );
            assert_eq!(ctx.allocated_bytes(), charge);
            bad.release().unwrap();
            assert!(!failed.get());
        }
        let mut unchanged = vec![0; hidden.len() * 4];
        x.copy_to(&mut unchanged).unwrap();
        assert_eq!(
            unchanged,
            hidden
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        let mut unchanged = vec![0; scalar_bytes.len()];
        scalar_matrix.copy_to(&mut unchanged).unwrap();
        assert_eq!(unchanged, scalar_bytes);
        let mut unchanged = vec![0; input.len() * 4];
        scalar_input.copy_to(&mut unchanged).unwrap();
        assert_eq!(
            unchanged,
            input
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        let mut unchanged = vec![0; K * 4];
        weights.copy_to(&mut unchanged).unwrap();
        assert_eq!(
            unchanged,
            route
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        x.release().unwrap();
        parts.close().unwrap();
        scaled.close().unwrap();
        scalar.close().unwrap();
        weights.release().unwrap();
        scalar_matrix.release().unwrap();
        scalar_input.release().unwrap();
        assert_eq!(ctx.allocated_bytes(), 0);
        println!("MOE_DOWN_RETAINED PAIR zero={zero} exact_words=58881 unique_words=33281");
    }
    let scope = DownScope::new(&ctx, failed.clone());
    let rival = DownScope::new(&ctx, failed.clone());
    let x = upload_f32(&ctx, &[0.125; 640]).unwrap();
    let input = upload_f32(&ctx, &[0.125; N]).unwrap();
    let matrix = upload_bytes(&ctx, &scalar_weights()).unwrap();
    let scalar = scope.shared_scalar(&input, &matrix).unwrap();
    let rival_scalar = rival.shared_scalar(&input, &matrix).unwrap();
    let mut parts = PackedDown::new(&scope).unwrap();
    let charge = ctx.allocated_bytes();
    refused(
        parts.pack(&scope, retained(&scope, &x, DownSelection::Routed(1), 1)),
        Error::IdentityMismatch,
        &refusals,
    );
    refused(
        parts.pack(&scope, retained(&scope, &x, DownSelection::Shared, K)),
        Error::IdentityMismatch,
        &refusals,
    );
    refused(
        parts.pack(&scope, retained(&rival, &x, DownSelection::Routed(0), 0)),
        Error::IdentityMismatch,
        &refusals,
    );
    assert_eq!(parts.next, 0);
    assert_eq!(ctx.allocated_bytes(), charge);
    parts
        .pack(&scope, retained(&scope, &x, DownSelection::Routed(0), 0))
        .unwrap();
    refused(
        parts.pack(&scope, retained(&scope, &x, DownSelection::Routed(0), 0)),
        Error::IdentityMismatch,
        &refusals,
    );
    assert_eq!(parts.next, 1);
    refused(
        retained(&scope, &x, DownSelection::Shared, K).scale(&scope, &rival_scalar),
        Error::IdentityMismatch,
        &refusals,
    );
    let scaled = retained(&scope, &x, DownSelection::Shared, K)
        .scale(&scope, &scalar)
        .unwrap();
    let weights = upload_f32(&ctx, &route).unwrap();
    refused(
        parts.combine(&scope, &weights, &scaled),
        Error::IdentityMismatch,
        &refusals,
    );
    let called = Cell::new(false);
    refused(
        scope.project(DownSelection::Routed(K), |_| {
            called.set(true);
            unreachable!()
        }),
        Error::InvalidExpert,
        &refusals,
    );
    assert!(!called.get());
    let malformed = upload_bytes(&ctx, &[0; 2]).unwrap();
    let charge = ctx.allocated_bytes();
    refused(
        scope.project(DownSelection::Routed(1), |out| {
            project(&ctx, &malformed, &x, out)
        }),
        Error::InvalidDimension,
        &refusals,
    );
    refused(
        scope.shared_scalar(&input, &malformed),
        Error::InvalidDimension,
        &refusals,
    );
    assert_eq!(ctx.allocated_bytes(), charge);
    malformed.release().unwrap();
    let mut bad_down = down_weights(1);
    let end = bad_down.len();
    bad_down[end - 34..end - 32].copy_from_slice(&0x7c00u16.to_le_bytes());
    let bad = upload_bytes(&ctx, &bad_down).unwrap();
    let charge = ctx.allocated_bytes();
    refused(
        scope.project(DownSelection::Routed(1), |out| project(&ctx, &bad, &x, out)),
        Error::NonFinite,
        &refusals,
    );
    assert_eq!(ctx.allocated_bytes(), charge);
    bad.release().unwrap();
    // Actual scalar kernel refuses malformed raw operands and finite F32_MAX
    // that rounds to BF16 infinity; DOUBLE-dot overflow is not alleged.
    for value in [f32::NAN, f32::INFINITY, f32::MAX] {
        let mut raw = vec![0.125; N];
        raw[N - 1] = value;
        let bad = upload_bytes(
            &ctx,
            &raw.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        let charge = ctx.allocated_bytes();
        refused(
            scope.shared_scalar(&bad, &matrix),
            Error::NonFinite,
            &refusals,
        );
        assert_eq!(ctx.allocated_bytes(), charge);
        bad.release().unwrap();
    }
    let foreign = device.create_context(144 * 1024 * 1024).unwrap();
    let foreign_scope = DownScope::new(&foreign, Rc::new(Cell::new(false)));
    let foreign_x = upload_f32(&foreign, &[0.125; 640]).unwrap();
    let charge = ctx.allocated_bytes();
    refused(
        parts.pack(
            &scope,
            retained(&foreign_scope, &foreign_x, DownSelection::Routed(1), 1),
        ),
        Error::IdentityMismatch,
        &refusals,
    );
    assert_eq!(ctx.allocated_bytes(), charge);
    assert_eq!(foreign.allocated_bytes(), 640 * 4);
    foreign_x.release().unwrap();
    assert_eq!(foreign.allocated_bytes(), 0);
    // Partial packed and completed-but-unconsumed products are aborted. No new
    // scope can consume their prior epoch; Drop frees genuine outputs once.
    drop(parts);
    let aborted = retained(&scope, &x, DownSelection::Routed(1), 1);
    let charge = ctx.allocated_bytes();
    drop(aborted);
    assert_eq!(ctx.allocated_bytes(), charge - N * 4);
    let mut partial = PackedDown::new(&scope).unwrap();
    let pending = retained(&scope, &x, DownSelection::Routed(0), 0);
    failed.set(true); // Explicit shared policy only; never clear it.
    refused(PackedDown::new(&scope), Error::CudaExecution, &refusals);
    refused(scope.upload(&[0.]), Error::CudaExecution, &refusals);
    refused(
        partial.pack(&scope, pending),
        Error::CudaExecution,
        &refusals,
    );
    refused(
        partial.combine(&scope, &weights, &scaled),
        Error::CudaExecution,
        &refusals,
    );
    assert_eq!(partial.close(), Err(Error::CudaExecution));
    assert_eq!(scalar.close(), Err(Error::CudaExecution));
    assert_eq!(rival_scalar.close(), Err(Error::CudaExecution));
    assert_eq!(scaled.close(), Err(Error::CudaExecution));
    weights.release().unwrap();
    matrix.release().unwrap();
    input.release().unwrap();
    x.release().unwrap();
    assert!(failed.get());
    assert_eq!(ctx.allocated_bytes(), 0);
    assert_eq!(refusals.get(), 21);
    drop(scope);
    drop(rival);
    drop(foreign_scope);
    ctx.synchronize().unwrap();
    ctx.close().unwrap();
    foreign.close().unwrap();
    println!(
        "MOE_DOWN_RETAINED COMPLETE finite_cases=2 exact_words=117762 unique_words=66562 refusals=21 abort_cleanup=2 allocated=0"
    );
}
