//! Fixtures and exact-comparison helpers of the retained Down proof: seeded Down and scalar weight bytes, the
//! original Down projection, retained Down outputs, and a check that an expected refusal is counted.

use super::{
    Cell, Context, DenseFormat, DeviceBuffer, DownScope, DownSelection, Error, N, ProjectionKind, ProjectionSpec,
    Result, RetainedDown, download_f32, driver_error, upload_bytes, upload_f32,
};

pub(super) fn exact(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(a.is_finite() && b.is_finite());
        assert_eq!(a.to_bits(), b.to_bits(), "word{i}");
    }
}
pub(super) fn down_weights(seed: usize) -> Vec<u8> {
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
pub(super) fn scalar_weights() -> Vec<u8> {
    (0..N)
        .flat_map(|i| {
            let v = ((i % 7) as f32 - 3.) / 1024.;
            ((v.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect()
}
pub(super) fn project(
    ctx: &Context<'_>,
    weights: &DeviceBuffer<'_>,
    input: &DeviceBuffer<'_>,
    out: &mut DeviceBuffer<'_>,
) -> Result<()> {
    ctx.project_q8_1(
        weights,
        input,
        out,
        ProjectionSpec { rows: N, columns: 640, kind: ProjectionKind::Dense(DenseFormat::Q8_0) },
    )
    .map_err(driver_error)
}
pub(super) fn original_down(ctx: &Context<'_>, input: &[f32], seed: usize) -> Box<[f32]> {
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
pub(super) fn retained<'ctx>(
    scope: &DownScope<'ctx>,
    input: &DeviceBuffer<'_>,
    selection: DownSelection,
    seed: usize,
) -> RetainedDown<'ctx> {
    let weights = upload_bytes(scope.context, &down_weights(seed)).unwrap();
    let result = scope.project(selection, |out| project(scope.context, &weights, input, out)).unwrap();
    weights.release().unwrap();
    result
}
pub(super) fn refused<T>(result: Result<T>, expected: Error, count: &Cell<usize>) {
    assert_eq!(result.err(), Some(expected));
    count.set(count.get() + 1);
}
