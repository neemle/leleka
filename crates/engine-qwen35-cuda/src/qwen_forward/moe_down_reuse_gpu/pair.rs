//! The two finite pair cases of the retained Down proof (one body per phase, STRA-338).

use super::{
    Cell, Context, DeviceBuffer, DownScope, DownSelection, Error, K, N, PackedDown, Rc, RetainedScalar, ScaledDown,
    download_f32, exact, original_down, refused, retained, scalar_weights, upload_bytes, upload_f32,
};

/// Shared state of the proof: one context, the shared failure bit, the refusal counter and the routing weights.
pub(super) struct Env<'c> {
    pub(super) ctx: &'c Context<'c>,
    pub(super) failed: Rc<Cell<bool>>,
    pub(super) refusals: Cell<usize>,
    pub(super) route: [f32; K],
}

struct OldPath<'c> {
    parts: Vec<f32>,
    shared: Box<[f32]>,
    scalar: Box<[f32]>,
    scaled: Box<[f32]>,
    out: Box<[f32]>,
    scalar_input: DeviceBuffer<'c>,
    scalar_matrix: DeviceBuffer<'c>,
    weights: DeviceBuffer<'c>,
}

fn pattern(count: usize, zero: bool, modulus: usize, offset: f32, divisor: f32) -> Vec<f32> {
    (0..count)
        .map(|i| if zero { if i % 2 == 0 { -0. } else { 0. } } else { ((i % modulus) as f32 - offset) / divisor })
        .collect()
}

pub(super) fn le_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn assert_unchanged(buffer: &DeviceBuffer<'_>, expected: &[u8]) {
    let mut unchanged = vec![0; expected.len()];
    buffer.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, expected);
}

impl<'c> Env<'c> {
    /// Independent genuine old path FIRST, complete host concatenation.
    fn old_path(&self, hidden: &[f32], input: &[f32], scalar_bytes: &[u8]) -> OldPath<'c> {
        let ctx = self.ctx;
        let parts: Vec<f32> = (0..K).flat_map(|i| original_down(ctx, hidden, i).into_vec()).collect();
        let shared = original_down(ctx, hidden, K);
        let scalar_input = upload_f32(ctx, input).unwrap();
        let scalar_matrix = upload_bytes(ctx, scalar_bytes).unwrap();
        let mut scalar = ctx.allocate(4).unwrap();
        ctx.moe_shared_scalar_f32_bf16(&scalar_input, &scalar_matrix, &mut scalar).unwrap();
        let expected_scalar = download_f32(&scalar, 1).unwrap();
        assert!((0.0..=1.0).contains(&expected_scalar[0]));
        let old_shared = upload_f32(ctx, &shared).unwrap();
        let mut old_scaled = ctx.allocate(N * 4).unwrap();
        ctx.moe_shared_scale_f32(&old_shared, &scalar, &mut old_scaled).unwrap();
        let scaled = download_f32(&old_scaled, N).unwrap();
        let old_parts = upload_f32(ctx, &parts).unwrap();
        let weights = upload_f32(ctx, &self.route).unwrap();
        let mut old_output = ctx.allocate(N * 4).unwrap();
        ctx.moe_combine_f64(&old_parts, &weights, &old_scaled, &mut old_output).unwrap();
        let out = download_f32(&old_output, N).unwrap();
        old_output.release().unwrap();
        old_parts.release().unwrap();
        old_scaled.release().unwrap();
        old_shared.release().unwrap();
        scalar.release().unwrap();
        OldPath { parts, shared, scalar: expected_scalar, scaled, out, scalar_input, scalar_matrix, weights }
    }

    /// Packs every routed Down, scales the shared one and checks each retained value against the old path.
    fn retained_chain(
        &self,
        scope: &DownScope<'c>,
        x: &DeviceBuffer<'_>,
        parts: &mut PackedDown<'c>,
        old: &OldPath<'_>,
    ) -> (RetainedScalar<'c>, ScaledDown<'c>) {
        for slot in 0..K {
            let down = retained(scope, x, DownSelection::Routed(slot), slot);
            exact(down.values(), &old.parts[slot * N..(slot + 1) * N]);
            parts.pack(scope, down).unwrap();
            assert_eq!(parts.next, slot + 1);
        }
        exact(&download_f32(parts.output.buffer().unwrap(), K * N).unwrap(), &old.parts);
        let shared = retained(scope, x, DownSelection::Shared, K);
        exact(shared.values(), &old.shared);
        let scalar = scope.shared_scalar(&old.scalar_input, &old.scalar_matrix).unwrap();
        exact(&download_f32(scalar.output.buffer().unwrap(), 1).unwrap(), &old.scalar);
        let scaled = shared.scale(scope, &scalar).unwrap();
        exact(&download_f32(scaled.output.buffer().unwrap(), N).unwrap(), &old.scaled);
        (scalar, scaled)
    }

    fn combine_refusals(
        &self,
        scope: &DownScope<'c>,
        parts: &PackedDown<'c>,
        scaled: &ScaledDown<'c>,
        weights: &DeviceBuffer<'_>,
    ) {
        let ctx = self.ctx;
        let wrong = DownScope::new(ctx, self.failed.clone());
        refused(parts.combine(&wrong, weights, scaled), Error::IdentityMismatch, &self.refusals);
        let malformed = upload_bytes(ctx, &[0; 4]).unwrap();
        let charge = ctx.allocated_bytes();
        refused(parts.combine(scope, &malformed, scaled), Error::InvalidDimension, &self.refusals);
        assert_eq!(ctx.allocated_bytes(), charge);
        malformed.release().unwrap();
        let mut bad_route = self.route;
        bad_route[K - 1] = f32::NAN;
        let bad = upload_bytes(ctx, &le_bytes(&bad_route)).unwrap();
        let charge = ctx.allocated_bytes();
        refused(parts.combine(scope, &bad, scaled), Error::NonFinite, &self.refusals);
        assert_eq!(ctx.allocated_bytes(), charge);
        bad.release().unwrap();
        assert!(!self.failed.get());
    }

    pub(super) fn pair_case(&self, zero: bool) {
        let ctx = self.ctx;
        let hidden = pattern(640, zero, 17, 8., 64.);
        let input = pattern(N, zero, 13, 6., 128.);
        let scalar_bytes = scalar_weights();
        let old = self.old_path(&hidden, &input, &scalar_bytes);
        let scope = DownScope::new(ctx, self.failed.clone());
        let mut parts = PackedDown::new(&scope).unwrap();
        let x = upload_f32(ctx, &hidden).unwrap();
        let (scalar, scaled) = self.retained_chain(&scope, &x, &mut parts, &old);
        exact(&parts.combine(&scope, &old.weights, &scaled).unwrap(), &old.out);
        if !zero {
            self.combine_refusals(&scope, &parts, &scaled, &old.weights);
        }
        assert_unchanged(&x, &le_bytes(&hidden));
        assert_unchanged(&old.scalar_matrix, &scalar_bytes);
        assert_unchanged(&old.scalar_input, &le_bytes(&input));
        assert_unchanged(&old.weights, &le_bytes(&self.route));
        x.release().unwrap();
        parts.close().unwrap();
        scaled.close().unwrap();
        scalar.close().unwrap();
        old.weights.release().unwrap();
        old.scalar_matrix.release().unwrap();
        old.scalar_input.release().unwrap();
        assert_eq!(ctx.allocated_bytes(), 0);
        println!("MOE_DOWN_RETAINED PAIR zero={zero} exact_words=58881 unique_words=33281");
    }
}
