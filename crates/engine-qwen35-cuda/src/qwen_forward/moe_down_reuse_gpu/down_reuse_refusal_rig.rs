//! The refusal and abort phases of the retained Down proof (one body per phase, STRA-338).

#[allow(unused_imports)]
use super::pair::{Env, le_bytes};
use super::{
    Cell, Context, DeviceBuffer, DownScope, DownSelection, Error, K, N, PackedDown, Rc, RetainedScalar, ScaledDown,
    down_weights, project, refused, retained, scalar_weights, upload_bytes, upload_f32,
};

/// Scopes, inputs and the half-packed owner shared by the refusal phases.
pub(super) struct Rig<'c> {
    env: &'c Env<'c>,
    scope: DownScope<'c>,
    rival: DownScope<'c>,
    x: DeviceBuffer<'c>,
    input: DeviceBuffer<'c>,
    matrix: DeviceBuffer<'c>,
    scalar: RetainedScalar<'c>,
    rival_scalar: RetainedScalar<'c>,
    parts: PackedDown<'c>,
}

impl<'c> Rig<'c> {
    pub(super) fn new(env: &'c Env<'c>) -> Self {
        let ctx = env.ctx;
        let scope = DownScope::new(ctx, env.failed.clone());
        let rival = DownScope::new(ctx, env.failed.clone());
        let x = upload_f32(ctx, &[0.125; 640]).unwrap();
        let input = upload_f32(ctx, &[0.125; N]).unwrap();
        let matrix = upload_bytes(ctx, &scalar_weights()).unwrap();
        let scalar = scope.shared_scalar(&input, &matrix).unwrap();
        let rival_scalar = rival.shared_scalar(&input, &matrix).unwrap();
        let parts = PackedDown::new(&scope).unwrap();
        Self { env, scope, rival, x, input, matrix, scalar, rival_scalar, parts }
    }

    pub(super) fn pack_refusals(&mut self) {
        let (env, scope, x) = (self.env, &self.scope, &self.x);
        let charge = env.ctx.allocated_bytes();
        let mismatch = Error::IdentityMismatch;
        refused(self.parts.pack(scope, retained(scope, x, DownSelection::Routed(1), 1)), mismatch, &env.refusals);
        refused(self.parts.pack(scope, retained(scope, x, DownSelection::Shared, K)), mismatch, &env.refusals);
        refused(self.parts.pack(scope, retained(&self.rival, x, DownSelection::Routed(0), 0)), mismatch, &env.refusals);
        assert_eq!(self.parts.next, 0);
        assert_eq!(env.ctx.allocated_bytes(), charge);
        self.parts.pack(scope, retained(scope, x, DownSelection::Routed(0), 0)).unwrap();
        refused(self.parts.pack(scope, retained(scope, x, DownSelection::Routed(0), 0)), mismatch, &env.refusals);
        assert_eq!(self.parts.next, 1);
    }

    /// Returns the scaled shared owner and the routing weights the later phases keep using.
    pub(super) fn scale_refusals(&self) -> (ScaledDown<'c>, DeviceBuffer<'c>) {
        let (env, scope, x) = (self.env, &self.scope, &self.x);
        refused(
            retained(scope, x, DownSelection::Shared, K).scale(scope, &self.rival_scalar),
            Error::IdentityMismatch,
            &env.refusals,
        );
        let scaled = retained(scope, x, DownSelection::Shared, K).scale(scope, &self.scalar).unwrap();
        let weights = upload_f32(env.ctx, &env.route).unwrap();
        refused(self.parts.combine(scope, &weights, &scaled), Error::IdentityMismatch, &env.refusals);
        (scaled, weights)
    }

    pub(super) fn project_refusals(&self) {
        let (env, scope, x) = (self.env, &self.scope, &self.x);
        let ctx = env.ctx;
        let called = Cell::new(false);
        refused(
            scope.project(DownSelection::Routed(K), |_| {
                called.set(true);
                unreachable!()
            }),
            Error::InvalidExpert,
            &env.refusals,
        );
        assert!(!called.get());
        let malformed = upload_bytes(ctx, &[0; 2]).unwrap();
        let charge = ctx.allocated_bytes();
        refused(
            scope.project(DownSelection::Routed(1), |out| project(ctx, &malformed, x, out)),
            Error::InvalidDimension,
            &env.refusals,
        );
        refused(scope.shared_scalar(&self.input, &malformed), Error::InvalidDimension, &env.refusals);
        assert_eq!(ctx.allocated_bytes(), charge);
        malformed.release().unwrap();
        self.bad_down_refusal();
    }

    fn bad_down_refusal(&self) {
        let (env, scope, x) = (self.env, &self.scope, &self.x);
        let ctx = env.ctx;
        let mut bad_down = down_weights(1);
        let end = bad_down.len();
        bad_down[end - 34..end - 32].copy_from_slice(&0x7c00u16.to_le_bytes());
        let bad = upload_bytes(ctx, &bad_down).unwrap();
        let charge = ctx.allocated_bytes();
        refused(
            scope.project(DownSelection::Routed(1), |out| project(ctx, &bad, x, out)),
            Error::NonFinite,
            &env.refusals,
        );
        assert_eq!(ctx.allocated_bytes(), charge);
        bad.release().unwrap();
    }

    /// Actual scalar kernel refuses malformed raw operands and finite F32_MAX
    /// that rounds to BF16 infinity; DOUBLE-dot overflow is not alleged.
    pub(super) fn scalar_kernel_refusals(&self) {
        let ctx = self.env.ctx;
        for value in [f32::NAN, f32::INFINITY, f32::MAX] {
            let mut raw = vec![0.125; N];
            raw[N - 1] = value;
            let bad = upload_bytes(ctx, &le_bytes(&raw)).unwrap();
            let charge = ctx.allocated_bytes();
            refused(self.scope.shared_scalar(&bad, &self.matrix), Error::NonFinite, &self.env.refusals);
            assert_eq!(ctx.allocated_bytes(), charge);
            bad.release().unwrap();
        }
    }

    /// A scope of another context cannot feed this packet; returns the foreign scope for the final drop.
    pub(super) fn foreign_refusal<'f>(&mut self, foreign: &'f Context<'f>) -> DownScope<'f> {
        let foreign_scope = DownScope::new(foreign, Rc::new(Cell::new(false)));
        let foreign_x = upload_f32(foreign, &[0.125; 640]).unwrap();
        let charge = self.env.ctx.allocated_bytes();
        refused(
            self.parts.pack(&self.scope, retained(&foreign_scope, &foreign_x, DownSelection::Routed(1), 1)),
            Error::IdentityMismatch,
            &self.env.refusals,
        );
        assert_eq!(self.env.ctx.allocated_bytes(), charge);
        assert_eq!(foreign.allocated_bytes(), 640 * 4);
        foreign_x.release().unwrap();
        assert_eq!(foreign.allocated_bytes(), 0);
        foreign_scope
    }

    /// Partial packed and completed-but-unconsumed products are aborted. No new
    /// scope can consume their prior epoch; Drop frees genuine outputs once.
    pub(super) fn abort_cleanup(self, scaled: ScaledDown<'c>, weights: DeviceBuffer<'c>, foreign_scope: DownScope<'_>) {
        let Self { env, scope, rival, x, input, matrix, scalar, rival_scalar, parts } = self;
        let ctx = env.ctx;
        drop(parts);
        let aborted = retained(&scope, &x, DownSelection::Routed(1), 1);
        let charge = ctx.allocated_bytes();
        drop(aborted);
        assert_eq!(ctx.allocated_bytes(), charge - N * 4);
        let mut partial = PackedDown::new(&scope).unwrap();
        let pending = retained(&scope, &x, DownSelection::Routed(0), 0);
        env.failed.set(true); // Explicit shared policy only; never clear it.
        refused(PackedDown::new(&scope), Error::CudaExecution, &env.refusals);
        refused(scope.upload(&[0.]), Error::CudaExecution, &env.refusals);
        refused(partial.pack(&scope, pending), Error::CudaExecution, &env.refusals);
        refused(partial.combine(&scope, &weights, &scaled), Error::CudaExecution, &env.refusals);
        assert_eq!(partial.close(), Err(Error::CudaExecution));
        assert_eq!(scalar.close(), Err(Error::CudaExecution));
        assert_eq!(rival_scalar.close(), Err(Error::CudaExecution));
        assert_eq!(scaled.close(), Err(Error::CudaExecution));
        weights.release().unwrap();
        matrix.release().unwrap();
        input.release().unwrap();
        x.release().unwrap();
        assert!(env.failed.get());
        assert_eq!(ctx.allocated_bytes(), 0);
        assert_eq!(env.refusals.get(), 21);
        drop(scope);
        drop(rival);
        drop(foreign_scope);
    }
}
