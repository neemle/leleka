//! Owner guards of the MTP expert transport proof (GPU tests only): a released or foreign-invocation product is never
//! accepted by another transport, a Down of the wrong slot cannot be packed, and the packed destination cannot
//! combine early.

use super::{
    Cell, Context, DeviceBuffer, Env, Error, IDS, Packed, ROUTE, Role, RoutedExpert, Transport, refusal, routed,
    shared, shared_project,
};

type Count<'a> = &'a Cell<usize>;

/// A released or foreign-invocation product is never accepted by another transport.
fn gate_guards(
    ctx: &Context<'_>,
    (t, rival): (&mut Transport<'_>, &mut Transport<'_>),
    (weights, input): (&DeviceBuffer<'_>, usize),
    count: Count<'_>,
) {
    let gate = shared_project(t, Role::SharedGate, weights, input).unwrap();
    let charge = ctx.allocated_bytes();
    refusal(t.validate(&gate, Role::SharedUp), Error::IdentityMismatch, ctx, charge, count);
    refusal(rival.validate(&gate, Role::SharedGate), Error::IdentityMismatch, ctx, charge, count);
    t.release(gate.index).unwrap();
    refusal(t.validate(&gate, Role::SharedGate), Error::IdentityMismatch, ctx, ctx.allocated_bytes(), count);
}
/// A Down product of the wrong slot cannot be packed, and the packed destination cannot combine early.
fn slot_guards(
    ctx: &Context<'_>,
    t: &mut Transport<'_>,
    packed: &mut Packed,
    (bank, w, input): (&DeviceBuffer<'_>, [&DeviceBuffer<'_>; 4], usize),
    count: Count<'_>,
) {
    let (q, scales) = t.quantize(input, false).unwrap();
    let wrong_slot = routed(t, bank, RoutedExpert { slot: 1, expert: IDS[1] }, q, scales).unwrap();
    let charge = ctx.allocated_bytes();
    refusal(packed.pack(t, wrong_slot), Error::IdentityMismatch, ctx, charge, count);
    assert_eq!(packed.next, 0);
    let scaled = shared(t, w, input).unwrap();
    let weights = t.upload(&ROUTE).unwrap();
    let charge = ctx.allocated_bytes();
    refusal(packed.combine(t, weights, &scaled), Error::IdentityMismatch, ctx, charge, count);
}
impl Env<'_> {
    /// Private-owner guards: a foreign, released or wrong-slot product is never accepted by another transport.
    pub(super) fn private_owner_guards(&self, bank: &DeviceBuffer<'_>, w: [&DeviceBuffer<'_>; 4], mixed: &[f32]) {
        let (ctx, count) = (self.ctx, &self.refusals);
        let starting = ctx.allocated_bytes();
        let mut t = Transport::new(ctx, self.failed.clone()).unwrap();
        let mut rival = Transport::new(ctx, self.failed.clone()).unwrap();
        let input = t.upload(mixed).unwrap();
        let mut packed = Packed::new(&mut t, IDS).unwrap();
        gate_guards(ctx, (&mut t, &mut rival), (w[0], input), count);
        slot_guards(ctx, &mut t, &mut packed, (bank, w, input), count);
        let rival_input = rival.upload(mixed).unwrap();
        let (rq, rs) = rival.quantize(rival_input, false).unwrap();
        let foreign = routed(&mut rival, bank, RoutedExpert { slot: 0, expert: IDS[0] }, rq, rs).unwrap();
        let charge = ctx.allocated_bytes();
        refusal(packed.pack(&mut t, foreign), Error::IdentityMismatch, ctx, charge, count);
        assert_eq!(packed.next, 0);
        // Abort both actual partially completed invocations; no detached constructor.
        assert_eq!(t.finish::<()>(Err(Error::IdentityMismatch)), Err(Error::IdentityMismatch));
        rival.finish(Ok(())).unwrap();
        assert_eq!(ctx.allocated_bytes(), starting);
    }
}
