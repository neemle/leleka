//! Moved out of the parent module by STRA-338: fn private_owner_guards.

#[allow(unused_imports)]
use super::*;


pub(super) fn private_owner_guards(
    ctx: &Context<'_>,
    bank: &DeviceBuffer<'_>,
    w: [&DeviceBuffer<'_>; 4],
    mixed: &[f32],
    failed: Rc<Cell<bool>>,
    count: &Cell<usize>,
) {
    let starting = ctx.allocated_bytes();
    let mut t = Transport::new(ctx, failed.clone()).unwrap();
    let mut rival = Transport::new(ctx, failed).unwrap();
    let input = t.upload(mixed).unwrap();
    let mut packed = Packed::new(&mut t, IDS).unwrap();
    let gate = shared_project(&mut t, Role::SharedGate, w[0], input).unwrap();
    let charge = ctx.allocated_bytes();
    refusal(
        t.validate(&gate, Role::SharedUp),
        Error::IdentityMismatch,
        ctx,
        charge,
        count,
    );
    refusal(
        rival.validate(&gate, Role::SharedGate),
        Error::IdentityMismatch,
        ctx,
        charge,
        count,
    );
    t.release(gate.index).unwrap();
    refusal(
        t.validate(&gate, Role::SharedGate),
        Error::IdentityMismatch,
        ctx,
        ctx.allocated_bytes(),
        count,
    );
    let (q, scales) = t.quantize(input, false).unwrap();
    let wrong_slot = routed(&mut t, bank, 1, IDS[1], q, scales).unwrap();
    let charge = ctx.allocated_bytes();
    refusal(
        packed.pack(&mut t, wrong_slot),
        Error::IdentityMismatch,
        ctx,
        charge,
        count,
    );
    assert_eq!(packed.next, 0);
    let scaled = shared(&mut t, w, input).unwrap();
    let weights = t.upload(&ROUTE).unwrap();
    let charge = ctx.allocated_bytes();
    refusal(
        packed.combine(&mut t, weights, &scaled),
        Error::IdentityMismatch,
        ctx,
        charge,
        count,
    );
    let rival_input = rival.upload(mixed).unwrap();
    let (rq, rs) = rival.quantize(rival_input, false).unwrap();
    let foreign_invocation = routed(&mut rival, bank, 0, IDS[0], rq, rs).unwrap();
    let charge = ctx.allocated_bytes();
    refusal(
        packed.pack(&mut t, foreign_invocation),
        Error::IdentityMismatch,
        ctx,
        charge,
        count,
    );
    assert_eq!(packed.next, 0);
    // Abort both actual partially completed invocations; no detached constructor.
    assert_eq!(
        t.finish::<()>(Err(Error::IdentityMismatch)),
        Err(Error::IdentityMismatch)
    );
    rival.finish(Ok(())).unwrap();
    assert_eq!(ctx.allocated_bytes(), starting);
}
