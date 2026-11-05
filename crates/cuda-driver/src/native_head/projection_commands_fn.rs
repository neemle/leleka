//! Moved out of the parent module by STRA-338: fn projection_commands.

#[allow(unused_imports)]
use super::*;


pub(super) fn projection_commands(
    head: &HeadOwned<'_>,
    mixed: &DeviceBuffer<'_>,
    q8: &DeviceBuffer<'_>,
    logits: &DeviceBuffer<'_>,
    t: usize,
) -> Result<Vec<Command>> {
    head.validate(head.context)?;
    let weights = head.weights.as_ref().ok_or(Error::ContextPoisoned)?;
    admit(head.context, mixed, t * head.n * 4)?;
    admit(head.context, q8, t * head.n / 32 * 36)?;
    admit(head.context, logits, t * head.vocab * 4)?;
    for (a, b) in [
        (mixed, q8),
        (mixed, logits),
        (q8, logits),
        (weights, mixed),
        (weights, q8),
        (weights, logits),
    ] {
        disjoint(a, b)?;
    }
    let mut commands = Vec::new();
    commands
        .try_reserve_exact(3)
        .map_err(|_| Error::HostAllocation)?;
    commands.push(cmd(
        "head_quant",
        [(head.n * t).div_ceil(256) as u32, 1, 1],
        [256, 1, 1],
        vec![
            Arg::Address(address(mixed)?),
            Arg::Address(address(q8)?),
            Arg::I32((head.n * t).try_into().map_err(|_| Error::InvalidSize)?),
        ],
    )?);
    let (name, grid, block, iq) = dispatch(head.kind, head.n, head.vocab, t, head.dispatch)?;
    let mut args = vec![Arg::Address(address(weights)?)];
    if iq {
        args.push(Arg::U64(native_head_row_bytes(head.kind, head.n)? as u64));
    }
    args.extend([
        Arg::Address(address(q8)?),
        Arg::Address(address(logits)?),
        Arg::I32(head.n as i32),
        Arg::I32(head.vocab as i32),
    ]);
    if iq {
        args.push(Arg::I32(t as i32));
    }
    commands.push(cmd(name, grid, block, args)?);
    Ok(commands)
}
