//! Command list of one output-head projection: Q8 quantisation of the mixed hidden state, then the head matmul
//! to logits. Checks buffer sizes and pairwise disjointness first, so the dispatcher only sees admitted launches.

use super::{
    Arg, Command, DeviceBuffer, Error, HeadOwned, Result, address, admit, cmd, disjoint, dispatch,
    native_head_row_bytes,
};

pub(super) fn projection_commands(
    head: &HeadOwned<'_>,
    mixed: &DeviceBuffer<'_>,
    q8: &DeviceBuffer<'_>,
    logits: &DeviceBuffer<'_>,
    t: usize,
) -> Result<Vec<Command>> {
    head.validate(head.context)?;
    let weights = head.weights.as_ref().ok_or(Error::ContextPoisoned)?;
    admit_projection(head, weights, ProjectionBuffers { mixed, q8, logits }, t)?;
    let mut commands = Vec::new();
    commands.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
    commands.push(quant_command(head, mixed, q8, t)?);
    commands.push(head_command(head, weights, q8, logits, t)?);
    Ok(commands)
}
/// The activation buffers one head projection touches: the mixed hidden state, its Q8 quantisation and the logits.
#[derive(Clone, Copy)]
struct ProjectionBuffers<'a> {
    mixed: &'a DeviceBuffer<'a>,
    q8: &'a DeviceBuffer<'a>,
    logits: &'a DeviceBuffer<'a>,
}
fn admit_projection(
    head: &HeadOwned<'_>,
    weights: &DeviceBuffer<'_>,
    buffers: ProjectionBuffers<'_>,
    t: usize,
) -> Result<()> {
    let ProjectionBuffers { mixed, q8, logits } = buffers;
    admit(head.context, mixed, t * head.n * 4)?;
    admit(head.context, q8, t * head.n / 32 * 36)?;
    admit(head.context, logits, t * head.vocab * 4)?;
    for (a, b) in [(mixed, q8), (mixed, logits), (q8, logits), (weights, mixed), (weights, q8), (weights, logits)] {
        disjoint(a, b)?;
    }
    Ok(())
}
fn quant_command(head: &HeadOwned<'_>, mixed: &DeviceBuffer<'_>, q8: &DeviceBuffer<'_>, t: usize) -> Result<Command> {
    cmd(
        "head_quant",
        [(head.n * t).div_ceil(256) as u32, 1, 1],
        [256, 1, 1],
        vec![
            Arg::Address(address(mixed)?),
            Arg::Address(address(q8)?),
            Arg::I32((head.n * t).try_into().map_err(|_| Error::InvalidSize)?),
        ],
    )
}
fn head_command(
    head: &HeadOwned<'_>,
    weights: &DeviceBuffer<'_>,
    q8: &DeviceBuffer<'_>,
    logits: &DeviceBuffer<'_>,
    t: usize,
) -> Result<Command> {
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
    cmd(name, grid, block, args)
}
