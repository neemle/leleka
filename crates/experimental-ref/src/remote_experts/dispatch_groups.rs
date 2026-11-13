//! The grouping steps of `plan_open` and `dispatch`: which experts the helper takes and how the entries
//! are laid out per expert.

use super::{Dispatch, Group, RemotePlan};

/// The first `slots` ranked experts that the primary does not hold and nobody has claimed, in rank order.
pub(super) fn pick_unclaimed<F: Fn(i32, i32) -> bool + ?Sized>(
    ranked: &[(i32, i32)],
    (slots, layers, experts): (i32, i64, i64),
    primary_has: &F,
    claimed: &[u8],
) -> Vec<(i32, i32)> {
    let mut selected: Vec<(i32, i32)> = Vec::with_capacity(slots as usize);
    let mut picked = vec![0u8; claimed.len()];
    for &(layer, expert) in ranked {
        if layer < 0 || i64::from(layer) >= layers || expert < 0 || i64::from(expert) >= experts {
            continue;
        }
        let index = layer as usize * experts as usize + expert as usize;
        if !primary_has(layer, expert) && claimed[index] == 0 && picked[index] == 0 {
            selected.push((layer, expert));
            picked[index] = 1;
            if selected.len() as i32 >= slots {
                break;
            }
        }
    }
    selected
}

/// Whether routed entry `i` (expert `e`) is left to the primary: not a CPU candidate, an unknown expert, or one
/// the primary holds.
fn left_to_primary(
    plan: &RemotePlan,
    layer: i64,
    (i, e): (usize, i32),
    (kind, primary_res): (Option<&[i32]>, Option<&[i32]>),
) -> bool {
    kind.is_some_and(|kd| kd[i] != -1)
        || e < 0
        || i64::from(e) >= plan.n_expert
        || primary_res.is_some_and(|pr| pr[layer as usize * plan.n_expert as usize + e as usize] >= 0)
}

/// The group of expert `e`, opened with its helper `slot` if it has none yet.
fn group_index(d: &mut Dispatch, e: i32, slot: i32) -> i32 {
    match d.groups.iter().position(|grp| grp.expert == e) {
        Some(g) => g as i32,
        None => {
            d.groups.push(Group { expert: e, slot });
            d.groups.len() as i32 - 1
        }
    }
}

/// Mark the entries the helper computes (`owned`), open a group per distinct expert, and return each entry's
/// group (-1 when not owned).
#[allow(clippy::needless_range_loop)] // the loop indices are begin()'s entry numbers
pub(super) fn assign_groups(
    d: &mut Dispatch,
    plan: &RemotePlan,
    layer: i64,
    ids: &[i32],
    routing: (Option<&[i32]>, Option<&[i32]>),
) -> Vec<i32> {
    let n = d.owned.len();
    let mut group_of = vec![-1i32; n];
    for i in 0..n {
        let e = ids[i];
        if left_to_primary(plan, layer, (i, e), routing) {
            continue;
        }
        let slot = plan.slot_of(layer, i64::from(e));
        if slot < 0 {
            continue;
        }
        d.owned[i] = 1;
        group_of[i] = group_index(d, e, slot);
        d.computed += 1;
    }
    group_of
}

/// Lay the owned entries out group after group: group boundaries, compact rows, source tokens.
#[allow(clippy::needless_range_loop)] // the loop indices are begin()'s entry numbers
pub(super) fn pack_groups(d: &mut Dispatch, group_of: &[i32], k: i64) {
    for g in 0..d.groups.len() {
        d.start.push(d.dst.len() as i32);
        for i in 0..group_of.len() {
            if group_of[i] == g as i32 {
                // The grouped kernels read the activation from `tok`, so their output row can instead be
                // packed densely for the link back.
                d.original_row.push(i as i32);
                d.dst.push(d.dst.len() as i32);
                d.tok.push((i as i64 / k) as i32);
            }
        }
    }
    d.start.push(d.dst.len() as i32);
}
