//! The path through the bitshift trellis with the smallest squared distance to a sequence of targets.
//!
//! State `s` followed by symbol `c` gives state `(s << 3 | c)` cut to 12 bits. So the 8 states entering the successors
//! of one node differ in their oldest symbol only, and the other 9 bits name the node: the best of those predecessors
//! is found once per node and reused for all 8 successors.

use super::{BRANCHES, NODES, STATES, SYMBOL_BITS};
use crate::expert_file::BLOCK_WEIGHTS;

/// Where a path may start and end.
#[derive(Clone, Copy)]
pub(super) enum Ends {
    /// Any state before the first symbol, any state after the last.
    Free,
    /// The state before the first symbol and the state after the last both name this node, which makes the path close
    /// on itself.
    Overlap(usize),
}

impl Ends {
    fn allows(self, state: usize) -> bool {
        match self {
            Ends::Free => true,
            Ends::Overlap(node) => state % NODES == node,
        }
    }
}

/// Buffers of one search thread.
pub(super) struct Workspace {
    cost: Vec<f32>,
    next: Vec<f32>,
    /// The chosen oldest symbol of the predecessor, per step and node.
    back: Vec<u8>,
}

impl Workspace {
    pub(super) fn new() -> Self {
        Self { cost: vec![0.0; STATES], next: vec![0.0; STATES], back: vec![0; BLOCK_WEIGHTS * NODES] }
    }
}

/// `values[s]` is the reconstruction of state `s`; `path[i]` receives the state that reproduces `targets[i]`.
pub(super) fn search(values: &[f32], targets: &[f32], ends: Ends, ws: &mut Workspace, path: &mut [u16]) {
    for (state, cost) in ws.cost.iter_mut().enumerate() {
        *cost = if ends.allows(state) { 0.0 } else { f32::INFINITY };
    }
    for (step, &target) in targets.iter().enumerate() {
        advance(values, target, step, ws);
    }
    trace_back(ends, targets.len(), ws, path);
}

/// One symbol: the best predecessor of every node, then the cost of each of its successors.
fn advance(values: &[f32], target: f32, step: usize, ws: &mut Workspace) {
    let back = &mut ws.back[step * NODES..(step + 1) * NODES];
    let successors = ws.next.chunks_exact_mut(BRANCHES).zip(values.chunks_exact(BRANCHES));
    for (node, ((next, values), back)) in successors.zip(back).enumerate() {
        let (mut best, mut oldest) = (ws.cost[node], 0u8);
        for symbol in 1..BRANCHES {
            let cost = ws.cost[symbol * NODES + node];
            if cost < best {
                (best, oldest) = (cost, symbol as u8);
            }
        }
        *back = oldest;
        for (next, &value) in next.iter_mut().zip(values) {
            let distance = target - value;
            *next = best + distance * distance;
        }
    }
    std::mem::swap(&mut ws.cost, &mut ws.next);
}

fn trace_back(ends: Ends, steps: usize, ws: &Workspace, path: &mut [u16]) {
    let mut state = (0..STATES)
        .filter(|&s| ends.allows(s))
        .min_by(|&a, &b| ws.cost[a].total_cmp(&ws.cost[b]))
        .unwrap_or(0);
    for step in (0..steps).rev() {
        path[step] = state as u16;
        let node = state >> SYMBOL_BITS;
        state = usize::from(ws.back[step * NODES + node]) * NODES + node;
    }
}

/// A path that closes on itself (the paper's two-search approximation): a free search over the targets rotated by half
/// puts the seam in the middle, and its node at the seam is then fixed at both ends of the real search.
pub(super) fn search_tail_biting(values: &[f32], targets: &[f32], ws: &mut Workspace, path: &mut [u16]) {
    let half = targets.len() / 2;
    let mut rotated = [0.0f32; BLOCK_WEIGHTS];
    rotated[..targets.len() - half].copy_from_slice(&targets[half..]);
    rotated[targets.len() - half..targets.len()].copy_from_slice(&targets[..half]);
    search(values, &rotated[..targets.len()], Ends::Free, ws, path);
    // The rotated step of the last real target.
    let seam = usize::from(path[targets.len() - half - 1]) % NODES;
    search(values, targets, Ends::Overlap(seam), ws, path);
}
