//! The model of the device and of the draft step the tests run: memory, the single and batched kernels, schedules, and
//! the checks of one step in program order.
use super::*;
use std::collections::BTreeMap;

const BLOCK: u32 = THREADS;

// ------------------------------------------------------------------------------------- memory and kernels

/// Device memory of the model: f32 buffers, Q8_1 scale pairs, and the status words by address.
#[derive(Clone, Default)]
pub(super) struct Memory {
    pub(super) floats: BTreeMap<u64, Vec<f32>>,
    pub(super) scales: BTreeMap<u64, Vec<[f32; 2]>>,
    pub(super) flags: BTreeMap<u64, u32>,
}

impl Memory {
    /// `atomicOr(status, 1)` of the thread that found a non-finite value.
    fn raise(&mut self, flag: u64) {
        *self.flags.entry(flag).or_insert(0) |= 1;
    }
    fn bad(&self, kind: CheckKind, data: u64, i: usize) -> bool {
        match kind {
            CheckKind::Finite => !self.floats[&data][i].is_finite(),
            CheckKind::Q8Scale => self.scales[&data][i].iter().any(|v| !v.is_finite()),
        }
    }
    /// The grid-stride loop of one entry, for every (block, thread) of grid `x`; the body of both kernels.
    fn entry(&mut self, (kind, data, count, flag): (CheckKind, u64, u32, u64), x: u32) {
        for block in 0..x {
            for thread in 0..BLOCK {
                let mut i = block * BLOCK + thread;
                while i < count {
                    if self.bad(kind, data, i as usize) {
                        self.raise(flag);
                    }
                    i += x * BLOCK;
                }
            }
        }
    }
    /// The separate launch: `mtp_original_finite` or `mtp_original_q8_guard`.
    pub(super) fn single(&mut self, c: &Check) {
        self.entry((c.kind, c.data, c.count, c.flag), c.single_grid());
    }
    /// `mtp_original_check_batch`, decoded from the descriptor words only, as the kernel does.
    pub(super) fn batch(&mut self, launch: &BatchLaunch) {
        let w = &launch.words;
        for e in 0..launch.grid[1] as usize {
            assert!(e < w[0] as usize, "a block row past the entry count returns");
            let meta = w[2 + ENTRY_WORDS * e];
            let kind = if meta >> 32 == 1 { CheckKind::Q8Scale } else { CheckKind::Finite };
            self.entry((kind, w[1 + ENTRY_WORDS * e], meta as u32, w[3 + ENTRY_WORDS * e]), launch.grid[0]);
        }
    }
}

// ------------------------------------------------------------------------------------------- schedules

/// A kernel that (re)writes buffers, a separate check, or a batch of checks.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Op {
    Kernel(usize, Vec<u64>),
    Check(Check),
    Batch(Vec<Check>),
}

pub(super) fn view(op: &Op) -> Option<Check> {
    match op {
        Op::Check(c) => Some(*c),
        _ => None,
    }
}

pub(super) fn merge(ops: Vec<Op>, keep: usize) -> Vec<Op> {
    merge_adjacent(ops, keep, view, |checks| Ok(Op::Batch(checks.to_vec()))).unwrap()
}

/// The separate schedule a merged one stands for.
pub(super) fn expand(ops: &[Op]) -> Vec<Op> {
    ops.iter()
        .flat_map(|op| match op {
            Op::Batch(checks) => checks.iter().copied().map(Op::Check).collect(),
            other => vec![other.clone()],
        })
        .collect()
}

/// A non-finite value placed in `buffer[element]` right after kernel `after` wrote it.
#[derive(Clone, Copy)]
pub(super) struct Fault {
    pub(super) after: usize,
    pub(super) buffer: u64,
    pub(super) element: usize,
    pub(super) value: f32,
}

pub(super) fn write(memory: &mut Memory, buffer: u64, fault: Option<Fault>, kernel: usize) {
    if let Some(v) = memory.floats.get_mut(&buffer) {
        v.fill(1.0);
    }
    if let Some(v) = memory.scales.get_mut(&buffer) {
        v.fill([0.5, 2.0]);
    }
    let Some(f) = fault.filter(|f| f.after == kernel && f.buffer == buffer) else { return };
    if let Some(v) = memory.floats.get_mut(&buffer) {
        let len = v.len();
        v[f.element % len] = f.value;
    }
    if let Some(v) = memory.scales.get_mut(&buffer) {
        let len = v.len();
        v[f.element / 2 % len][f.element % 2] = f.value;
    }
}

pub(super) fn run(ops: &[Op], blank: &Memory, fault: Option<Fault>) -> BTreeMap<u64, u32> {
    let mut memory = blank.clone();
    for op in ops {
        match op {
            Op::Kernel(id, buffers) => buffers.iter().for_each(|b| write(&mut memory, *b, fault, *id)),
            Op::Check(c) => memory.single(c),
            Op::Batch(checks) => memory.batch(&encode(checks).unwrap()),
        }
    }
    memory.flags
}

// ----------------------------------------------------------------------------------- the draft step

pub(super) const FLAGS: u64 = 0x9000_0000;
pub(super) const SCRATCH: u64 = 0x1000_0000;

pub(super) fn flag(slot: u64) -> u64 {
    FLAGS + 4 * slot
}
pub(super) fn buf(i: u64) -> u64 {
    SCRATCH + 0x10_0000 * i
}
pub(super) fn finite(i: u64, count: u32, slot: u64) -> Op {
    Op::Check(Check { kind: CheckKind::Finite, data: buf(i), count, flag: flag(slot) })
}
pub(super) fn q8(i: u64, count: u32, slot: u64) -> Op {
    Op::Check(Check { kind: CheckKind::Q8Scale, data: buf(i), count, flag: flag(slot) })
}
pub(super) fn kernel(id: usize, writes: &[u64]) -> Op {
    Op::Kernel(id, writes.iter().map(|i| buf(*i)).collect())
}

/// The checked buffers with their sizes: floats, or Q8_1 blocks for the ones in `Q8`.
pub(super) const SIZES: [(u64, usize); 13] = [
    (0, 12288),
    (1, 6144),
    (2, 6144),
    (3, 6144),
    (4, 2560),
    (5, 10240),
    (6, 10240),
    (7, 320),
    (8, 4),
    (9, 2560),
    (10, 640),
    (11, 640),
    (12, 1),
];
pub(super) const Q8: [(u64, usize); 2] = [(20, 192), (21, 20)];

pub(super) fn blank() -> Memory {
    let mut m = Memory::default();
    for (i, n) in SIZES {
        m.floats.insert(buf(i), vec![1.0; n]);
    }
    for (i, n) in Q8 {
        m.scales.insert(buf(i), vec![[0.5, 2.0]; n]);
    }
    m
}

/// The checks of one draft step in the order of the program: the prefix (with its run of five guards after the GR
/// block) and the tail (with its runs of five after the MLP GR and of two after the shared gate and up), the kernels
/// between written as buffer writers. Buffers 1, 5, 6, 7 and 8 are written more than once, like `qcur`, `r`, `xn` and
/// `lo`.
pub(super) fn draft_step() -> Vec<Op> {
    [prefix_part(), tail_part()].concat()
}

/// The scalar prefix: its guards, with the run of five after the GR block.
pub(super) fn prefix_part() -> Vec<Op> {
    vec![
        kernel(0, &[9]),
        finite(9, 2560, 0),
        kernel(1, &[5]),
        finite(5, 10240, 1),
        kernel(2, &[20]),
        q8(20, 192, 2),
        kernel(3, &[6]),
        finite(6, 10240, 3),
        kernel(4, &[6, 7, 8, 9, 12]),
        finite(8, 4, 6),
        finite(6, 10240, 6),
        finite(7, 320, 7),
        finite(12, 1, 7),
        finite(9, 2560, 8),
        kernel(5, &[10]),
        finite(10, 640, 10),
        kernel(6, &[11]),
        finite(11, 640, 11),
    ]
}

/// The tail: attention and gate, the MLP GR with its run of five, the router and experts, the shared expert with its
/// run of two, the combine.
pub(super) fn tail_part() -> Vec<Op> {
    vec![
        kernel(7, &[0]),
        finite(0, 12288, 0),
        kernel(8, &[1]),
        finite(1, 6144, 1),
        kernel(9, &[1]),
        finite(1, 6144, 2),
        kernel(10, &[2, 3]),
        finite(2, 6144, 3),
        kernel(11, &[4]),
        finite(3, 6144, 4),
        kernel(17, &[21]),
        q8(21, 20, 5),
        kernel(12, &[4]),
        finite(4, 2560, 6),
        kernel(13, &[5, 6, 7, 8, 12]),
        finite(5, 10240, 7),
        finite(6, 10240, 8),
        finite(7, 320, 9),
        finite(8, 4, 10),
        finite(9, 2560, 11),
        kernel(14, &[10]),
        finite(10, 640, 12),
        kernel(15, &[11]),
        finite(11, 640, 13),
        finite(12, 1, 13),
    ]
}

pub(super) fn checks_in(ops: &[Op]) -> usize {
    ops.iter().map(|op| expand(std::slice::from_ref(op)).iter().filter(|o| view(o).is_some()).count()).sum()
}

pub(super) fn launches_in(ops: &[Op]) -> usize {
    ops.len()
}
