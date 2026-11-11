//! Strata's `PcieAuto` (generate.cpp `struct PcieAuto`, 0.2.6) as a pure policy: no clock, no device, no environment.
//!
//! What it decides: the PCIe share of a group's missed experts (the rest of the misses run on the CPU pool). The
//! balance share is `link / (link + 1.85 x pool rate)`: `link` is the host-to-device bandwidth, the pool rate is the
//! routed-expert bytes over the pool's wall time per CPU-computed expert. The policy reads that pool time over a
//! window of decode rounds and moves the share to the balance, rounded to steps of 0.05 and kept inside 0.10..0.60.
//! At most three updates are made (after 48, then 96 and 96 more rounds), then the share stays where it is; a
//! reading of fewer than 300 CPU experts is not enough and the policy looks again (it gives up after 2000 rounds).
//! A new share must differ from the current one by 0.025 or more to be taken.
//!
//! Opt-in `LELEKA_ORIGINAL_SERVE_PCIE_AUTO`. The share decides which misses a CPU computes and which a GPU computes,
//! and the two round differently (docs/original-serve.md), so this is a placement-class change.

/// Strata's `PcieAuto::kPoolFactor`: how many times the CPU pool's byte rate the balance counts for.
pub(crate) const POOL_FACTOR: f64 = 1.85;
/// Rounds in the first window, and in each later one.
pub(crate) const FIRST_WINDOW_ROUNDS: u32 = 48;
pub(crate) const LATER_WINDOW_ROUNDS: u32 = 96;
/// Fewest CPU-computed experts a window must hold for its pool time to be read.
pub(crate) const MIN_WINDOW_EXPERTS: u64 = 300;
/// A window that never holds enough experts stops the policy after this many rounds.
pub(crate) const GIVE_UP_ROUNDS: u32 = 2000;
/// Updates made at most.
pub(crate) const MAX_UPDATES: u32 = 3;
/// The share is kept inside these bounds and on steps of `1 / SHARE_STEPS_PER_UNIT`.
pub(crate) const MIN_SHARE: f64 = 0.10;
pub(crate) const MAX_SHARE: f64 = 0.60;
const SHARE_STEPS_PER_UNIT: f64 = 20.0;
/// A share closer than this to the current one is left alone.
pub(crate) const DEAD_BAND: f64 = 0.025;
/// Host-to-device bandwidth Strata's start-up probe read on the RTX 5090 server (parity-audit-5090.md, row 5).
pub(crate) const DEFAULT_LINK_GBPS: f64 = 47.5;

/// What the policy needs to know about the machine, fixed for the life of the process.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PcieAutoInputs {
    /// Host-to-device bandwidth in GB/s (Strata probes it at start-up; here it is configured).
    pub(crate) link_gbps: f64,
    /// Mean routed-expert blob size over the layers, in bytes.
    pub(crate) blob_bytes: f64,
}

/// What the CPU pool did: wall microseconds spent computing, and the distinct experts it computed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PoolWork {
    pub(crate) micros: f64,
    pub(crate) experts: u64,
}

impl PoolWork {
    fn add(&mut self, other: PoolWork) {
        self.micros += other.micros;
        self.experts += other.experts;
    }
}

/// A new share and the reading it came from (for the operator line).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ShareChange {
    pub(crate) pcie_num: u32,
    pub(crate) fraction: f64,
    pub(crate) micros_per_expert: f64,
    pub(crate) pool_gbps: f64,
}

/// The controller: the current share in 256ths and the pool time read so far.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StrataPcieAuto {
    inputs: PcieAutoInputs,
    pcie_num: u32,
    live: bool,
    round: Option<PoolWork>,
    window: PoolWork,
    rounds: u32,
    updates: u32,
}

/// `pcie_num = clamp(round(share * 256), 0, 256)`, as `ExpertTierConfig::pcie_num`.
fn num_of(share: f64) -> u32 {
    (share * 256.0 + 0.5).clamp(0.0, 256.0) as u32
}

/// The balance share for a link and a pool rate, on the 0.05 grid inside the bounds.
pub(crate) fn balanced_share(link_gbps: f64, pool_gbps: f64) -> f64 {
    let balance = link_gbps / (link_gbps + POOL_FACTOR * pool_gbps);
    ((balance * SHARE_STEPS_PER_UNIT).round() / SHARE_STEPS_PER_UNIT).clamp(MIN_SHARE, MAX_SHARE)
}

impl StrataPcieAuto {
    pub(crate) fn new(inputs: PcieAutoInputs, start_num: u32) -> Self {
        Self {
            inputs,
            pcie_num: start_num,
            live: true,
            round: None,
            window: PoolWork::default(),
            rounds: 0,
            updates: 0,
        }
    }
    /// The PCIe share in 256ths the next group is split with.
    pub(crate) fn pcie_num(&self) -> u32 {
        self.pcie_num
    }
    /// Whether the policy can still move the share.
    pub(crate) fn live(&self) -> bool {
        self.live
    }
    /// One group's CPU work (the pool's wall time and experts), added to the round that is running.
    pub(crate) fn note_group(&mut self, work: PoolWork) {
        if self.live {
            self.round.get_or_insert_with(PoolWork::default).add(work);
        }
    }
    /// A round boundary: the round that ended joins the window; at the window's size the share may move. A round in
    /// which the pool ran no group (the boundary before a request's first round) is not a round.
    pub(crate) fn end_round(&mut self) -> Option<ShareChange> {
        let work = self.round.take()?;
        self.window.add(work);
        self.rounds += 1;
        let needed = if self.updates == 0 { FIRST_WINDOW_ROUNDS } else { LATER_WINDOW_ROUNDS };
        if self.rounds < needed {
            return None;
        }
        if self.window.experts < MIN_WINDOW_EXPERTS {
            self.live = self.rounds < GIVE_UP_ROUNDS;
            return None;
        }
        let read = std::mem::take(&mut self.window);
        self.rounds = 0;
        self.updates += 1;
        self.live = self.updates < MAX_UPDATES;
        self.retarget(read)
    }
    fn retarget(&mut self, read: PoolWork) -> Option<ShareChange> {
        let PcieAutoInputs { link_gbps, blob_bytes } = self.inputs;
        let micros_per_expert = read.micros / read.experts as f64;
        let readable = micros_per_expert > 1.0 && blob_bytes > 0.0 && link_gbps > 0.0;
        if !readable {
            return None;
        }
        let pool_gbps = blob_bytes / (micros_per_expert * 1e-6) / 1e9;
        let fraction = balanced_share(link_gbps, pool_gbps);
        if (fraction - f64::from(self.pcie_num) / 256.0).abs() < DEAD_BAND {
            return None;
        }
        self.pcie_num = num_of(fraction);
        Some(ShareChange { pcie_num: self.pcie_num, fraction, micros_per_expert, pool_gbps })
    }
}

impl ShareChange {
    /// The operator line of an update: what the pool took, what the link is, the share it was and the share it is.
    pub(crate) fn operator_line(&self, (was_num, link_gbps): (u32, f64), last: bool) -> String {
        format!(
            "leleka-serve PCIe share (LELEKA_ORIGINAL_SERVE_PCIE_AUTO): the CPU pool takes {:.0} us per computed \
             expert ({:.1} GB/s of expert bytes), the link {:.1} GB/s -> pcie_frac {:.2} (pcie_num {} -> {}, was \
             {:.2}){}",
            self.micros_per_expert,
            self.pool_gbps,
            link_gbps,
            self.fraction,
            was_num,
            self.pcie_num,
            f64::from(was_num) / 256.0,
            if last { "; last update" } else { "" },
        )
    }
}
