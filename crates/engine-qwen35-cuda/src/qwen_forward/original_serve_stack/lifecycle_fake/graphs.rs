//! The decode graphs of the scripted device: what the reuse policy keeps between requests (test support only).
//!
//! `FakeGraphs` stands for the nine recorded window graphs and the commit graph together with the verify bank they run
//! over. Recording costs `record_ms` on the manual clock (the part of the request that `LELEKA_DECODE_GRAPH_REUSE`
//! removes). A recording bakes the key it was made for, the address of the QSA owners and the seed of its request,
//! exactly as a captured graph bakes addresses, and the first window of a request checks all of them: a graph set
//! replayed for another key, over owners that moved, without a re-arm or over state the previous request left behind
//! fails the request instead of passing silently. The bank's `park` / `rearm` and the journal's `lend` / `take_back`
//! follow docs/experiments/decode-graph-reuse.md; the scenarios in `backend/lifecycle_tests/graphs.rs` are the ones the
//! real implementation must pass.
use super::super::decode_graph_reuse::{Armed, Began, DecodeGraphKey, Ended, GraphReuse, HeldAssembly};
use crate::qwen_forward::contract::Error;

/// What a request seeds the graphs with: the recurrent state the device stands at when its prompt is read.
pub(crate) type Seed = u64;

/// The QSA owners the prompt executor and the verifier journal pass between them; `address` stands for the device
/// addresses the graphs bind.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct FakeOwners {
    pub(crate) address: u64,
}

/// A window the bank ran, stamped with the bank's generation: a later generation refuses it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct WindowToken {
    generation: u64,
}

/// The state of the verify bank that a re-arm must reset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Bank {
    /// Advanced by every re-arm; windows of an older generation are refused.
    pub(crate) generation: u64,
    /// Windows and commits run since the recording or the last re-arm.
    pub(crate) windows: u64,
    pub(crate) commits: u64,
    /// The flag the graphs wait on: it counts up inside a request and must restart at zero.
    pub(crate) flags: u64,
    /// The canonical image: the seed it was last written with.
    pub(crate) canonical: Seed,
    /// Both streams drained (between `park` and `rearm`).
    pub(crate) parked: bool,
}

/// What a test makes the next recording refuse.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Refusals {
    pub(crate) park: bool,
    pub(crate) rearm: bool,
}

/// A recorded graph set of the fake.
pub(crate) struct FakeGraphs {
    baked: DecodeGraphKey,
    baked_owners: u64,
    owners: Option<FakeOwners>,
    refusals: Refusals,
    failed: bool,
    bank: Bank,
}

impl FakeGraphs {
    fn record(key: DecodeGraphKey, seed: Seed, owners: FakeOwners, refusals: Refusals) -> Self {
        let bank = Bank { generation: 1, windows: 0, commits: 0, flags: 0, canonical: seed, parked: false };
        Self { baked: key, baked_owners: owners.address, owners: Some(owners), refusals, failed: false, bank }
    }

    pub(crate) fn bank(&self) -> Bank {
        self.bank
    }

    /// The first window of a request: every address the graphs bound is the live one, the bank stands as a recording
    /// leaves it and holds this request's seed.
    pub(crate) fn replay(&self, key: &DecodeGraphKey, seed: Seed) -> Result<(), Error> {
        let owners_ok = self.owners.is_some_and(|o| o.address == self.baked_owners);
        let bank = &self.bank;
        let pristine = bank.windows == 0 && bank.commits == 0 && bank.flags == 0 && !bank.parked;
        if self.failed || self.baked != *key || !owners_ok || !pristine || bank.canonical != seed {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    /// The windows and commits of a request's rounds; returns the last window.
    pub(crate) fn run_rounds(&mut self, rounds: usize) -> WindowToken {
        for _ in 0..rounds {
            self.bank.windows += 1;
            self.bank.flags += 1;
            self.bank.commits += 1;
        }
        WindowToken { generation: self.bank.generation }
    }

    /// Whether the bank accepts a window run earlier.
    pub(crate) fn accepts(&self, window: WindowToken) -> bool {
        window.generation == self.bank.generation
    }

    /// Close the set: the owners come back when they are inside.
    fn close(self) -> Option<FakeOwners> {
        self.owners
    }
}

impl HeldAssembly<Seed, FakeOwners> for FakeGraphs {
    fn park(&mut self) -> bool {
        if self.refusals.park || self.failed || self.owners.is_none() {
            return false;
        }
        self.bank.parked = true;
        true
    }

    fn lend(&mut self) -> Option<FakeOwners> {
        self.owners.take()
    }

    fn take_back(&mut self, owners: FakeOwners) -> Result<(), FakeOwners> {
        if self.owners.is_some() || self.failed || owners.address != self.baked_owners {
            self.failed = true;
            return Err(owners);
        }
        self.owners = Some(owners);
        Ok(())
    }

    fn rearm(&mut self, seed: &Seed) -> bool {
        if self.refusals.rearm || self.failed || self.owners.is_none() || !self.bank.parked {
            return false;
        }
        let generation = self.bank.generation + 1;
        self.bank = Bank { generation, windows: 0, commits: 0, flags: 0, canonical: *seed, parked: false };
        true
    }
}

/// The policy plus the counters a test reads.
pub(crate) struct GraphBook {
    reuse: GraphReuse<FakeGraphs>,
    /// Graph sets recorded so far.
    pub(crate) recordings: usize,
    /// Requests that replayed a kept set.
    pub(crate) reuses: usize,
    /// Times the MTP drafter's bindings to the verifier's bank were released.
    pub(crate) drafter_releases: usize,
    /// What the next recording refuses (read when it is recorded).
    pub(crate) refusals: Refusals,
    /// How the last request got its graphs.
    pub(crate) last: Option<Armed>,
}

impl GraphBook {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            reuse: GraphReuse::new(enabled),
            recordings: 0,
            reuses: 0,
            drafter_releases: 0,
            refusals: Refusals::default(),
            last: None,
        }
    }

    /// The graphs for a request over `key`, `seed` and the owners the executor gives: a kept set or a recording.
    pub(crate) fn begin(
        &mut self,
        (key, seed): (&DecodeGraphKey, Seed),
        owners: FakeOwners,
    ) -> Result<(FakeGraphs, Armed), Error> {
        let releases = &mut self.drafter_releases;
        let (graphs, armed) = match self.reuse.begin((key, &seed), owners, || *releases += 1) {
            Began::Reused(graphs) => (graphs, Armed::Reused),
            Began::Record { owners, why } => {
                self.recordings += 1;
                (FakeGraphs::record(*key, seed, owners, self.refusals), Armed::Recorded(why))
            }
            Began::Lost => return Err(Error::IdentityMismatch),
        };
        self.reuses += usize::from(armed == Armed::Reused);
        self.last = Some(armed);
        Ok((graphs, armed))
    }

    /// The end of a clean request: the set is kept and the owners go home, or the set is retired.
    pub(crate) fn end(&mut self, key: &DecodeGraphKey, graphs: FakeGraphs, home: &mut Option<FakeOwners>) {
        match self.reuse.end(key, graphs, |owners| home.replace(owners).is_none()) {
            Ended::Kept => {}
            Ended::Retire { assembly, owners_home } => self.retire(assembly, owners_home, home),
        }
    }

    /// A request that failed or was cancelled: the set is retired, the owners go home.
    pub(crate) fn abandon(&mut self, graphs: FakeGraphs, home: &mut Option<FakeOwners>) {
        self.retire(graphs, false, home);
    }

    /// The drafter lets go of the bank, then the set closes and gives the owners back when they are inside.
    fn retire(&mut self, graphs: FakeGraphs, owners_home: bool, home: &mut Option<FakeOwners>) {
        self.drafter_releases += 1;
        let inside = graphs.close();
        if !owners_home {
            *home = inside;
        }
    }

    pub(crate) fn invalidate(&mut self) {
        let releases = &mut self.drafter_releases;
        self.reuse.invalidate(|| *releases += 1);
    }

    pub(crate) fn is_held(&self) -> bool {
        self.reuse.is_held()
    }

    /// The kept set.
    pub(crate) fn held(&self) -> Option<&FakeGraphs> {
        self.reuse.held()
    }

    /// The bank of the kept set.
    pub(crate) fn held_bank(&self) -> Option<Bank> {
        self.reuse.held().map(FakeGraphs::bank)
    }
}
