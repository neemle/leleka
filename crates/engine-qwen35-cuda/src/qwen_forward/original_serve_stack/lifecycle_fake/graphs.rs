//! The decode graphs of the scripted device: what the reuse policy keeps between requests (test support only).
//!
//! `FakeGraphs` stands for the nine recorded window graphs and the commit graph. Recording costs `record_ms` on the
//! manual clock (the part of the request that `LELEKA_DECODE_GRAPH_REUSE` removes); a recording bakes the key it was
//! made for and the seed of its request, exactly as a captured graph bakes addresses, and a replay checks both, so a
//! graph set replayed for another key or without a re-arm fails the request instead of passing silently.
use super::super::decode_graph_reuse::{Armed, DecodeGraphKey, GraphReuse, Reusable};
use crate::qwen_forward::contract::Error;

/// What a request seeds the graphs with: the recurrent state the device stands at when its prompt is read.
pub(crate) type Seed = u64;

/// A recorded graph set of the fake.
pub(crate) struct FakeGraphs {
    baked: DecodeGraphKey,
    seeded: Seed,
    refuse_rearm: bool,
}

impl FakeGraphs {
    pub(crate) fn record(key: DecodeGraphKey, seed: Seed, refuse_rearm: bool) -> Self {
        Self { baked: key, seeded: seed, refuse_rearm }
    }

    /// The replay check of a captured graph: it runs only over the key it was recorded for, seeded for this request.
    pub(crate) fn replay(&self, key: &DecodeGraphKey, seed: Seed) -> Result<(), Error> {
        if self.baked != *key || self.seeded != seed {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}

impl Reusable<Seed> for FakeGraphs {
    fn rearm(&mut self, seed: &Seed) -> bool {
        if self.refuse_rearm {
            return false;
        }
        self.seeded = *seed;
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
    /// The re-arm of the next kept set refuses.
    pub(crate) refuse_rearm: bool,
    /// How the last request got its graphs.
    pub(crate) last: Option<Armed>,
}

impl GraphBook {
    pub(crate) fn new(enabled: bool) -> Self {
        Self { reuse: GraphReuse::new(enabled), recordings: 0, reuses: 0, refuse_rearm: false, last: None }
    }

    /// The graphs for a request over `key` and `seed`: a kept set or a recording.
    pub(crate) fn acquire(&mut self, key: &DecodeGraphKey, seed: Seed) -> Result<(FakeGraphs, Armed), Error> {
        let (refuse, recordings) = (self.refuse_rearm, &mut self.recordings);
        let record = || {
            *recordings += 1;
            Ok::<_, Error>(FakeGraphs::record(*key, seed, refuse))
        };
        let (graphs, armed) = self.reuse.acquire((key, &seed), record)?;
        self.reuses += usize::from(armed == Armed::Reused);
        self.last = Some(armed);
        Ok((graphs, armed))
    }

    /// The request ended cleanly: its graphs are kept (when the switch is on).
    pub(crate) fn release(&mut self, key: &DecodeGraphKey, graphs: FakeGraphs) {
        self.reuse.release(key, graphs);
    }

    pub(crate) fn invalidate(&mut self) {
        self.reuse.invalidate();
    }

    pub(crate) fn is_held(&self) -> bool {
        self.reuse.is_held()
    }
}
