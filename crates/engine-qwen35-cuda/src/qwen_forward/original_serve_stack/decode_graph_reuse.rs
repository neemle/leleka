//! When the assembled decode graphs may be kept for the next request (`LELEKA_DECODE_GRAPH_REUSE`, off by default;
//! docs/experiments/decode-graph-reuse.md).
//!
//! A captured graph holds the device and mapped-host ADDRESSES of every buffer its kernels touch, never the data, so a
//! graph set recorded for one request replays correctly in the next only when every address and every shape it was
//! recorded over is the same. `DecodeGraphKey` names those inputs; `GraphReuse` keeps one assembly together with the
//! key it was recorded for and hands it out again only for an equal key, after the assembly agreed to be re-armed with
//! the new request's seed. Anything else - a changed key, a refused re-arm, a request that did not end cleanly -
//! retires the held assembly and records a new one. There is no path that replays a graph set for a key it was not
//! recorded for.
//!
//! `Reusable::rearm` is the contract of the verify bank's re-arm API (`reset_for_new_request`, the part of the feature
//! that lives in the speed session's files); the lifecycle fake implements it, the real assembly does not yet, so the
//! stack states at `open` that the switch is refused and records every request as before.

use std::mem;

/// Everything the recorded decode graphs are specific to. Two requests may share a recording only when their keys are
/// equal. The two epochs are counters of the owners of the physical buffers: each owner bumps its counter whenever it
/// frees, moves or reallocates a buffer a window graph reads or writes in place (`MoeWeightCache::pin_epoch`,
/// the QSA journal's `OwnersFingerprint`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodeGraphKey {
    /// The widest recorded window (a graph per T = 1..=`max_t`, plus the commit graph).
    pub(crate) max_t: usize,
    /// The cell budget the verifier arena and the QSA journals are sized for.
    pub(crate) max_cells: usize,
    /// How the window stages the PCIe share of the experts: 0 DMA, 2 copy kernel (baked into the graph).
    pub(crate) pcie_mode: u8,
    /// Whether a VRAM expert tier stands behind the windows.
    pub(crate) tier: bool,
    /// The decode top-k as a thread-block cluster, as resolved for the card (the graph holds the kernel choice).
    pub(crate) cluster_topk: bool,
    /// The shared experts and routers the windows read in place (MoE and dense caches).
    pub(crate) weights_epoch: u64,
    /// The twelve resident QSA index images and mapped K/V journals, the PLE history and the canonical GDN image.
    pub(crate) owners_epoch: u64,
}

impl DecodeGraphKey {
    /// The name of the first input that differs from `other`, or `None` for equal keys.
    pub(crate) fn first_difference(&self, other: &Self) -> Option<&'static str> {
        let checks = [
            ("max_t", self.max_t != other.max_t),
            ("max_cells", self.max_cells != other.max_cells),
            ("pcie_mode", self.pcie_mode != other.pcie_mode),
            ("expert tier", self.tier != other.tier),
            ("cluster top-k", self.cluster_topk != other.cluster_topk),
            ("weights epoch", self.weights_epoch != other.weights_epoch),
            ("owners epoch", self.owners_epoch != other.owners_epoch),
        ];
        checks.into_iter().find_map(|(name, differs)| differs.then_some(name))
    }
}

/// A recorded decode assembly the policy can keep between requests. `S` is what the next request seeds it with (the
/// session's recurrent priors and PLE prior).
pub(crate) trait Reusable<S> {
    /// Make the assembly ready for the next request: drain both streams, reseed the canonical GDN image and the PLE
    /// history in place, reset the bank's window state and every flag the graphs wait on. `false` refuses: the assembly
    /// is then retired, never replayed.
    fn rearm(&mut self, seed: &S) -> bool;
}

/// Why a request got a freshly recorded assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// The switch is off.
    Disabled,
    /// Nothing was held (first request, or the previous one ended without releasing its assembly).
    NothingHeld,
    /// The held assembly was recorded for another key; the name of the first input that differs.
    KeyChanged(&'static str),
    /// The held assembly refused to be re-armed.
    RearmRefused,
}

/// How a request got its assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Armed {
    /// The assembly kept from the previous request, re-armed.
    Reused,
    /// A new recording.
    Recorded(Why),
}

/// One assembly kept between requests, with the key it was recorded for.
pub(crate) struct GraphReuse<A> {
    enabled: bool,
    held: Option<(DecodeGraphKey, A)>,
}

impl<A> GraphReuse<A> {
    pub(crate) fn new(enabled: bool) -> Self {
        Self { enabled, held: None }
    }

    /// The assembly for a request over `key`: the held one when the key is equal and it re-arms with `seed`, else
    /// `record()`'s. The held assembly is taken out in every case (a request owns its assembly while it runs).
    pub(crate) fn acquire<S, E>(
        &mut self,
        (key, seed): (&DecodeGraphKey, &S),
        record: impl FnOnce() -> Result<A, E>,
    ) -> Result<(A, Armed), E>
    where
        A: Reusable<S>,
    {
        let why = match self.held.take() {
            _ if !self.enabled => Why::Disabled,
            None => Why::NothingHeld,
            Some((held_for, mut assembly)) => match held_for.first_difference(key) {
                Some(name) => Why::KeyChanged(name),
                None if assembly.rearm(seed) => return Ok((assembly, Armed::Reused)),
                None => Why::RearmRefused,
            },
        };
        record().map(|assembly| (assembly, Armed::Recorded(why)))
    }

    /// The request ended cleanly: keep its assembly for the next one (a disabled policy drops it).
    pub(crate) fn release(&mut self, key: &DecodeGraphKey, assembly: A) {
        if self.enabled {
            self.held = Some((*key, assembly));
        }
    }

    /// Retire the held assembly (a lost owner, a reconfigure, a request that failed).
    pub(crate) fn invalidate(&mut self) {
        drop(mem::take(&mut self.held));
    }

    /// Whether an assembly is held.
    pub(crate) fn is_held(&self) -> bool {
        self.held.is_some()
    }
}

/// The one line `open` writes when the switch is on while the stack cannot keep an assembly yet.
pub(crate) fn refusal_line(requested: bool) -> Option<&'static str> {
    requested.then_some(
        "decode graph reuse (LELEKA_DECODE_GRAPH_REUSE) requested: refused, the verify bank has no re-arm API and the \
         assembly still borrows the stack (docs/experiments/decode-graph-reuse.md); every request records its graphs",
    )
}
