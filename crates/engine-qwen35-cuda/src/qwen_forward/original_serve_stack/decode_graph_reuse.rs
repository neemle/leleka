//! When the assembled decode graphs may be kept for the next request (`LELEKA_DECODE_GRAPH_REUSE`, off by default).
//!
//! A captured graph holds the device and mapped-host ADDRESSES of every buffer its kernels touch, never the data, so a
//! graph set recorded for one request replays correctly in the next only when every address and every shape it was
//! recorded over is the same. `DecodeGraphKey` names those inputs; `GraphReuse` keeps one assembly together with the
//! key it was recorded for and hands it out again only for an equal key, after the assembly agreed to be re-armed with
//! the new request's seed. Anything else - a changed key, a refused re-arm, a request that did not end cleanly -
//! retires the held assembly and records a new one. There is no path that replays a graph set for a key it was not
//! recorded for.
//!
//! `HeldAssembly` is what the stack needs from a kept assembly: park it at the end of a request, lend the QSA owners
//! back to the prompt executor (`OriginalVerifyQsaJournal::lend`), receive them for the next request (`take_back`,
//! which refuses owners at other addresses) and re-arm it with the new seed (the verify bank's `rearm`, the speed
//! session's part). The lifecycle fake implements all four; the real assembly implements the owner loan and refuses
//! `park` and `rearm` until the bank has them, so the stack states at `open` that the switch is refused and records
//! every request as before.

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
    /// The windows were recorded without the PCIe and CPU legs (every routed expert has a VRAM slot).
    pub(crate) resident_only: bool,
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
            ("resident-only windows", self.resident_only != other.resident_only),
            ("expert tier", self.tier != other.tier),
            ("cluster top-k", self.cluster_topk != other.cluster_topk),
            ("weights epoch", self.weights_epoch != other.weights_epoch),
            ("owners epoch", self.owners_epoch != other.owners_epoch),
        ];
        checks.into_iter().find_map(|(name, differs)| differs.then_some(name))
    }
}

/// A recorded decode assembly the stack can keep between requests. `S` is what the next request seeds it with (the
/// session's recurrent priors and PLE prior), `O` the twelve QSA owners that travel between the assembly's journal and
/// the prompt executor.
pub(crate) trait HeldAssembly<S, O> {
    /// End of a request: both streams drained, every pending commit waited. `false` refuses: the assembly is retired.
    fn park(&mut self) -> bool;
    /// Hand the QSA owners out to the executor, keeping the assembly (and its graphs). `None`: they could not leave.
    fn lend(&mut self) -> Option<O>;
    /// Receive the owners for the next request. Owners at other addresses than the lent ones are refused and returned.
    fn take_back(&mut self, owners: O) -> Result<(), O>;
    /// Start of the next request: reseed the images in place and reset the window state and every flag. `false`
    /// refuses: the assembly is then retired, never replayed. Called with the owners home.
    fn rearm(&mut self, seed: &S) -> bool;
}

/// Why a request got a freshly recorded assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// The switch is off.
    Disabled,
    /// Nothing was held (first request, or the previous one ended without keeping its assembly).
    NothingHeld,
    /// The held assembly was recorded for another key; the name of the first input that differs.
    KeyChanged(&'static str),
    /// The owners that came back are not at the addresses the graphs bound.
    OwnersChanged,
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

/// The start of a request: the kept assembly, or the owners back with the caller to record a new one.
pub(crate) enum Began<A, O> {
    /// The kept assembly, the owners inside it, re-armed.
    Reused(A),
    /// Record: the owners are the caller's again; `why` names the reason.
    Record { owners: O, why: Why },
    /// A refused re-arm could not give the owners back: the stack has lost them and is broken.
    Lost,
}

/// The end of a request.
pub(crate) enum Ended<A> {
    /// The assembly is kept, the owners are home.
    Kept,
    /// The assembly is not kept. `owners_home`: the owners were already handed back (then close the assembly without
    /// recovering them); otherwise they are still inside it and the existing teardown recovers them.
    Retire { assembly: A, owners_home: bool },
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

    /// Whether the switch is on.
    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }

    /// The start of a request over `key`, `seed` and the owners the executor gives: the held assembly when the key is
    /// equal, the owners came back at the same addresses and it re-arms; otherwise the held assembly is retired
    /// (`retire` runs first: the MTP drafter's bindings to its bank are released before the bank closes) and the owners
    /// go back to the caller to record a new one.
    pub(crate) fn begin<S, O>(
        &mut self,
        (key, seed): (&DecodeGraphKey, &S),
        owners: O,
        mut retire: impl FnMut(),
    ) -> Began<A, O>
    where
        A: HeldAssembly<S, O>,
    {
        let Some((held_for, mut assembly)) = self.held.take() else {
            let why = if self.enabled { Why::NothingHeld } else { Why::Disabled };
            return Began::Record { owners, why };
        };
        if let Some(name) = held_for.first_difference(key) {
            retire();
            return Began::Record { owners, why: Why::KeyChanged(name) };
        }
        if let Err(owners) = assembly.take_back(owners) {
            retire();
            return Began::Record { owners, why: Why::OwnersChanged };
        }
        if assembly.rearm(seed) {
            return Began::Reused(assembly);
        }
        let lent = assembly.lend();
        retire();
        lent.map_or(Began::Lost, |owners| Began::Record { owners, why: Why::RearmRefused })
    }

    /// The end of a clean request: park the assembly, lend the owners back through `home` and keep it. Anything that
    /// fails retires it (the caller tears it down as it does with the switch off).
    pub(crate) fn end<S, O>(&mut self, key: &DecodeGraphKey, mut assembly: A, home: impl FnOnce(O) -> bool) -> Ended<A>
    where
        A: HeldAssembly<S, O>,
    {
        if !self.enabled || !assembly.park() {
            return Ended::Retire { assembly, owners_home: false };
        }
        let Some(owners) = assembly.lend() else {
            return Ended::Retire { assembly, owners_home: false };
        };
        if !home(owners) {
            return Ended::Retire { assembly, owners_home: true };
        }
        self.held = Some((*key, assembly));
        Ended::Kept
    }

    /// Retire the held assembly (a lost owner, a reconfigure, a narrowed window), after `retire` released the drafter.
    pub(crate) fn invalidate(&mut self, retire: impl FnOnce()) {
        if let Some(held) = self.held.take() {
            retire();
            drop(held);
        }
    }

    /// The kept assembly, for a test that reads its state.
    pub(crate) fn held(&self) -> Option<&A> {
        self.held.as_ref().map(|(_, assembly)| assembly)
    }

    /// Whether an assembly is held.
    pub(crate) fn is_held(&self) -> bool {
        self.held.is_some()
    }
}

/// The one line `open` writes when the switch is on.
pub(crate) fn enabled_line(requested: bool) -> Option<&'static str> {
    requested.then_some(concat!(
        "decode graph reuse (LELEKA_DECODE_GRAPH_REUSE) on: the assembled decode graphs are kept across requests ",
        "while their key is unchanged and the verify bank re-arms (spec node experiments/decode-graph-reuse.md)",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    type Log = Rc<RefCell<Vec<&'static str>>>;

    /// An assembly that logs what the policy asks of it. `owners` stands for the QSA owners it holds while lent out
    /// (`None`); `moved` makes `take_back` refuse; `rearm_ok` / `lend_ok` script the rest.
    struct Probe {
        log: Log,
        home: Option<u32>,
        moved: bool,
        rearm_ok: bool,
        lend_ok: bool,
    }

    impl Probe {
        fn new(log: &Log) -> Self {
            Self { log: Rc::clone(log), home: Some(1), moved: false, rearm_ok: true, lend_ok: true }
        }
    }

    impl Drop for Probe {
        fn drop(&mut self) {
            self.log.borrow_mut().push("drop");
        }
    }

    impl HeldAssembly<(), u32> for Probe {
        fn park(&mut self) -> bool {
            self.log.borrow_mut().push("park");
            true
        }
        fn lend(&mut self) -> Option<u32> {
            self.log.borrow_mut().push("lend");
            self.lend_ok.then(|| self.home.take()).flatten()
        }
        fn take_back(&mut self, owners: u32) -> Result<(), u32> {
            self.log.borrow_mut().push("take_back");
            if self.moved {
                return Err(owners);
            }
            self.home = Some(owners);
            Ok(())
        }
        fn rearm(&mut self, _: &()) -> bool {
            self.log.borrow_mut().push("rearm");
            self.rearm_ok
        }
    }

    fn key() -> DecodeGraphKey {
        DecodeGraphKey {
            max_t: 8,
            max_cells: 1 << 16,
            pcie_mode: 0,
            resident_only: false,
            tier: true,
            cluster_topk: true,
            weights_epoch: 0,
            owners_epoch: 0,
        }
    }

    /// A reuse that holds a probe: one request ended cleanly with the owners home (`home` took them).
    fn holding(log: &Log, configure: impl FnOnce(&mut Probe)) -> GraphReuse<Probe> {
        let mut reuse = GraphReuse::new(true);
        let mut probe = Probe::new(log);
        configure(&mut probe);
        let mut home = None;
        assert!(matches!(reuse.end(&key(), probe, |owners| home.replace(owners).is_none()), Ended::Kept));
        assert_eq!(home, Some(1));
        log.borrow_mut().clear();
        reuse
    }

    fn release(log: &Log) -> impl FnMut() + '_ {
        move || log.borrow_mut().push("release")
    }

    #[test]
    fn with_the_switch_off_the_policy_touches_nothing_and_keeps_nothing() {
        let log = Log::default();
        let mut reuse = GraphReuse::<Probe>::new(false);
        match reuse.begin((&key(), &()), 5, release(&log)) {
            Began::Record { owners: 5, why: Why::Disabled } => {}
            _ => panic!("a disabled policy hands the owners straight back"),
        }
        let mut home = None;
        let ended = reuse.end(&key(), Probe::new(&log), |owners| home.replace(owners).is_none());
        assert!(matches!(ended, Ended::Retire { owners_home: false, .. }), "the existing teardown recovers the owners");
        assert!(home.is_none() && !reuse.is_held());
        drop(ended);
        assert_eq!(*log.borrow(), ["drop"], "no park, no lend, no release, no re-arm");
    }

    #[test]
    fn a_changed_key_retires_the_assembly_after_the_drafter_let_go_of_its_bank() {
        let log = Log::default();
        let mut reuse = holding(&log, |_| {});
        let mut other = key();
        other.pcie_mode = 2;
        match reuse.begin((&other, &()), 7, release(&log)) {
            Began::Record { owners: 7, why: Why::KeyChanged("pcie_mode") } => {}
            _ => panic!("a changed key records again over the owners it was given"),
        }
        assert_eq!(*log.borrow(), ["release", "drop"], "the release comes first, then the bank closes");
        assert!(!reuse.is_held());
    }

    #[test]
    fn owners_at_other_addresses_retire_the_assembly_without_a_re_arm() {
        let log = Log::default();
        let mut reuse = holding(&log, |probe| probe.moved = true);
        match reuse.begin((&key(), &()), 9, release(&log)) {
            Began::Record { owners: 9, why: Why::OwnersChanged } => {}
            _ => panic!("the refused owners go back to the caller"),
        }
        assert_eq!(*log.borrow(), ["take_back", "release", "drop"]);
    }

    #[test]
    fn a_refused_re_arm_lends_the_owners_out_again_and_retires_the_assembly() {
        let log = Log::default();
        let mut reuse = holding(&log, |probe| probe.rearm_ok = false);
        match reuse.begin((&key(), &()), 9, release(&log)) {
            Began::Record { owners: 9, why: Why::RearmRefused } => {}
            _ => panic!("the owners the re-arm refused come back from the journal"),
        }
        assert_eq!(*log.borrow(), ["take_back", "rearm", "lend", "release", "drop"]);
    }

    #[test]
    fn owners_that_cannot_leave_after_a_refused_re_arm_are_a_lost_stack() {
        let log = Log::default();
        let mut reuse = holding(&log, |probe| probe.rearm_ok = false);
        reuse.held.as_mut().unwrap().1.lend_ok = false;
        assert!(matches!(reuse.begin((&key(), &()), 9, release(&log)), Began::Lost));
        assert_eq!(*log.borrow(), ["take_back", "rearm", "lend", "release", "drop"]);
    }

    #[test]
    fn a_clean_request_is_kept_and_the_next_one_re_arms_it() {
        let log = Log::default();
        let mut reuse = holding(&log, |_| {});
        assert!(reuse.is_held());
        let began = reuse.begin((&key(), &()), 1, release(&log));
        assert!(matches!(began, Began::Reused(_)));
        assert_eq!(*log.borrow(), ["take_back", "rearm"], "nothing is released while the bank is kept");
    }

    #[test]
    fn invalidating_releases_the_drafter_before_the_bank_closes() {
        let log = Log::default();
        let mut reuse = holding(&log, |_| {});
        reuse.invalidate(|| log.borrow_mut().push("release"));
        assert_eq!(*log.borrow(), ["release", "drop"]);
        reuse.invalidate(|| log.borrow_mut().push("release"));
        assert_eq!(*log.borrow(), ["release", "drop"], "nothing held, nothing to release");
    }
}
