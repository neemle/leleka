//! Explicitly armed test-only owner wall times, inclusive of existing waits.
//! These nested totals are not additive costs or GPU kernel service times.

use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::rc::Rc;
use std::time::Instant;

#[derive(Clone, Copy)]
pub(super) enum Stage {
    Gdn,
    Qsa,
    Moe,
    Gr,
    MtpInput,
    Head,
}

const LABELS: [&str; 6] = ["gdn", "qsa", "moe", "gr", "mtp_input", "head"];

#[derive(Clone, Copy, Default)]
struct Totals {
    count: u64,
    total_ns: u64,
    max_ns: u64,
}

struct State {
    active: bool,
    generation: u64,
    in_flight: u64,
    invalid: bool,
    totals: [Totals; 6],
}

thread_local! {
    static STATE: RefCell<State> = const { RefCell::new(State {
        active: false,
        generation: 0,
        in_flight: 0,
        invalid: false,
        totals: [Totals { count: 0, total_ns: 0, max_ns: 0 }; 6],
    }) };
    static RECORDING_FAULT: Cell<bool> = const { Cell::new(false) };
}

/// Counts attempted producer scopes, including unsuccessful exits, not products.
pub(crate) struct Sample {
    pub(crate) label: &'static str,
    pub(crate) count: u64,
    pub(crate) total_ns: u64,
    pub(crate) max_ns: u64,
}

/// Call on the inference owner thread just before generation, after load/helpers.
pub(crate) fn arm() -> Result<(), &'static str> {
    STATE.with(|cell| {
        let mut state = cell.try_borrow_mut().map_err(|_| "profile borrowed")?;
        if state.active || state.in_flight != 0 {
            return Err("profile already armed");
        }
        let generation = state
            .generation
            .checked_add(1)
            .ok_or("profile generation overflow")?;
        state.generation = generation;
        state.totals = [Totals::default(); 6];
        state.invalid = false;
        RECORDING_FAULT.with(|fault| fault.set(false));
        state.active = true;
        Ok(())
    })
}

/// Call after all attempted session/cache/output/Context teardown on this thread.
pub(crate) fn drain() -> Result<[Sample; 6], &'static str> {
    STATE.with(|cell| {
        let mut state = cell.try_borrow_mut().map_err(|_| "profile borrowed")?;
        if !state.active || state.in_flight != 0 {
            return Err("profile not quiescent");
        }
        state.active = false;
        if state.invalid || RECORDING_FAULT.with(Cell::get) {
            return Err("profile recording invalid");
        }
        Ok(std::array::from_fn(|index| {
            let totals = state.totals[index];
            Sample {
                label: LABELS[index],
                count: totals.count,
                total_ns: totals.total_ns,
                max_ns: totals.max_ns,
            }
        }))
    })
}

/// A scope holds no TLS or cache borrow across the actual producer call.
/// The Rc marker confines even a disabled scope to its creating owner thread.
pub(super) struct Scope {
    stage: Stage,
    started: Option<(Instant, u64)>,
    _owner_thread: PhantomData<Rc<()>>,
}

fn recording_fault() {
    let _ = RECORDING_FAULT.try_with(|fault| fault.set(true));
}

impl Scope {
    pub(super) fn begin(stage: Stage) -> Self {
        let started = STATE.with(|cell| {
            let Ok(mut state) = cell.try_borrow_mut() else {
                recording_fault();
                return None;
            };
            if !state.active {
                return None;
            }
            let Some(in_flight) = state.in_flight.checked_add(1) else {
                state.invalid = true;
                return None;
            };
            state.in_flight = in_flight;
            Some((Instant::now(), state.generation))
        });
        Self {
            stage,
            started,
            _owner_thread: PhantomData,
        }
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let Some((started, generation)) = self.started else {
            return;
        };
        let elapsed = u64::try_from(started.elapsed().as_nanos());
        let recorded = STATE.try_with(|cell| {
            let Ok(mut state) = cell.try_borrow_mut() else {
                recording_fault();
                return;
            };
            if !state.active || state.generation != generation || state.in_flight == 0 {
                state.invalid = true;
                return;
            }
            state.in_flight -= 1;
            let Ok(elapsed) = elapsed else {
                state.invalid = true;
                return;
            };
            let totals = &mut state.totals[self.stage as usize];
            let update = totals
                .count
                .checked_add(1)
                .zip(totals.total_ns.checked_add(elapsed));
            if let Some((count, total_ns)) = update {
                totals.count = count;
                totals.total_ns = total_ns;
                totals.max_ns = totals.max_ns.max(elapsed);
            } else {
                state.invalid = true;
            }
        });
        if recorded.is_err() {
            recording_fault();
        }
    }
}
