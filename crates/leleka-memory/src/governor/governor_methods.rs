//! Groups the submodules `archive_guard`, `governor_admit_and_relieve`, `governor_archive_residency_tick` and 2 more.
//! Split out of `governor` to keep its files under the line limit.

use super::{
    Admission, AnyClock, Arc, AtomicBool, AtomicU8, AtomicU64, Census, Clock, Counters, Duration, GIB, GLOBAL,
    Governor, GovernorConfig, Guarded, HostFacts, Inner, Instant, Inventory, Ledger, Level, LockDecision, LockMode,
    LockOutcome, LockReport, MIB, MemoryPressure, Monitor, Mutex, NONE, OnceLock, Ordering, PUBLISHED, Plan, Policy,
    ProcPressure, ProcSource, Refusal, Refuse, RequestShape, Sample, SamplerGuard, ShedDirective, Transition,
    TransitionRecord, TrimStats, VecDeque, WORKING_SET_TRIM_EVERY, gib, json, lock, plan_lock, residency_from_smaps,
};

mod archive_guard;
mod governor_admit_and_relieve;
mod governor_archive_residency_tick;
mod governor_construction;
mod governor_report_and_sampler;
