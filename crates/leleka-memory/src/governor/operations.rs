//! The methods of `Governor` grouped by what they do: admission, archive guarding, setup and the status report.
//! One impl split over files so each stays under the line limit and has one responsibility.

use super::{
    Admission, AnyClock, Arc, AtomicBool, AtomicU8, AtomicU64, Census, Clock, Counters, Duration, GIB, GLOBAL,
    Governor, GovernorConfig, HostFacts, Inner, Instant, Inventory, Ledger, Level, LockDecision, LockMode, LockOutcome,
    LockReport, MIB, MemoryPressure, Monitor, Mutex, NONE, Ordering, PUBLISHED, Plan, Policy, ProcPressure, ProcSource,
    Refusal, Refuse, RequestShape, Sample, SamplerGuard, ShedDirective, Transition, TransitionRecord, TrimStats,
    VecDeque, WORKING_SET_TRIM_EVERY, gib, json, lock,
};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use super::{Guarded, plan_lock, residency_from_smaps};

mod admission;
mod archive_guard;
mod archive_residency_tick;
mod setup;
mod status_report;
