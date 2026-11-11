//! Memory safety for the Leleka runtime: an allocation inventory, a startup budget that refuses what cannot fit and
//! sizes the caches from what is left, a runtime pressure monitor that sheds load in a fixed order instead of letting
//! the OOM killer or a swap storm decide, a residency guard for the sealed KAR memfd, and the census used by the soak
//! tests.
//!
//! Model-free and CUDA-free by design: the runtime feeds it numbers (what it will allocate, what the device reports)
//! and acts on its decisions (evict, refuse, lock). See `docs/memory-safety.md`.

pub mod census;
pub mod governor;
pub mod heap;
pub mod host;
pub mod inventory;
pub mod ledger;
pub mod lock;
pub mod plan;
pub mod pressure;
pub mod pressure_port;
pub mod procfs;
pub mod smi;
pub mod telemetry;
pub mod winproc;

pub use governor::{
    Admission, Governor, GovernorConfig, LockReport, Refuse, RequestShape, SamplerGuard, ShedDirective,
    published_report,
};
pub use host::{FakeProc, HostFacts, ProcSource, RealProc};
pub use inventory::{Entry, Inventory, Space, When};
pub use plan::{
    CacheWish, FixedItem, GIB, KarForm, MIB, Plan, PlanInput, Policy, Refusal, VramFacts, VramPlan, check_vram,
};
pub use pressure::Level;
pub use pressure_port::{MemoryPressure, ProcPressure, ScriptedPressure};
