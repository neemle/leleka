//! `leleka reconfigure` for the settings the running engine cannot reopen by itself, and `--persist` for all of them.
//!
//! The engine reopens its serve stack with a new context, prefill chunk, caches, workers or draft floor without reloading
//! anything (`POST /v1/reconfigure`, `docs/deploy.md` 4d). What is fixed when the CUDA context is created (the VRAM budget
//! `--gpu-budget-gib` and the resource preset `--preset`, which sets the budget, the host-RAM floors and the CPU workers)
//! needs a new engine process. The supervisor (`supervisor.rs`) restarts only that process: the sealed archive memfd it holds
//! is handed to the new engine as it is to a crash-restarted one, and the gateway and the API keep their processes and ports.
//!
//! The operator side (`leleka reconfigure`) and the supervisor talk through two small private files in `STATE/run/`: the CLI
//! writes a [`Request`], the supervisor takes it, answers with an [`Outcome`] (first `running`, then `done`, `refused` or
//! `failed`) and the CLI waits for it. Everything that decides is a pure function here and is unit-tested:
//!
//! * [`apply_settings`]: the runtime settings (the same members as `POST /v1/reconfigure`) as profile fields
//! * [`plan`]: the new run configuration for a request, refused by the resource planner when the host cannot hold it
//! * [`persist`]: the files that make the change survive a restart (`leleka.json`, and `strata.json` for the context)
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::{
    config::{RunConfig, to_file_text},
    facts::{Facts, Gpu},
    layout::Paths,
    profile::Profile,
    resources::{self, CPU_WORKERS_ENV, Preset, ResourcePlan},
};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
/// The runtime settings a request may carry, as `leleka reconfigure` and `POST /v1/reconfigure` name them.
pub const SETTINGS: [&str; 9] = [
    "context_tokens",
    "prefill_capacity",
    "kv_resident",
    "prefix_cache_mib",
    "prefix_cache_tail",
    "prefix_cache_block",
    "prefix_retention_min",
    "cpu_workers",
    "spec_min_p",
];
/// The default prefill chunk of the engine when the profile names none.
const DEFAULT_PREFILL_CHUNK: u32 = 2048;
const PREFILL_CAPACITIES: [u64; 8] = [256, 512, 1024, 2048, 3072, 4096, 6144, 8192];

/// What the operator asks the supervisor for.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// Unique per request; the answer carries it.
    pub id: String,
    /// Restart the engine with this VRAM budget.
    #[serde(default)]
    pub gpu_budget_gib: Option<u64>,
    /// Restart the engine under this resource preset.
    #[serde(default)]
    pub preset: Option<Preset>,
    /// Runtime settings (members of [`SETTINGS`]). With a budget or preset they come with the restart; alone they are
    /// recorded only: the live engine already runs with them (the CLI called `POST /v1/reconfigure` first).
    #[serde(default)]
    pub settings: Map<String, Value>,
    /// Write the result into `leleka.json` so that a restart of the service keeps it.
    #[serde(default)]
    pub persist: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Running,
    /// Applied (the engine runs with it; the files are written when asked).
    Done,
    /// Refused before or after stopping the engine; the previous settings are in force.
    Refused,
    /// The new engine did not come up and the previous one could not be restored either.
    Failed,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Outcome {
    pub id: String,
    pub state: State,
    pub message: String,
    /// The numbers in force (see [`effective`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective: Option<Value>,
    #[serde(default)]
    pub persisted: bool,
}

// ---------------------------------------------------------------------------------------------------------- planning

/// A request turned into the configuration the engine restarts with.
#[derive(Clone, Debug)]
pub struct Planned {
    pub config: RunConfig,
    pub resources: ResourcePlan,
    /// Nothing differs from the configuration in force: no restart is needed.
    pub unchanged: bool,
}

#[cfg(test)]
mod tests;

mod impl_request;
#[allow(unused_imports)]
pub use impl_request::apply_settings;
#[allow(unused_imports)]
pub use impl_request::effective;
#[allow(unused_imports)]
use impl_request::enable_prefix_cache;
#[allow(unused_imports)]
use impl_request::gpu_of;
#[allow(unused_imports)]
pub use impl_request::optimistic;
#[allow(unused_imports)]
use impl_request::setting_view;
#[allow(unused_imports)]
use impl_request::whole;
mod plan_fn;
#[allow(unused_imports)]
pub use plan_fn::new_request_id;
#[allow(unused_imports)]
pub use plan_fn::persist;
#[allow(unused_imports)]
pub use plan_fn::persist_offline;
#[allow(unused_imports)]
pub use plan_fn::plan;
#[allow(unused_imports)]
pub use plan_fn::read_outcome;
#[allow(unused_imports)]
pub use plan_fn::record_settings;
#[allow(unused_imports)]
pub use plan_fn::take_request;
#[allow(unused_imports)]
use plan_fn::write_json;
#[allow(unused_imports)]
pub use plan_fn::write_outcome;
#[allow(unused_imports)]
pub use plan_fn::write_request;
