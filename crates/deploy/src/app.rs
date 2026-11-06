//! Command implementations behind `main`: `up`, `preflight`, `status`, `down`, `profiles`.
use crate::{
    cli::{Command, Environment, ReconfigureArgs, USAGE, UpOptions, parse},
    plan::{Context, Mode, Step, StepState, UnitScopeTag, gather, plan_steps, render_plan},
    preflight::Report,
    profile::{BUILTIN, Profile},
    steps::{self, gather_fs, say},
    supervisor,
};
use serde_json::{Value, json};
use std::path::PathBuf;

/// Where `--persist` writes after a successful runtime change.
pub struct PersistTarget<'a> {
    pub paths: &'a crate::layout::Paths,
    pub settings: &'a serde_json::Map<String, Value>,
    /// A supervisor runs: it records the change in the configuration it holds.
    pub supervised: bool,
}

#[cfg(test)]
mod version_tests;

#[cfg(test)]
mod machine_tests;

#[cfg(test)]
mod status_tests;

mod entry;
#[allow(unused_imports)]
pub use entry::env_var;
#[allow(unused_imports)]
use entry::home_dir;
#[allow(unused_imports)]
use entry::is_root;
#[allow(unused_imports)]
pub use entry::main_native;
#[allow(unused_imports)]
pub use entry::main_with;
#[allow(unused_imports)]
pub use entry::version_text;
mod preflight_report;
#[allow(unused_imports)]
use preflight_report::json_plan;
#[allow(unused_imports)]
use preflight_report::preflight;
#[allow(unused_imports)]
use preflight_report::print_report;
#[cfg(unix)]
#[allow(unused_imports)]
use preflight_report::seal_probe;
#[cfg(not(unix))]
#[allow(unused_imports)]
use preflight_report::seal_probe;
mod install_flow;
#[allow(unused_imports)]
pub use install_flow::powershell_try;
#[allow(unused_imports)]
pub use install_flow::run_up;
#[allow(unused_imports)]
pub use install_flow::summary;
#[allow(unused_imports)]
pub use install_flow::summary_json;
#[allow(unused_imports)]
pub use install_flow::up;
mod status_report;
#[allow(unused_imports)]
pub use status_report::age_text;
#[allow(unused_imports)]
use status_report::duration_text;
#[allow(unused_imports)]
use status_report::installed_scope;
#[allow(unused_imports)]
pub use status_report::print_status;
#[allow(unused_imports)]
pub use status_report::render_supervisor;
#[allow(unused_imports)]
use status_report::status;
#[allow(unused_imports)]
use status_report::unix_now;
mod settings_change;
#[allow(unused_imports)]
use settings_change::ask_supervisor;
#[allow(unused_imports)]
use settings_change::persist_settings;
#[allow(unused_imports)]
use settings_change::reconfigure;
#[allow(unused_imports)]
use settings_change::reconfigure_by_restart;
#[allow(unused_imports)]
pub use settings_change::render_effective;
#[allow(unused_imports)]
pub use settings_change::render_machine;
#[allow(unused_imports)]
pub use settings_change::render_settings;
#[allow(unused_imports)]
pub use settings_change::send_reconfigure;
mod verify_flow;
#[allow(unused_imports)]
use verify_flow::verify;
#[allow(unused_imports)]
use verify_flow::verify_quick;
mod stop_flow;
#[allow(unused_imports)]
use stop_flow::down;
#[cfg(windows)]
#[allow(unused_imports)]
pub use stop_flow::stop_foreground;
