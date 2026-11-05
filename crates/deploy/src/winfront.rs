//! `leleka.exe` on Windows: the commands of the WSL2 route (`up`, `preflight`, `verify`, `status`, `reconfigure`, `down`,
//! `doctor`). `dispatch` returns `None` for everything that the ordinary (native) command code handles.
//!
//! The Linux `leleka` inside the distribution does the deployment work, exactly as it does on a Linux host; this file only
//! starts it through `wsl.exe`, translates paths, and reads state and talks to the engine from the Windows side.
use crate::{
    app::{print_status, send_reconfigure},
    cli::split_reconfigure,
    facts::{ProbeRequest, probe},
    steps::{fetch_status_with_key, probe_ready_with_key},
    wsl::{
        Bridge, BridgeState, Forwarded, effective_wsl_memory, is_drvfs, linux_to_unc, list_distros,
        parse_wslconfig, pick_distro, translate_args, wsl_exe, wslconfig_advice,
    },
};
use serde_json::Value;
use std::{path::PathBuf, time::Duration};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    Wsl,
    Native,
}

struct Session {
    bridge: Bridge,
    home: String,
    forwarded: Forwarded,
    saved: Option<BridgeState>,
}

#[cfg(test)]
mod tests;

mod split_route_fn;
#[allow(unused_imports)]
pub use split_route_fn::dispatch;
#[allow(unused_imports)]
use split_route_fn::local_app_data;
#[allow(unused_imports)]
use split_route_fn::native_prepared;
#[allow(unused_imports)]
use split_route_fn::native_service_alive;
#[allow(unused_imports)]
use split_route_fn::note;
#[allow(unused_imports)]
use split_route_fn::open_session;
#[allow(unused_imports)]
use split_route_fn::service_wsl;
#[allow(unused_imports)]
pub use split_route_fn::split_route;
mod impl_session;
#[allow(unused_imports)]
use impl_session::announce_when_ready;
#[allow(unused_imports)]
use impl_session::forward;
#[allow(unused_imports)]
use impl_session::print_windows_summary;
#[allow(unused_imports)]
use impl_session::wsl_route;
#[allow(unused_imports)]
use impl_session::wslconfig_note;
mod status_fn;
#[allow(unused_imports)]
use status_fn::down;
#[allow(unused_imports)]
use status_fn::find_repo;
#[allow(unused_imports)]
use status_fn::reconfigure;
#[allow(unused_imports)]
use status_fn::status;
mod doctor_fn;
#[allow(unused_imports)]
use doctor_fn::doctor;
