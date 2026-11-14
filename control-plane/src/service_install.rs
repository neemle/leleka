//! Explicit per-user systemd installation. Never replaces a different unit.
use std::path::{Path, PathBuf};

const USAGE: &str = "usage: strata-next service-install --config ABSOLUTE_FILE --working-dir ABSOLUTE_DIR [--env-file \
    ABSOLUTE_FILE] [--unit strata-next[-NAME].service] [--enable] [--start]";
const INSTALL_READY_USAGE: &str = "service-install --start-ready requires --ready-url LOOPBACK_ORIGIN --ready-model ID \
    [--ready-key-file FILE] [--ready-timeout-s N]; do not combine with --start";

#[derive(Debug)]
struct Options {
    config: PathBuf,
    working_dir: PathBuf,
    env_file: Option<PathBuf>,
    unit: String,
    start: bool,
    enable: bool,
}

const CONTROL_USAGE: &str = "usage: strata-next service-control \
    status|start|stop|restart|enable|disable|start-ready|restart-ready|drain-stop|resume --config ABSOLUTE_FILE \
    --working-dir ABSOLUTE_DIR [--env-file ABSOLUTE_FILE] [--unit strata-next[-NAME].service] [--ready-url \
    LOOPBACK_ORIGIN --ready-model ID [--ready-key-file FILE] [--ready-timeout-s N]]";

#[cfg(unix)]
mod unix;

#[cfg(test)]
mod tests;

mod command_line;
#[allow(unused_imports)]
pub use command_line::*;
mod control;
#[allow(unused_imports)]
pub use control::*;
