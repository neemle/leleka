//! `Config::load_with_path`: the file, the environment, and the cross-checks between the sections.

use super::load_checks as check;
use super::load_parts::CheckedSections;
#[allow(unused_imports)]
use super::*;

impl Config {
    /// An explicit CLI config path takes precedence over STRATA_CONFIG.
    pub fn load_with_path(path: Option<&Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let (config_path, mut file) = check::read_checked_file(path)?;
        let limits = Self::read_limits(&file)?;
        let engine = Self::read_engine(&file)?;
        let side = check::resolve_engine_side(&mut file, engine.worker.as_ref())?;
        let identity = check::resolve_identity(&mut file)?;
        let surface = check::resolve_surface(&file, config_path.as_deref())?;
        check::check_vision(&file, engine.worker.as_ref())?;
        let tool_call_recovery = check::tool_call_recovery(file.tool_call_recovery)?;
        let sections = CheckedSections {
            limits,
            engine,
            side,
            identity,
            surface,
        };
        Ok(Self::assemble(file, sections, tool_call_recovery))
    }
}
