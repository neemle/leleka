//! How a model profile is chosen on this host: the operator's file before the shipped ones, matched against the
//! measured GPU and RAM.

use leleka_cuda_driver::{Catalog, Context, KernelSet, MeasuredHost};
use std::path::Path;

const MIB: usize = 1 << 20;

/// The variable naming the operator's profile file.
pub(crate) const OPERATOR_PROFILE_VARIABLE: &str = "LELEKA_ORIGINAL_SERVE_MODEL_PROFILE";

#[derive(Debug)]
pub(crate) enum OperatorFileError {
    Unreadable,
    Invalid,
}

pub(crate) fn catalog_with(operator_file: Option<&Path>) -> Result<Catalog, OperatorFileError> {
    let mut catalog = Catalog::shipped();
    if let Some(path) = operator_file {
        let text = std::fs::read_to_string(path).map_err(|_| OperatorFileError::Unreadable)?;
        catalog.add(&text).map_err(|_| OperatorFileError::Invalid)?;
    }
    Ok(catalog)
}

pub(crate) fn measured_host(context: &Context<'_>) -> leleka_cuda_driver::Result<MeasuredHost> {
    let facts = leleka_memory::HostFacts::probe(&leleka_memory_os::HostProc::default());
    Ok(MeasuredHost {
        compute_capability: context.compute_capability()?,
        vram_mib: (context.memory_info()?.1 / MIB) as u32,
        ram_gib: (facts.effective_total().unwrap_or(0) >> 30) as u32,
    })
}

/// Whether the profile of this host asks to keep the screen on while work runs. `false` when the profile or the host
/// cannot be read: the screen is never held on by a guess.
pub(crate) fn keeps_display_on(set: &KernelSet, operator_file: Option<&Path>, context: &Context<'_>) -> bool {
    let chosen = catalog_with(operator_file).ok().zip(measured_host(context).ok());
    chosen.is_some_and(|(catalog, host)| catalog.while_working_for(set, &[], host).keep_display_on_and_block_idle_lock)
}
