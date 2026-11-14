//! Host f32 allocation helper and the launch of one queued PLE command (a Qwen operator or a finite-guard kernel).
//! Kept apart so the queue files share one place that turns a command into a driver launch.

use super::{Command, Context, Error, Result};

pub(super) fn float_owner(count: usize) -> Result<Vec<f32>> {
    let mut result = Vec::new();
    result.try_reserve_exact(count).map_err(|_| Error::HostAllocation)?;
    result.resize(count, 0.0);
    Ok(result)
}
impl Command {
    pub(super) fn launch(&mut self, context: &Context<'_>) -> Result<()> {
        match self {
            Self::Qwen(function, operation, arguments) => {
                context.driver.api.launch_qwen(*function, *operation, arguments)
            }
            Self::Guard(function, grid, arguments) => {
                context.driver.api.launch_mmq_resident(*function, *grid, arguments)
            }
        }
    }
}
