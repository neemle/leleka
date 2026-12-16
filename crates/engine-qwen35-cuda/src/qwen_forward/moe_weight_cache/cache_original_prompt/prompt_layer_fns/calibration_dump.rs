//! Appends every prepared MoE layer's router input and routes to files, for offline calibration of expert weight
//! encoders. Off unless `LELEKA_CALIB_MOE_DIR` names a directory.

use super::{Error, LayerId, ModelBinding, Result, driver_error};
use crate::settings::EnvSource as _;
use leleka_cuda_driver::OriginalMoePromptLayer;
use std::io::Write as _;
use std::path::Path;

const DIRECTORY: &str = "LELEKA_CALIB_MOE_DIR";

/// `blk.<layer>.x` (f16), `.ids` (i32) and `.w` (f32) of the chunk's rows, appended in chunk order.
pub(super) fn dump(
    binding: &ModelBinding,
    layer: LayerId,
    program: &mut OriginalMoePromptLayer<'_, '_, '_, '_>,
) -> Result<()> {
    let Some(directory) = binding.settings().env().get(DIRECTORY).filter(|value| !value.is_empty()) else {
        return Ok(());
    };
    let rows = program.calibration_rows().map_err(driver_error)?;
    let parts = [("x", &rows.input), ("ids", &rows.experts), ("w", &rows.weights)];
    for (suffix, bytes) in parts {
        let path = Path::new(&directory).join(format!("blk.{}.{suffix}", layer.get()));
        let written = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .and_then(|mut file| file.write_all(bytes));
        if let Err(error) = written {
            eprintln!("leleka-calib: {}: {error}", path.display());
            return Err(Error::IdentityMismatch);
        }
    }
    Ok(())
}
