//! A copy to the host of what one prepared MoE layer works on: the router's input rows and where they were routed.
//! For offline calibration of expert weight encoders; serving never calls it.

use super::{BufferHandle, OriginalMoePromptLayer, Result, S, blank, combine, common, phase};

/// The rows of one prepared layer, as the device holds them (little endian).
pub struct MoeCalibrationRows {
    /// Rows x embedding width, f16.
    pub input: Vec<u8>,
    /// Rows x used experts, i32 expert numbers.
    pub experts: Vec<u8>,
    /// Rows x used experts, f32 router weights.
    pub weights: Vec<u8>,
}

impl OriginalMoePromptLayer<'_, '_, '_, '_> {
    /// Reads the layer's router input, expert numbers and router weights.
    pub fn calibration_rows(&mut self) -> Result<MoeCalibrationRows> {
        let widths = self.program.widths;
        let rows = self.read.lease();
        let count = rows.rows();
        let input = common(rows, S::MixedHigh, widths.n * 2)?;
        let experts = phase(rows, "ids", widths.used * 4)?;
        let weights = phase(rows, "w", widths.used * 4)?;
        Ok(MoeCalibrationRows {
            input: self.host_copy(input, count * widths.n * 2)?,
            experts: self.host_copy(experts, widths.route_bytes(count))?,
            weights: self.host_copy(weights, widths.route_bytes(count))?,
        })
    }

    fn host_copy(&mut self, source: BufferHandle, bytes: usize) -> Result<Vec<u8>> {
        let context = self.program.context;
        let mut out = blank(bytes)?;
        let guard = context.enter()?;
        let copy = context.driver.api.copy_to(source, &mut out);
        let wait = context.driver.api.synchronize();
        let pop = guard.finish();
        if wait.is_err() || pop.is_err() {
            std::mem::forget(out);
            self.program.failed = true;
            context.poison();
            return combine(combine(copy, wait), pop).map(|()| unreachable!("failed calibration copy drain"));
        }
        combine(combine(copy, wait), pop)?;
        Ok(out)
    }
}
