//! Methods of `Command`: `launch`. Implements `Drop for RoutedResidentQueue`. Functions: `gu_operation`, `scan`.
//! Split out of `routed_resident_queue` to keep its files under the line limit.

use super::{Command, Context, Error, FixedOperation, Result, RoutedFormat, RoutedResidentQueue, ffi};

impl Drop for RoutedResidentQueue<'_> {
    fn drop(&mut self) {
        let _ = self.release();
    }
}
pub(super) fn gu_operation(format: RoutedFormat, t: usize) -> Result<FixedOperation> {
    Ok(match format {
        RoutedFormat::IQ3_XXS => FixedOperation::GroupedIq3,
        RoutedFormat::IQ2_S => FixedOperation::GroupedIq2,
        RoutedFormat::IQ3_S if t > 1 => FixedOperation::GroupedIq3SNc4,
        RoutedFormat::IQ3_S => FixedOperation::GroupedIq3S,
        RoutedFormat::IQ4_XS if t > 1 => FixedOperation::GroupedIq4XsNc4,
        RoutedFormat::IQ4_XS => FixedOperation::GroupedIq4Xs,
        _ => return Err(Error::UnsupportedProjection),
    })
}
pub(super) fn scan(f: ffi::FunctionHandle, input: ffi::BufferHandle, status: ffi::BufferHandle, words: u32) -> Command {
    Command::Finite(f, words, ffi::MmqResidentArguments::finite(input, status, 0, words, 0))
}
impl Command {
    pub(super) fn launch(&mut self, context: &Context<'_>) -> Result<()> {
        let api = &context.driver.api;
        match self {
            Self::Finite(f, words, args) => api.launch_mmq_resident(*f, *words, args),
            Self::Gu(f, t, args) => api.launch_grouped_projection(*f, 160, *t, args),
            Self::Swiglu(f, t, args) => api.launch_grouped_swiglu(*f, 5, *t, args),
            Self::Quant(f, grid, args) => api.launch_q8_quantize(*f, *grid, args),
            Self::Down(f, t, args) => api.launch_grouped_projection(*f, 640, *t, args),
        }
    }
}
