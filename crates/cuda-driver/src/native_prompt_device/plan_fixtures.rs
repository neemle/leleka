//! What the plan tests of the prompt device share: fake device spans, the two kernel sets' dims and the readers of a
//! planned command list. Nothing here touches a device.

use super::{BufferHandle, C};
use crate::Dims;
use leleka_model_profile::{FLASH_NEXT, QWEN4_35B};

/// `N` distinct spans of one MiB each, starting at `base`.
pub(super) fn handles<const N: usize>(base: u64) -> [BufferHandle; N] {
    std::array::from_fn(|i| BufferHandle::registered_bank_alias(base + (i as u64) * 0x100_0000, 1 << 20).unwrap())
}

/// The dims of Flash-Next and Qwen4-35B-A3B.
pub(super) fn models() -> [(&'static str, Dims); 2] {
    [("flash-next", FLASH_NEXT.geometry.dims()), ("qwen4-35b", QWEN4_35B.geometry.dims())]
}

/// `(t, n, k)` of every GEMM, in order.
pub(super) fn gemms(commands: &[C]) -> Vec<(i32, i32, i32)> {
    let shape = |c: &C| if let C::Gemm { t, n, k, .. } = c { Some((*t, *n, *k)) } else { None };
    commands.iter().filter_map(shape).collect()
}

/// `(grid, block)` of every kernel launch, in order.
pub(super) fn launches(commands: &[C]) -> Vec<(u32, u32)> {
    let launch = |c: &C| if let C::Kernel { grid, block, .. } = c { Some((*grid, *block)) } else { None };
    commands.iter().filter_map(launch).collect()
}

/// The integer arguments of every kernel launch, flattened.
pub(super) fn integers(commands: &[C]) -> Vec<i64> {
    let ints = |c: &C| if let C::Kernel { args, .. } = c { Some(args.integers()) } else { None };
    commands.iter().filter_map(ints).flatten().collect()
}
