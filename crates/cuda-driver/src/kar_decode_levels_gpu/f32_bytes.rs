//! Functions: `f32_bytes`, `download`, `failure`, `release_all` and 1 more.
//! Split out of `kar_decode_levels_gpu` to keep its files under the line limit.

use super::{DeviceBuffer, DriverResult, Error, KarDecodeError, Result, combine};

pub(super) fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub(super) fn download(buffer: &DeviceBuffer<'_>, len: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).map_err(|_| Error::HostAllocation)?;
    bytes.resize(len, 0);
    buffer.copy_to(&mut bytes)?;
    Ok(bytes)
}

/// A primary driver failure plus the outcome of the mandatory context restore.
pub(super) fn failure(primary: Error, restore: DriverResult<()>) -> KarDecodeError {
    combine::<()>(Err(primary), restore).expect_err("a primary failure always stays an error").into()
}

pub(super) fn release_all<const N: usize>(buffers: [DeviceBuffer<'_>; N]) -> Result<()> {
    let mut result: DriverResult<()> = Ok(());
    for buffer in buffers {
        result = combine(result, buffer.release());
    }
    result.map_err(Into::into)
}

pub(super) fn finite_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    let values: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|word| f32::from_le_bytes(*word)).collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(KarDecodeError::NonFinite);
    }
    Ok(values)
}
