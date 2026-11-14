//! Methods of `Context`: `gr_native_batch`, `gr_native_prompt_batch`. Functions: `encode`, `decode`.
//! Split out of `gr_native_batch` to keep its files under the line limit.

use super::{Context, DeviceBuffer, Error, GrNativeBatch, GrNativeProfile, Result};

impl Context<'_> {
    pub fn gr_native_batch(
        &self,
        tokens: usize,
        streams: &[f32],
        profile: GrNativeProfile,
    ) -> Result<GrNativeBatch<'_>> {
        GrNativeBatch::new(self, tokens, streams, profile)
    }
    pub fn gr_native_prompt_batch(
        &self,
        tokens: usize,
        streams: &[f32],
        profile: GrNativeProfile,
    ) -> Result<GrNativeBatch<'_>> {
        GrNativeBatch::new_bounded(self, tokens, streams, profile, 8192)
    }
}
pub(super) fn encode(values: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::HostAllocation)?)
        .map_err(|_| Error::HostAllocation)?;
    bytes.extend(values.iter().flat_map(|x| x.to_le_bytes()));
    Ok(bytes)
}
pub(super) fn decode(buffer: &DeviceBuffer<'_>) -> Result<Box<[f32]>> {
    let bytes = buffer.copy_to_owned(buffer.len())?;
    let mut values = Vec::new();
    values.try_reserve_exact(bytes.len() / 4).map_err(|_| Error::HostAllocation)?;
    values.extend(bytes.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)));
    if values.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFiniteMmqOutput("GR native canonical"));
    }
    Ok(values.into_boxed_slice())
}
