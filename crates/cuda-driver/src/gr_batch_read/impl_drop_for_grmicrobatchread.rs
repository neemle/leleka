//! Moved out of the parent module by STRA-338: impl Drop_for_GrMicrobatchRead, fn decode.

#[allow(unused_imports)]
use super::*;

impl Drop for GrMicrobatchRead<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
pub(super) fn decode(buffer: &DeviceBuffer<'_>) -> Result<Box<[f32]>> {
    let bytes = buffer.copy_to_owned(buffer.len())?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes.len() / 4)
        .map_err(|_| Error::HostAllocation)?;
    values.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word)),
    );
    if values.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFiniteMmqOutput("GR canonical readback"));
    }
    Ok(values.into_boxed_slice())
}
