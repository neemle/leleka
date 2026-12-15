//! The tail of the GDN chain: import of a chunk readout, the output norm, and the drain that ends the chain.
//! `drain` bumps the epoch (invalidating every product), returns pooled slots and frees the rest.
use crate::qwen_forward::gdn::shape_of;

use super::{Chain, DeviceBuffer, Error, GdnShape, Product, Rc, Result, Role, download, driver_error};

impl<'ctx> Chain<'ctx> {
    pub(in super::super::super) fn import_chunk_readout(
        &mut self,
        readout: super::super::super::chunk_device::ChunkReadout<'ctx>,
        row: &super::super::super::super::session::chunk::GdnChunkRow,
    ) -> Result<Product> {
        self.check()?;
        self.buffers.try_reserve(1).map_err(|_| Error::InputAllocation)?;
        if row.identity() != self.identity {
            return Err(Error::IdentityMismatch);
        }
        let (buffer, values) = readout.into_parts(self.context, &self.failed, row, &self.epoch)?;
        Ok(self.track(Role::Readout, buffer, values))
    }
    pub(in super::super::super) fn out_norm(
        &mut self,
        readout: &Product,
        z: &Product,
        gamma: &DeviceBuffer<'_>,
        epsilon: f32,
    ) -> Result<Product> {
        let [product] = self.produce([Role::Normalized], |chain, out| {
            chain
                .context
                .gdn_out_norm_f32(
                    leleka_cuda_driver::GdnOutNormInput {
                        readout: chain.buffer(readout, Role::Readout)?,
                        z: chain.buffer(z, Role::Z)?,
                    },
                    gamma,
                    &mut out[0],
                    epsilon,
                )
                .map_err(driver_error)?;
            Ok([download(&out[0], shape_of(chain.context).values)?])
        })?;
        Ok(product)
    }
    pub(in super::super::super) fn drain(&mut self) -> Result<()> {
        // Epoch change makes all old capabilities invalid even when slots are reused.
        self.epoch = Rc::new(());
        let mut error = None;
        while let Some(buffer) = self.buffers.pop() {
            let slot = self.buffers.len();
            if let Some(buffer) = buffer {
                let failure = if self.qk_return.as_ref().is_some_and(|v| v.slot == slot) {
                    let returning = self.qk_return.take().expect("actual retained QK slot");
                    returning.owner.put(buffer).err()
                } else if let Some((_, role)) = self.fixed_slots.iter().find(|(actual, _)| *actual == slot) {
                    self.return_fixed(*role, buffer)
                } else {
                    self.free(buffer)
                };
                if let Some(failure) = failure {
                    error.get_or_insert(failure);
                }
            }
        }
        error.map_or(Ok(()), Err)
    }
    pub(in super::super::super) fn finish(mut self) -> Result<()> {
        self.drain()
    }
}
