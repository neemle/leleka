//! Moved out of the parent module by STRA-338: impl ResidentPackedDown.

#[allow(unused_imports)]
use super::*;

impl<'ctx> ResidentPackedDown<'ctx> {
    pub(in super::super) fn new(scope: &DownScope<'ctx>) -> Result<Self> {
        Ok(Self {
            output: scope.allocate(K * N * 4)?,
            epoch: Rc::clone(&scope.epoch),
            context: scope.context,
            coverage: 0,
            refused: false,
        })
    }
    pub(super) fn validate(&self, scope: &DownScope<'_>) -> Result<()> {
        scope.check()?;
        if self.refused
            || !Rc::ptr_eq(&self.epoch, &scope.epoch)
            || !std::ptr::eq(self.context, scope.context)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn complete(&self, scope: &DownScope<'_>) -> Result<()> {
        self.validate(scope)?;
        if self.coverage != (1u16 << K) - 1 {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn with_completed<T>(
        &self,
        scope: &DownScope<'ctx>,
        execute: impl FnOnce(&DeviceBuffer<'ctx>) -> Result<T>,
    ) -> Result<T> {
        self.complete(scope)?;
        let result = execute(self.output.buffer()?);
        scope.record(&result);
        result
    }
    /// Private whole-window loan. The actual scope and complete slot coverage
    /// are checked before lending; no public buffer/row certificate is created.
    pub(in super::super) fn completed_buffer(&self,scope:&DownScope<'ctx>)->Result<&DeviceBuffer<'ctx>> {
        self.complete(scope)?;self.output.buffer()
    }
    /// All actual disjoint packets are admitted before a closed finite producer
    /// performs its one synchronized group copy. No partial coverage publish.
    pub(in super::super) fn copy_group_with(
        scope: &DownScope<'ctx>,
        packets: &mut [(&mut Self, usize)],
        copy_and_validate: impl FnOnce(&mut [(u32, &mut DeviceBuffer<'ctx>, u32)]) -> Result<()>,
    ) -> Result<()> {
        let result = (|| {
            if !(1..=64).contains(&packets.len()) {
                return Err(Error::InvalidDimension);
            }
            for (packet, slot) in packets.iter() {
                packet.validate(scope)?;
                if *slot >= K || packet.coverage & (1u16 << slot) != 0 {
                    return Err(Error::IdentityMismatch);
                }
            }
            {
                let mut copies = Vec::new();
                copies
                    .try_reserve_exact(packets.len())
                    .map_err(|_| Error::InputAllocation)?;
                for (column, (packet, slot)) in packets.iter_mut().enumerate() {
                    copies.push((
                        u32::try_from(column).map_err(|_| Error::Overflow)?,
                        packet.output.buffer_mut()?,
                        u32::try_from(*slot).map_err(|_| Error::Overflow)?,
                    ));
                }
                copy_and_validate(&mut copies)?;
            }
            // Numerical/copy completion and caller's real origin/cancellation
            // postchecks succeeded before any selected packet gains coverage.
            for (packet, _) in packets.iter() {
                packet.validate(scope)?;
            }
            for (packet, slot) in packets.iter_mut() {
                packet.coverage |= 1u16 << *slot;
            }
            Ok(())
        })();
        if result.is_err() {
            for (packet, _) in packets.iter_mut() {
                packet.refused = true;
            }
        }
        scope.record(&result);
        result
    }
    pub(in super::super) fn combine(
        &self,
        scope: &DownScope<'ctx>,
        weights: &DeviceBuffer<'_>,
        scaled: &ScaledDown<'_>,
    ) -> Result<Box<[f32]>> {
        self.validate(scope)?;
        if self.coverage != (1u16 << K) - 1
            || !Rc::ptr_eq(&scaled.epoch, &scope.epoch)
            || !std::ptr::eq(scaled.context, scope.context)
        {
            return Err(Error::IdentityMismatch);
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if super::super::super::oracle_capture::enabled() {
            super::super::super::oracle_capture::stage_current(
                "routed_parts",
                &download_f32(self.output.buffer()?, K * N)?,
            )?;
            super::super::super::oracle_capture::stage_current(
                "shared_scaled",
                &download_f32(scaled.output.buffer()?, N)?,
            )?;
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if crate::qwen_forward::layer0_mmq_observation::enabled() {
            crate::qwen_forward::layer0_mmq_observation::packed_shared(
                &download_f32(self.output.buffer()?, K * N)?,
                &download_f32(scaled.output.buffer()?, N)?,
            )?;
        }
        let mut output = scope.allocate(N * 4)?;
        let result = scope
            .context
            .moe_combine_f64(
                self.output.buffer()?,
                weights,
                scaled.output.buffer()?,
                output.buffer_mut()?,
            )
            .map_err(driver_error)
            .and_then(|()| download_f32(output.buffer()?, N));
        scope.record(&result);
        let cleanup = output.close();
        result.and_then(|values| cleanup.map(|()| values))
    }
    pub(in super::super) fn close(self) -> Result<()> {
        self.output.close()
    }
}
