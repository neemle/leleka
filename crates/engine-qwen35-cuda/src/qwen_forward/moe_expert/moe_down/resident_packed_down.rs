//! Destination of the K routed Down outputs of one resident chunk row, filled by one closed producer copy.
//! Coverage is published only after the copy and the origin and cancellation postchecks succeeded; partial coverage
//! is never visible, and the window can be lent out only once every slot is covered.

use super::{DeviceBuffer, DownScope, Error, K, N, Rc, ResidentPackedDown, Result, ScaledDown};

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
        if self.refused || !Rc::ptr_eq(&self.epoch, &scope.epoch) || !std::ptr::eq(self.context, scope.context) {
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
    pub(in super::super) fn completed_buffer(&self, scope: &DownScope<'ctx>) -> Result<&DeviceBuffer<'ctx>> {
        self.complete(scope)?;
        self.output.buffer()
    }
    /// All actual disjoint packets are admitted before a closed finite producer
    /// performs its one synchronized group copy. No partial coverage publish.
    pub(in super::super) fn copy_group_with(
        scope: &DownScope<'ctx>,
        packets: &mut [(&mut Self, usize)],
        copy_and_validate: impl FnOnce(&mut [(u32, &mut DeviceBuffer<'ctx>, u32)]) -> Result<()>,
    ) -> Result<()> {
        let result = (|| {
            Self::admit_packets(scope, packets)?;
            Self::copy_packets(packets, copy_and_validate)?;
            Self::publish_coverage(scope, packets)
        })();
        if result.is_err() {
            for (packet, _) in packets.iter_mut() {
                packet.refused = true;
            }
        }
        scope.record(&result);
        result
    }
    fn admit_packets(scope: &DownScope<'ctx>, packets: &[(&mut Self, usize)]) -> Result<()> {
        if !(1..=64).contains(&packets.len()) {
            return Err(Error::InvalidDimension);
        }
        for (packet, slot) in packets.iter() {
            packet.validate(scope)?;
            if *slot >= K || packet.coverage & (1u16 << slot) != 0 {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    fn copy_packets(
        packets: &mut [(&mut Self, usize)],
        copy_and_validate: impl FnOnce(&mut [(u32, &mut DeviceBuffer<'ctx>, u32)]) -> Result<()>,
    ) -> Result<()> {
        let mut copies = Vec::new();
        copies.try_reserve_exact(packets.len()).map_err(|_| Error::InputAllocation)?;
        for (column, (packet, slot)) in packets.iter_mut().enumerate() {
            copies.push((
                u32::try_from(column).map_err(|_| Error::Overflow)?,
                packet.output.buffer_mut()?,
                u32::try_from(*slot).map_err(|_| Error::Overflow)?,
            ));
        }
        copy_and_validate(&mut copies)
    }
    fn publish_coverage(scope: &DownScope<'ctx>, packets: &mut [(&mut Self, usize)]) -> Result<()> {
        // Numerical/copy completion and caller's real origin/cancellation
        // postchecks succeeded before any selected packet gains coverage.
        for (packet, _) in packets.iter() {
            packet.validate(scope)?;
        }
        for (packet, slot) in packets.iter_mut() {
            packet.coverage |= 1u16 << *slot;
        }
        Ok(())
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
        super::retained_scalar::combine_routed_shared(scope, &self.output, weights, scaled)
    }
    pub(in super::super) fn close(self) -> Result<()> {
        self.output.close()
    }
}
