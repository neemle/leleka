//! Moved out of the parent module by STRA-338: impl Ring.

#[allow(unused_imports)]
use super::*;

impl<'read, 'ctx> Ring<'read, 'ctx> {
    pub(in super::super::super) fn new(
        context: &'ctx Context<'ctx>,
        read: &'read crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        layer: usize,
        schedule: &'read mut OriginalMmqCopySchedule<'ctx>,
        bank: Rc<crate::MappedExpertBank<'ctx>>,
        formats: [MmqFormat; 3],
        spans: &'read [[ResidentExpertBankSpan; 3]],
        groups: usize,
    ) -> Result<Self> {
        Self::validate_new(context, read, &bank, (layer, groups, spans.len()), &formats)?;
        let (gu, down, blob) = Self::blob_geometry(&formats)?;
        let admitted: &dyn RingArena = read;
        let count = admitted.stage_slots()?;
        schedule.validate_context(context)?;
        if schedule.ring_slots() != count {
            return Err(Error::InvalidProjectionShape);
        }
        let mut owner = Self::empty(context, read, bank, schedule, layer);
        let plan = RingPlan { layer, groups, formats, gu, down, blob, count };
        if let Err(primary) = owner.init(spans, &plan) {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(owner)
    }
}
