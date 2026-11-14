//! Construction of the copy Ring: the rule that a schedule with enough slot events serves a (smaller) arena ring,
//! with its unit tests, and the admission of the arena stage slot count.

use super::{Context, Error, OriginalMmqCopySchedule, Result, Ring, RingArena, RingExperts, RingPlan, combine};

/// Whether a schedule that owns `schedule_slots` slot events serves an arena ring of `arena_slots` slots. The
/// schedule is opened once with the full prompt layout's ring (384 slots). A smaller arena of the prompt loan ladder
/// (the 512-row rung carves the literal 8-slot ring below `stream_all_min`) uses the first `arena_slots` events: slot
/// `i` is `i % arena_slots`, so the surplus events stay idle. A schedule with fewer events than the ring needs is
/// refused.
fn schedule_serves_ring(schedule_slots: usize, arena_slots: usize) -> bool {
    arena_slots <= schedule_slots
}

#[cfg(test)]
mod schedule_tests {
    use super::schedule_serves_ring;

    #[test]
    fn a_smaller_ring_uses_the_first_events_of_a_larger_schedule() {
        assert!(schedule_serves_ring(384, 384));
        assert!(schedule_serves_ring(384, 8));
    }

    #[test]
    fn a_schedule_with_fewer_events_than_the_ring_is_refused() {
        assert!(!schedule_serves_ring(8, 384));
    }
}

impl<'read, 'ctx> Ring<'read, 'ctx> {
    pub(in super::super::super) fn new(
        context: &'ctx Context<'ctx>,
        read: &'read crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        schedule: &'read mut OriginalMmqCopySchedule<'ctx>,
        experts: RingExperts<'read, 'ctx>,
        groups: usize,
    ) -> Result<Self> {
        let RingExperts { layer, bank, formats, sources: spans } = experts;
        let shape = (layer, groups, spans.len());
        if let Err(e) = Self::validate_new(context, read, &bank, shape, &formats) {
            schedule.trace_refusal(layer, "new.validate", (spans.len(), (0, 0, 0, spans.len())), &e);
            return Err(e);
        }
        let (gu, down, blob) = Self::blob_geometry(&formats)?;
        let count = Self::admitted_slots(context, read, schedule, layer)?;
        let mut owner = Self::empty(context, read, bank, schedule, layer);
        let plan = RingPlan { layer, groups, formats, gu, down, blob, count };
        if let Err(primary) = owner.init(spans, &plan) {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(owner)
    }

    /// The arena's stage slot count, refused when the schedule has fewer slot events.
    fn admitted_slots(
        context: &'ctx Context<'ctx>,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        schedule: &OriginalMmqCopySchedule<'ctx>,
        layer: usize,
    ) -> Result<usize> {
        let admitted: &dyn RingArena = read;
        let count = admitted.stage_slots()?;
        schedule.validate_context(context)?;
        if !schedule_serves_ring(schedule.ring_slots(), count) {
            let e = Error::InvalidProjectionShape;
            schedule.trace_refusal(layer, "new.schedule_slots", (schedule.ring_slots(), (0, 0, count, 0)), &e);
            return Err(e);
        }
        Ok(count)
    }
}
