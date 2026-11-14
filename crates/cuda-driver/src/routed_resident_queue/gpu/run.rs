//! Driver of the routed resident queue GPU proof: runs every gate/up and down format pair at 1 and 64 columns
//! plus one fault case on a single queue, then checks the allocation charge and closes the queue.

use super::{CHARGE, CaseSpec, Context, Error, Report, Result, RoutedFormat, RoutedResidentQueue, case, combine};

pub(super) fn run(context: &Context<'_>, foreign: &Context<'_>) -> Result<Report> {
    let mut queue = Some(context.routed_resident_queue()?);
    let mut report = Report::default();
    let operation = (|| {
        let owner = queue.as_mut().ok_or(Error::ContextPoisoned)?;
        report.errors += usize::from(owner.allocated_bytes() != CHARGE);
        for t in [1usize, 64] {
            for gu in [RoutedFormat::IQ3_XXS, RoutedFormat::IQ2_S, RoutedFormat::IQ3_S, RoutedFormat::IQ4_XS] {
                for d in [RoutedFormat::IQ4_NL, RoutedFormat::Q2_0] {
                    let spec = CaseSpec { gate_up: gu, down: d, columns: t, has_faults: false };
                    case(context, foreign, owner, spec, &mut report)?;
                }
            }
        }
        let faulty =
            CaseSpec { gate_up: RoutedFormat::IQ3_XXS, down: RoutedFormat::IQ4_NL, columns: 5, has_faults: true };
        case(context, foreign, owner, faulty, &mut report)?;
        report.errors += usize::from(context.allocated_bytes() != CHARGE || foreign.allocated_bytes() != 0);
        Ok(report)
    })();
    let close = queue.take().map_or(Ok(()), RoutedResidentQueue::close);
    drop(queue);
    combine(operation, close)
}
