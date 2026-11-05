//! Moved out of the parent module by STRA-338: fn run.

#[allow(unused_imports)]
use super::*;

pub(super) fn run(context: &Context<'_>, foreign: &Context<'_>) -> Result<Report> {
    let mut queue = Some(context.routed_resident_queue()?);
    let mut report = Report::default();
    let operation = (|| {
        let owner = queue.as_mut().ok_or(Error::ContextPoisoned)?;
        report.errors += usize::from(owner.allocated_bytes() != CHARGE);
        for t in [1usize, 64] {
            for gu in [
                RoutedFormat::IQ3_XXS,
                RoutedFormat::IQ2_S,
                RoutedFormat::IQ3_S,
                RoutedFormat::IQ4_XS,
            ] {
                for d in [RoutedFormat::IQ4_NL, RoutedFormat::Q2_0] {
                    case(context, foreign, owner, gu, d, t, false, &mut report)?;
                }
            }
        }
        case(
            context,
            foreign,
            owner,
            RoutedFormat::IQ3_XXS,
            RoutedFormat::IQ4_NL,
            5,
            true,
            &mut report,
        )?;
        report.errors +=
            usize::from(context.allocated_bytes() != CHARGE || foreign.allocated_bytes() != 0);
        Ok(report)
    })();
    let close = queue.take().map_or(Ok(()), RoutedResidentQueue::close);
    drop(queue);
    combine(operation, close)
}
