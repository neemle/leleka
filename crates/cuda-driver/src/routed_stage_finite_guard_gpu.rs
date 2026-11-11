//! Complete-byte component proof only; no model, row, cache or producer certificate.
use super::*;
use crate::Device;

const ENABLE: &str = "LELEKA_STRA172_RUN_ROUTED_FINITE_GUARD";
const STAGES: [RoutedFiniteStage; 4] =
    [RoutedFiniteStage::Gate, RoutedFiniteStage::Up, RoutedFiniteStage::Hidden, RoutedFiniteStage::Down];

#[derive(Default, Debug)]
struct Report {
    checks: usize,
    original_words: usize,
    unchanged_words: usize,
    disagreements: usize,
    faults: usize,
    resets: usize,
    guards: usize,
    refusals: usize,
    witness_errors: usize,
}

fn bytes(words: usize) -> Vec<u8> {
    (0..words)
        .flat_map(|i| {
            let bits = match i % 9 {
                0 => 0x8000_0000u32, // negative zero
                1 => 0,
                2 => 1, // smallest positive subnormal
                3 => 0x8000_0001,
                4 => 0x7f7f_ffff, // largest finite
                5 => 0xff7f_ffff,
                _ => (((i % 127) as f32 - 63.0) / 16.0).to_bits(),
            };
            bits.to_le_bytes()
        })
        .collect()
}

fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.len()];
    buffer.copy_to(&mut bytes)?;
    Ok(bytes)
}

fn compare(
    owner: &mut RoutedStageFiniteGuard<'_>,
    input: &DeviceBuffer<'_>,
    stage: RoutedFiniteStage,
    columns: usize,
    report: &mut Report,
) -> Result<()> {
    // The unchanged original full-D2H/is_finite check completes FIRST.
    let original = read(input)?;
    let reference = original.as_chunks::<4>().0.iter().all(|word| f32::from_le_bytes(*word).is_finite());
    report.original_words += original.len() / 4;
    let actual = owner.check_stage(input, stage, columns)?;
    report.checks += 1;
    report.disagreements += usize::from(actual != reference);
    report.witness_errors += usize::from(owner.context.is_poisoned() || owner.failed);
    let status = read(owner.status.as_ref().ok_or(Error::ContextPoisoned)?)?;
    report.witness_errors += usize::from(u32::from_le_bytes(status.as_chunks::<4>().0[0]) != u32::from(!reference));
    let after = read(input)?;
    for (a, b) in original.as_chunks::<4>().0.iter().zip(after.as_chunks::<4>().0) {
        report.unchanged_words += 1;
        report.disagreements += usize::from(a != b);
    }
    Ok(())
}

fn whole_stage(
    context: &Context<'_>,
    owner: &mut RoutedStageFiniteGuard<'_>,
    stage: RoutedFiniteStage,
    columns: usize,
    report: &mut Report,
) -> Result<()> {
    let words = stage.words(columns)? as usize;
    let valid = bytes(words);
    let mut input = context.allocate(valid.len())?;
    let operation = whole_stage_checks(owner, &mut input, &valid, (stage, columns), report);
    combine(operation, input.release())
}
fn whole_stage_checks(
    owner: &mut RoutedStageFiniteGuard<'_>,
    input: &mut DeviceBuffer<'_>,
    valid: &[u8],
    (stage, columns): (RoutedFiniteStage, usize),
    report: &mut Report,
) -> Result<()> {
    let words = valid.len() / 4;
    input.copy_from(valid)?;
    compare(owner, input, stage, columns, report)?;
    // Both interior and final words independently exercise every NaN/Inf
    // class; each valid reset is compared to the old path again.
    for index in [words / 2, words - 1] {
        for bits in [0x7fc0_0001u32, 0x7f80_0000, 0xff80_0000] {
            let fault = StageFault { word_index: index, bits, valid };
            fault_cycle(owner, input, fault, StageCase { stage, columns }, report)?;
        }
    }
    // A stale status must be reset even when no source word is invalid.
    owner.status.as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&u32::MAX.to_le_bytes())?;
    compare(owner, input, stage, columns, report)?;
    report.resets += 1;
    Ok(())
}
/// One word of a valid stage input replaced by an invalid bit pattern, with the valid bytes that restore it.
#[derive(Clone, Copy)]
struct StageFault<'a> {
    word_index: usize,
    bits: u32,
    valid: &'a [u8],
}
/// The stage and the column count a finite-guard check runs on.
#[derive(Clone, Copy)]
struct StageCase {
    stage: RoutedFiniteStage,
    columns: usize,
}
/// One invalid word, then the valid rewrite; each is compared to the old path.
fn fault_cycle(
    owner: &mut RoutedStageFiniteGuard<'_>,
    input: &mut DeviceBuffer<'_>,
    fault: StageFault<'_>,
    case: StageCase,
    report: &mut Report,
) -> Result<()> {
    let StageFault { word_index: index, bits, valid } = fault;
    let StageCase { stage, columns } = case;
    input.copy_from_range(index * 4, &bits.to_le_bytes())?;
    compare(owner, input, stage, columns, report)?;
    report.faults += 1;
    input.copy_from(valid)?;
    compare(owner, input, stage, columns, report)?;
    report.resets += 1;
    Ok(())
}

fn refused(result: Result<bool>, report: &mut Report) -> Result<()> {
    report.guards += 1;
    match result {
        Err(Error::InvalidProjectionShape | Error::ContextMismatch) => {
            report.refusals += 1;
            Ok(())
        }
        Ok(_) => {
            report.witness_errors += 1;
            Ok(())
        }
        Err(error) => Err(error),
    }
}

/// The buffers an admission probe allocates, released after it.
#[derive(Default)]
struct Probes<'a> {
    short: Option<DeviceBuffer<'a>>,
    long: Option<DeviceBuffer<'a>>,
    other: Option<DeviceBuffer<'a>>,
}
fn admission(
    context: &Context<'_>,
    foreign: &Context<'_>,
    owner: &mut RoutedStageFiniteGuard<'_>,
    report: &mut Report,
) -> Result<()> {
    let mut input = context.allocate(2560)?;
    let mut probes = Probes::default();
    let operation = admission_checks((context, foreign), owner, (&mut input, &mut probes), report);
    let mut cleanup = input.release();
    for buffer in probes.short.into_iter().chain(probes.long).chain(probes.other) {
        cleanup = combine(cleanup, buffer.release());
    }
    combine(operation, cleanup)
}
fn admission_checks<'a>(
    (context, foreign): (&'a Context<'_>, &'a Context<'_>),
    owner: &mut RoutedStageFiniteGuard<'_>,
    (input, probes): (&mut DeviceBuffer<'a>, &mut Probes<'a>),
    report: &mut Report,
) -> Result<()> {
    input.copy_from(&bytes(640))?;
    for count in [0, 65, usize::MAX] {
        refused(owner.check_stage(input, RoutedFiniteStage::Gate, count), report)?;
    }
    refused(owner.check_stage(input, RoutedFiniteStage::Down, 1), report)?;
    size_refusals((context, foreign), owner, probes, report)?;
    // Every admission refusal leaves the actual owner usable and unpoisoned.
    compare(owner, input, RoutedFiniteStage::Gate, 1, report)
}
/// A short, a long and a foreign stage buffer are refused.
fn size_refusals<'a>(
    (context, foreign): (&'a Context<'_>, &'a Context<'_>),
    owner: &mut RoutedStageFiniteGuard<'_>,
    probes: &mut Probes<'a>,
    report: &mut Report,
) -> Result<()> {
    let short = probes.short.insert(context.allocate(2556)?);
    let long = probes.long.insert(context.allocate(2564)?);
    refused(owner.check_stage(short, RoutedFiniteStage::Gate, 1), report)?;
    refused(owner.check_stage(long, RoutedFiniteStage::Gate, 1), report)?;
    let other = probes.other.insert(foreign.allocate(2560)?);
    refused(owner.check_stage(other, RoutedFiniteStage::Gate, 1), report)
}

fn run(context: &Context<'_>, foreign: &Context<'_>) -> Result<Report> {
    let mut owner = Some(context.routed_stage_finite_guard()?);
    let mut report = Report::default();
    let operation = (|| {
        let guard = owner.as_mut().ok_or(Error::ContextPoisoned)?;
        report.witness_errors += usize::from(guard.allocated_bytes() != 4);
        for stage in STAGES {
            for columns in [1, 64] {
                whole_stage(context, guard, stage, columns, &mut report)?;
            }
        }
        admission(context, foreign, guard, &mut report)?;
        report.witness_errors += usize::from(context.allocated_bytes() != 4);
        report.witness_errors += usize::from(foreign.allocated_bytes() != 0);
        Ok(report)
    })();
    let cleanup = owner.take().map_or(Ok(()), RoutedStageFiniteGuard::close);
    drop(owner);
    combine(operation, cleanup)
}

/// A context three bytes short of the guard refuses it and stays empty.
fn tiny_refusal(device: &Device<'_>, report: &mut Report) -> Result<()> {
    let tiny = device.create_context(3)?;
    let attempt = tiny.routed_stage_finite_guard();
    report.guards += 1;
    report.refusals += usize::from(matches!(&attempt, Err(Error::BudgetExceeded)));
    report.witness_errors += usize::from(tiny.allocated_bytes() != 0);
    drop(attempt);
    tiny.close()
}
fn run_and_tiny(device: &Device<'_>, context: &Context<'_>, foreign: &Context<'_>) -> Result<Report> {
    let mut report = run(context, foreign)?;
    tiny_refusal(device, &mut report)?;
    Ok(report)
}
fn assert_report(report: &Report) {
    assert_eq!(report.checks, 113);
    assert_eq!(report.faults, 48);
    assert_eq!(report.resets, 56);
    assert_eq!(report.guards, 8);
    assert_eq!(report.refusals, report.guards);
    assert_eq!(report.original_words, report.unchanged_words);
    assert!(report.original_words > 4_000_000);
    assert_eq!(report.disagreements, 0);
    assert_eq!(report.witness_errors, 0);
    eprintln!(
        "ROUTED-FINITE checks={} words={} faults={} resets={} guards={} disagreements=0 allocated=0 \
         context_closed=true",
        report.checks, report.original_words, report.faults, report.resets, report.guards
    );
}
#[test]
#[ignore]
fn original_first_complete_routed_finite_stages_reset_and_cleanup() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("CUDA driver");
    let device = driver.device(0).expect("CUDA device");
    let context = device.create_context(2 * 1024 * 1024).expect("bounded context");
    let foreign = match device.create_context(2 * 1024 * 1024) {
        Ok(value) => value,
        Err(primary) => {
            let cleanup = context.close();
            panic!("foreign Context: {primary:?}; cleanup={cleanup:?}");
        }
    };
    let operation = run_and_tiny(&device, &context, &foreign);
    let allocated = context.allocated_bytes();
    let foreign_allocated = foreign.allocated_bytes();
    let poisoned = context.is_poisoned() || foreign.is_poisoned();
    let cleanup = combine(context.close(), foreign.close());
    let report = combine(operation, cleanup).expect("guard fixture and all Context cleanup");
    // All assertions and publication follow actual guard/buffer/Context teardown.
    assert_eq!(allocated, 0);
    assert_eq!(foreign_allocated, 0);
    assert!(!poisoned);
    assert_report(&report);
}
