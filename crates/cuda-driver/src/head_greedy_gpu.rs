//! One changed-boundary proof: the old complete host scan always runs FIRST.
//! No inference/cancellation/model/speed certificate is manufactured here.
use super::*;

fn old_greedy(bytes: &[u8]) -> Option<(u32, f32)> {
    assert_eq!(bytes.len(), SOURCE_BYTES);
    let mut best = None;
    for (index, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let value = f32::from_le_bytes(*word);
        if !value.is_finite() {
            return None;
        }
        if best.is_none_or(|(_, previous)| value > previous) {
            best = Some((index as u32, value));
        }
    }
    best
}
fn original_first(source: &mut DeviceBuffer<'_>, workspace: &mut HeadGreedyWorkspace<'_>, values: &[u32]) -> usize {
    let bytes: Vec<u8> = values.iter().flat_map(|word| word.to_le_bytes()).collect();
    source.copy_from(&bytes).unwrap();
    let mut original = vec![0; SOURCE_BYTES];
    source.copy_to(&mut original).unwrap();
    assert_eq!(original, bytes);
    let expected = old_greedy(&original);
    let before = workspace.context.allocated_bytes();
    let actual = workspace.select(source).unwrap();
    match (expected, actual) {
        (None, None) => {}
        (Some((index, value)), Some(actual)) => {
            assert_eq!(actual.vocabulary_index(), index);
            let key = actual.ordered_key();
            let bits = if key & 0x8000_0000 != 0 { key ^ 0x8000_0000 } else { !key };
            assert_eq!(f32::from_bits(bits), value);
            if value == 0.0 {
                assert_eq!(bits, 0);
            }
        }
        _ => panic!("completed whole-vocabulary result differs from original"),
    }
    assert_eq!(workspace.context.allocated_bytes(), before);
    let mut after = vec![0; SOURCE_BYTES];
    source.copy_to(&mut after).unwrap();
    assert_eq!(after, original);
    WORDS
}

fn case_value(case: usize, i: usize) -> u32 {
    match case {
        0 => (-(1.0 + (i % 1703) as f32 / 128.0)).to_bits(),
        1 => {
            if i.is_multiple_of(2) {
                0x8000_0000
            } else {
                0
            }
        }
        2 => 0x8000_0001 + (i % 0x007f_ffff) as u32,
        3 => 0xff7f_ffff,
        4 => {
            let n = (i as u32).wrapping_mul(2654435761).wrapping_add(17);
            (n & 0x807f_ffff) | (((i % 255) as u32) << 23)
        }
        5 => (-1.0f32).to_bits(),
        _ => unreachable!(),
    }
}

fn case_values(case: usize) -> Vec<u32> {
    let mut values: Vec<u32> = (0..WORDS).map(|i| case_value(case, i)).collect();
    match case {
        2 => {
            values[257] = 0x007f_ffff;
            values[WORDS - 1] = 0x007f_ffff;
        }
        3 => {
            values[1] = 0x7f7f_ffff;
            values[WORDS - 1] = 0x7f7f_ffff;
        }
        5 => values[WORDS - 1] = 1.0f32.to_bits(),
        _ => {}
    }
    values
}

/// Returns (products, complete host words).
fn run_cases(source: &mut DeviceBuffer<'_>, workspace: &mut HeadGreedyWorkspace<'_>) -> (usize, usize) {
    let mut products = 0usize;
    let mut words = 0usize;
    for case in 0..6 {
        let values = case_values(case);
        // Poison stale output bytes, not transport. Successful coverage must
        // overwrite every physical group/status/result on each actual call.
        for buffer in workspace.buffers.iter_mut().flatten() {
            buffer.copy_from(&vec![0xff; buffer.len()]).unwrap();
        }
        words += original_first(source, workspace, &values);
        products += 1;
        words += original_first(source, workspace, &values);
        products += 1;
    }
    (products, words)
}

/// Returns (products, complete host words, finite refusals).
fn run_faults(source: &mut DeviceBuffer<'_>, workspace: &mut HeadGreedyWorkspace<'_>) -> (usize, usize, usize) {
    let (mut products, mut words, mut faults) = (0, 0, 0);
    for index in [0, 255, 256, WORDS / 2 + 17, WORDS - 1] {
        for fault in [0x7fc0_0001, 0xffc0_0001, 0x7f80_0000, 0xff80_0000] {
            let mut values = vec![0u32; WORDS];
            values[index] = fault;
            words += original_first(source, workspace, &values);
            products += 1;
            faults += 1;
            values[index] = 0x8000_0000;
            words += original_first(source, workspace, &values);
            products += 1;
        }
    }
    (products, words, faults)
}

fn release_all(
    short: DeviceBuffer<'_>,
    other: DeviceBuffer<'_>,
    source: DeviceBuffer<'_>,
    workspace: HeadGreedyWorkspace<'_>,
) {
    short.release().unwrap();
    other.release().unwrap();
    source.release().unwrap();
    workspace.close().unwrap();
}

fn close_contexts(context: Context<'_>, foreign: Context<'_>, small: Context<'_>) {
    assert_eq!(context.allocated_bytes(), 0);
    assert_eq!(foreign.allocated_bytes(), 0);
    small.synchronize().unwrap();
    foreign.synchronize().unwrap();
    context.synchronize().unwrap();
    small.close().unwrap();
    foreign.close().unwrap();
    context.close().unwrap();
}

#[test]
#[ignore = "Root serially admits the one new whole-vocabulary integer selection proof"]
fn original_first_complete_greedy_ties_finite_reset_guards_and_cleanup() {
    assert!(std::env::var("LELEKA_STRA172_RUN_HEAD_GREEDY").is_ok_and(|v| v == "yes"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(4 * 1024 * 1024).unwrap();
    let foreign = device.create_context(2 * 1024 * 1024).unwrap();
    let small = device.create_context(HEAD_GREEDY_WORKSPACE_BYTES - 1).unwrap();
    assert!(matches!(small.head_greedy_workspace(), Err(Error::BudgetExceeded)));
    assert_eq!(small.allocated_bytes(), 0);
    let mut workspace = context.head_greedy_workspace().unwrap();
    assert_eq!(workspace.allocated_bytes(), 11_652);
    let mut source = context.allocate(SOURCE_BYTES).unwrap();
    let other = foreign.allocate(SOURCE_BYTES).unwrap();
    let short = context.allocate(SOURCE_BYTES - 4).unwrap();
    assert!(matches!(workspace.select(&other), Err(Error::ContextMismatch)));
    assert!(matches!(workspace.select(&short), Err(Error::InvalidQwenShape)));
    let (mut products, mut words) = run_cases(&mut source, &mut workspace);
    let (fault_products, fault_words, faults) = run_faults(&mut source, &mut workspace);
    products += fault_products;
    words += fault_words;
    release_all(short, other, source, workspace);
    close_contexts(context, foreign, small);
    println!(
        "head greedy changed-boundary PASS products={products} complete_host_words={words} finite_refusals={faults} \
         guards=3 allocated=0 inference=false speed=false transport_fault_injection=false"
    );
}
