//! The batched guard leaves the status words of the separate launches, for a non-finite value anywhere.
use super::test_device_model::*;
use super::*;

// ------------------------------------------------------------------------------------------------ tests

#[test]
fn the_step_loses_exactly_the_adjacent_check_launches() {
    let step = draft_step();
    let merged = merge(step.clone(), 0);
    assert_eq!(checks_in(&merged), checks_in(&step));
    // runs of five (prefix guards), five (MLP GR outputs) and two (shared gate and up): 12 launches become 3
    assert_eq!(launches_in(&step) - launches_in(&merged), 9);
    assert_eq!(merged.iter().filter(|op| matches!(op, Op::Batch(_))).count(), 3);
}

#[test]
fn the_merged_schedule_expands_to_the_separate_one() {
    let step = draft_step();
    assert_eq!(expand(&merge(step.clone(), 0)), step);
}

#[test]
fn a_non_finite_value_anywhere_leaves_the_same_status_words() {
    let step = draft_step();
    let merged = merge(step.clone(), 0);
    let memory = blank();
    assert_eq!(run(&step, &memory, None), run(&merged, &memory, None));
    let (mut caught, mut missed) = (0, 0);
    for fault in faults(&step, &memory) {
        let separate = run(&step, &memory, Some(fault));
        let together = run(&merged, &memory, Some(fault));
        assert_eq!(separate, together, "fault {:?} after kernel {}", fault.value, fault.after);
        if separate.is_empty() { missed += 1 } else { caught += 1 }
    }
    // the model is not vacuous: most faults are caught, and the ones that are not (a buffer overwritten before its
    // check) are missed by both
    assert!(caught > 400 && missed > 0, "caught {caught}, missed {missed}");
}

/// Every kernel output, at the first, the last, the block edges and a middle element, with NaN, +Inf and -Inf.
fn faults(ops: &[Op], memory: &Memory) -> Vec<Fault> {
    let mut all = Vec::new();
    for op in ops {
        let Op::Kernel(after, buffers) = op else { continue };
        for &buffer in buffers {
            let len = memory.floats.get(&buffer).map_or_else(|| memory.scales[&buffer].len() * 2, Vec::len);
            let spots = [0, 1, 255, 256, 257, len / 2, len - 1].map(|e| e.min(len - 1));
            for element in spots {
                for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    all.push(Fault { after: *after, buffer, element, value });
                }
            }
        }
    }
    all
}

#[test]
fn every_status_word_stays_the_one_of_its_own_check() {
    let step = draft_step();
    let merged = merge(step.clone(), 0);
    let memory = blank();
    // a fault in a buffer raises the words of exactly the checks of that buffer after its last write, in both
    let fault = Fault { after: 13, buffer: buf(6), element: 9000, value: f32::NAN };
    let words = run(&merged, &memory, Some(fault));
    assert_eq!(words.keys().copied().collect::<Vec<_>>(), vec![flag(8)]);
    assert_eq!(words, run(&step, &memory, Some(fault)));
}

#[test]
fn runs_longer_than_a_launch_are_chunked_and_still_expand_to_the_original() {
    for n in [1usize, 2, 27, 28, 29, 56, 57, 70] {
        let ops: Vec<Op> = (0..n).map(|i| finite(i as u64 % 13, 4, i as u64)).collect();
        let merged = merge(ops.clone(), 0);
        assert_eq!(expand(&merged), ops, "run of {n}");
        let expected = n / MAX_ENTRIES + usize::from(n % MAX_ENTRIES != 0);
        assert_eq!(merged.len(), expected, "launches of a run of {n}");
        assert!(merged.iter().all(|op| !matches!(op, Op::Batch(c) if c.len() < 2 || c.len() > MAX_ENTRIES)));
    }
}

#[test]
fn only_adjacent_checks_are_merged_and_everything_else_is_untouched() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..200 {
        let ops: Vec<Op> = (0..60)
            .map(|i| if next() % 3 == 0 { kernel(i, &[next() % 13]) } else { finite(next() % 13, 8, i as u64) })
            .collect();
        let keep = (next() % 10) as usize;
        let merged = merge(ops.clone(), keep);
        assert_eq!(expand(&merged), ops);
        assert_eq!(&merged[..keep.min(merged.len())], &ops[..keep.min(merged.len())].to_vec()[..], "items before keep");
        // between two batches or checks of the result there is a kernel: no two adjacent check launches remain unless
        // they are on both sides of the protected prefix
        for pair in merged.windows(2).skip(keep) {
            let is_check = |op: &Op| matches!(op, Op::Check(_) | Op::Batch(_));
            assert!(!(is_check(&pair[0]) && is_check(&pair[1])));
        }
    }
}

#[test]
fn the_protected_prefix_is_never_merged() {
    let ops = vec![finite(0, 4, 0), finite(1, 4, 1), finite(2, 4, 2), finite(3, 4, 3)];
    let merged = merge(ops.clone(), 2);
    assert_eq!(merged.len(), 3);
    assert_eq!(&merged[..2], &ops[..2]);
    assert!(matches!(&merged[2], Op::Batch(c) if c.len() == 2));
}

#[test]
fn the_descriptor_is_the_layout_the_kernel_reads() {
    let checks = [
        Check { kind: CheckKind::Finite, data: 0x1000, count: 10240, flag: 0x2004 },
        Check { kind: CheckKind::Q8Scale, data: 0x3000, count: 80, flag: 0x2008 },
    ];
    let launch = encode(&checks).unwrap();
    assert_eq!(launch.grid, [40, 2, 1]);
    assert_eq!(launch.words[..9], [2, 0x1000, 10240, 0x2004, 0, 0x3000, 80 | 1 << 32, 0x2008, 0]);
    assert!(launch.words[9..].iter().all(|w| *w == 0));
    let source = driver_source!("src/mtp_original_check_batch.cu");
    for needle in [
        "unsigned long long w[114]",
        "sizeof(CheckBatch) == 912",
        "b.w[1 + 4 * entry]",
        "b.w[2 + 4 * entry]",
        "b.w[3 + 4 * entry]",
        "meta & 0xffffffffull",
        "meta >> 32",
        "blockIdx.y",
        "!isfinite(reinterpret_cast<const float*>(data)[i])",
        "!isfinite(ds.x) || !isfinite(ds.y)",
        "atomicOr(status, 1)",
    ] {
        assert!(source.contains(needle), "kernel source lost `{needle}`");
    }
    assert_eq!(MAX_ENTRIES, 28);
}

#[test]
fn a_descriptor_that_the_kernel_could_misread_is_refused() {
    let ok = Check { kind: CheckKind::Finite, data: 0x1000, count: 4, flag: 0x2000 };
    assert!(encode(&[ok]).is_ok());
    assert!(encode(&[]).is_err());
    assert!(encode(&vec![ok; MAX_ENTRIES + 1]).is_err());
    assert!(encode(&[Check { count: 0, ..ok }]).is_err());
    assert!(encode(&[Check { count: i32::MAX as u32 + 1, ..ok }]).is_err());
    assert!(encode(&[Check { flag: 0x2001, ..ok }]).is_err());
    assert!(encode(&[Check { data: 0, ..ok }]).is_err());
}

#[test]
fn the_single_launch_grid_is_the_one_the_old_programs_used() {
    let c = |count| Check { kind: CheckKind::Finite, data: 8, count, flag: 4 };
    assert_eq!([c(1).single_grid(), c(256).single_grid(), c(257).single_grid(), c(12288).single_grid()], [1, 1, 2, 48]);
}
