//! The command lists of a draft step with merged checks: the adapters recognise exactly the separate check launches,
//! the merged lists stand for the separate ones, and the sealed batch asset is the one the kernel source builds.
use super::*;
use crate::sealed_ptx::test_support::{assert_nvcc_13_2_86, assert_real_sm120_ptx, one_byte_corrupted};
use leleka_cuda_model::draft_check_batch::{BATCH_WORDS, ENTRY_WORDS};

/// What a command is, for comparing a list before and after merging.
#[derive(Debug, PartialEq)]
enum Item {
    Check(Check),
    Other(usize, usize),
}

fn single_shape(count: u32) -> LaunchShape {
    LaunchShape::new([count.div_ceil(THREADS), 1, 1], [THREADS, 1, 1], 0)
}

fn tail_check_command(index: usize, buffer: u64, count: i32, slot: u64) -> FullCommand {
    let args = vec![F::U64(buffer), F::I32(count), F::U64(0x9000 + 4 * slot)];
    FullCommand { asset: TAIL_CHECKS, index, shape: single_shape(count as u32), args: FA::new(args).unwrap() }
}

fn tail_other(asset: usize, index: usize) -> FullCommand {
    let shape = LaunchShape::new([1, 1, 1], [32, 1, 1], 0);
    FullCommand { asset, index, shape, args: FA::new(vec![F::U64(8)]).unwrap() }
}

fn prefix_check_command(index: usize, buffer: u64, count: i32, slot: u64) -> ScalarCommand {
    let args = Arguments::new(vec![Arg::U64(buffer), Arg::I32(count), Arg::U64(0x9000 + 4 * slot)]).unwrap();
    ScalarCommand::Kernel { asset: PREFIX_CHECKS, index, shape: single_shape(count as u32), args }
}

fn prefix_other(asset: usize, index: usize) -> ScalarCommand {
    let shape = LaunchShape::new([1, 1, 1], [32, 1, 1], 0);
    ScalarCommand::Kernel { asset, index, shape, args: Arguments::new(vec![Arg::U64(8)]).unwrap() }
}

/// Decodes a batched command's descriptor back into the checks it stands for.
fn decode(words: &[u64; BATCH_WORDS], shape: &LaunchShape) -> Vec<Check> {
    let entries = words[0] as usize;
    assert!(entries >= 2, "a batch of one is never built");
    assert_eq!(shape.dims.grid[1] as usize, entries);
    assert_eq!((shape.dims.block, shape.shared), ([THREADS, 1, 1], 0));
    (0..entries)
        .map(|e| {
            let meta = words[2 + ENTRY_WORDS * e];
            let kind = if meta >> 32 == 1 { CheckKind::Q8Scale } else { CheckKind::Finite };
            Check { kind, data: words[1 + ENTRY_WORDS * e], count: meta as u32, flag: words[3 + ENTRY_WORDS * e] }
        })
        .collect()
}

fn tail_items(commands: &[FullCommand]) -> Vec<Item> {
    let mut items = Vec::new();
    for c in commands {
        if c.asset == BATCH_ASSET {
            items.extend(decode(c.args.gr_words().unwrap(), &c.shape).into_iter().map(Item::Check));
        } else {
            items.push(tail_check(c).map_or(Item::Other(c.asset, c.index), Item::Check));
        }
    }
    items
}

fn prefix_items(commands: &[ScalarCommand]) -> Vec<Item> {
    let mut items = Vec::new();
    for c in commands {
        let ScalarCommand::Kernel { asset, index, shape, args } = c else { panic!("copy") };
        if *asset == BATCH_ASSET {
            items.extend(decode(args.gr_words().unwrap(), shape).into_iter().map(Item::Check));
        } else {
            items.push(prefix_check(c).map_or(Item::Other(*asset, *index), Item::Check));
        }
    }
    items
}

fn tail_list() -> Vec<FullCommand> {
    vec![
        tail_other(13, 5),
        tail_check_command(0, 0x1000, 12288, 0),
        tail_other(16, 0),
        tail_check_command(0, 0x2000, 6144, 1),
        tail_check_command(0, 0x3000, 10240, 7),
        tail_check_command(1, 0x4000, 192, 5),
        tail_check_command(0, 0x5000, 4, 10),
        tail_other(13, 6),
        tail_check_command(0, 0x6000, 2560, 11),
    ]
}

#[test]
fn the_tail_list_loses_the_adjacent_check_launches_and_nothing_else() {
    let list = tail_list();
    let before = tail_items(&list);
    let merged = merge_tail(list).unwrap();
    assert_eq!(tail_items(&merged), before);
    // 9 commands: kernel, check, kernel, 4 adjacent checks (one batch), kernel, check
    assert_eq!(merged.len(), 6);
    assert_eq!(merged.iter().filter(|c| c.asset == BATCH_ASSET).count(), 1);
}

#[test]
fn the_prefix_list_keeps_its_first_commands_and_merges_the_rest() {
    let list = vec![
        prefix_other(0, 11),
        prefix_check_command(11, 0x1000, 2560, 0),
        prefix_check_command(11, 0x2000, 2560, 1),
        prefix_other(3, 0),
        prefix_check_command(11, 0x3000, 2560, 6),
        prefix_check_command(12, 0x4000, 80, 6),
        prefix_check_command(11, 0x5000, 10240, 7),
    ];
    let before = prefix_items(&list);
    let merged = prefix_items(&merge_prefix(list).unwrap());
    assert_eq!(merged, before);
    let list = vec![
        prefix_other(0, 11),
        prefix_check_command(11, 0x1000, 2560, 0),
        prefix_check_command(11, 0x2000, 2560, 1),
        prefix_check_command(11, 0x3000, 2560, 2),
    ];
    // index 1 is not merged (the native embedding is captured by command index), 2 and 3 are
    let merged = merge_prefix(list).unwrap();
    assert_eq!(merged.len(), 3);
    assert!(matches!(&merged[2], ScalarCommand::Kernel { asset, .. } if *asset == BATCH_ASSET));
}

#[test]
fn only_the_exact_separate_check_launches_are_recognised() {
    let good = tail_check_command(0, 0x1000, 600, 3);
    assert_eq!(tail_check(&good), Some(Check { kind: CheckKind::Finite, data: 0x1000, count: 600, flag: 0x900c }));
    // another kernel of the module, another module, a different grid, other arguments, a negative count
    let mut other_entry = tail_check_command(0, 0x1000, 600, 3);
    other_entry.index = 2;
    let mut other_module = tail_check_command(0, 0x1000, 600, 3);
    other_module.asset = 17;
    let mut other_grid = tail_check_command(0, 0x1000, 600, 3);
    other_grid.shape = LaunchShape::new([4, 1, 1], [THREADS, 1, 1], 0);
    let mut shared = tail_check_command(0, 0x1000, 600, 3);
    shared.shape = LaunchShape::new([3, 1, 1], [THREADS, 1, 1], 16);
    let mut extra_arg = tail_check_command(0, 0x1000, 600, 3);
    extra_arg.args = FA::new(vec![F::U64(0x1000), F::I32(600), F::U64(0x900c), F::I32(1)]).unwrap();
    let negative = tail_check_command(0, 0x1000, -1, 3);
    for command in [&other_entry, &other_module, &other_grid, &shared, &extra_arg, &negative] {
        assert!(tail_check(command).is_none());
    }
    assert_eq!(tail_check(&tail_check_command(1, 0x2000, 20, 5)).unwrap().kind, CheckKind::Q8Scale);
}

#[test]
fn a_command_that_is_not_a_check_is_never_swallowed() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..100 {
        let list: Vec<FullCommand> = (0..40)
            .map(|i| match next() % 4 {
                0 => tail_other(13, (next() % 5) as usize),
                1 => tail_check_command(1, 0x1000 * (i + 1), 20 + (next() % 500) as i32, i % 30),
                _ => tail_check_command(0, 0x1000 * (i + 1), 1 + (next() % 12000) as i32, i % 30),
            })
            .collect();
        let before = tail_items(&list);
        assert_eq!(tail_items(&merge_tail(list).unwrap()), before);
    }
}

#[test]
fn the_check_kernels_are_the_entries_the_lists_name() {
    let (_, tail) = symbols::ASSETS[TAIL_CHECKS];
    assert_eq!(tail[TAIL_CHECK_ENTRIES.0], c"mtp_original_finite");
    assert_eq!(tail[TAIL_CHECK_ENTRIES.1], c"mtp_original_q8_guard");
    assert_eq!(TAIL_ENTRIES[PREFIX_CHECK_ENTRIES.0], c"mtp_original_finite");
    assert_eq!(TAIL_ENTRIES[PREFIX_CHECK_ENTRIES.1], c"mtp_original_q8_guard");
}

#[test]
fn the_batch_asset_is_the_sealed_ptx_of_its_source() {
    let (ptx, entries) = symbols::CHECK_BATCH;
    assert_eq!(entries, [c"mtp_original_check_batch"]);
    assert!(crate::sealed_ptx::pinned(ptx, Some(symbols::CHECK_BATCH_PIN)).is_some());
    assert!(crate::sealed_ptx::pinned(one_byte_corrupted(ptx), Some(symbols::CHECK_BATCH_PIN)).is_none());
    assert_real_sm120_ptx("check batch", ptx, ["mtp_original_check_batch"]);
    assert_nvcc_13_2_86("check batch", ptx);
    let text = std::str::from_utf8(&ptx[..ptx.len() - 1]).unwrap();
    assert!(text.contains("mtp_original_check_batch_param_0[912]"), "one 114-word by-value parameter");
    assert_eq!(text.matches(".entry").count(), 1);
    assert_eq!(text.matches("atom.global.or.b32").count(), 2, "one atomicOr per kind, as the single kernels");
}
