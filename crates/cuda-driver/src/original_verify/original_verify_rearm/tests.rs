//! Unit tests of the pure half of the re-arm (no device): the seed shapes, the bookkeeping a bank resets and the
//! memory a re-armed bank zeroes. The device half is exercised by the identity job.
use super::*;

const STATE_WORDS: usize = 128 * 48 * 128;
const HISTORY_WORDS: usize = 10240 * 3;
const PLE_HISTORY_WORDS: usize = 9 * 10240;

/// A seed of the 36 linear layers of Flash-Next, every layer the same two slices.
fn seed<'s>(state: &'s [f32], history: &'s [f32], ple: &'s [f32]) -> OriginalVerifyRearm<'s> {
    let all = |slice: &'s [f32]| -> &'s [&'s [f32]] { vec![slice; 36].leak() };
    OriginalVerifyRearm { gdn_states: all(state), gdn_histories: all(history), ple_history: ple }
}

#[test]
fn a_seed_of_the_exact_shapes_passes_and_every_other_shape_is_refused() {
    let (state, history, ple) =
        (vec![0.5f32; STATE_WORDS], vec![0.25f32; HISTORY_WORDS], vec![0.0f32; PLE_HISTORY_WORDS]);
    assert_eq!(seed(&state, &history, &ple).check_shapes(), Ok(()));
    assert_eq!(seed(&state, &history, &ple[1..]).check_shapes(), Err(Error::InvalidQwenShape));
    assert_eq!(seed(&state[1..], &history, &ple).check_shapes(), Err(Error::InvalidQwenShape));
    assert_eq!(seed(&state, &history[1..], &ple).check_shapes(), Err(Error::InvalidQwenShape));
    let mut histories = vec![history.as_slice(); 36];
    histories[35] = &history[..HISTORY_WORDS - 1];
    let one_short = OriginalVerifyRearm { gdn_histories: &histories, ..seed(&state, &history, &ple) };
    assert_eq!(one_short.check_shapes(), Err(Error::InvalidQwenShape));
}

#[test]
fn the_ple_history_goes_to_the_device_as_little_endian_f32() {
    let (state, history) = (vec![0.0f32; STATE_WORDS], vec![0.0f32; HISTORY_WORDS]);
    let mut ple = vec![0.0f32; PLE_HISTORY_WORDS];
    ple[0] = 1.0;
    ple[PLE_HISTORY_WORDS - 1] = -2.5;
    let bytes = seed(&state, &history, &ple).ple_history_bytes().unwrap();
    assert_eq!(bytes.len(), PLE_HISTORY_WORDS * 4);
    assert_eq!(bytes[..4], 1.0f32.to_le_bytes());
    assert_eq!(bytes[bytes.len() - 4..], (-2.5f32).to_le_bytes());
}

fn staged_once() -> Book {
    Book {
        staged: StagedWindow { t: 5, position: 1234, tokens: [9, 8, 7, 6, 5, 0, 0, 0], keep: 3 },
        generation: 41,
        released: true,
    }
}

#[test]
fn a_rearmed_book_has_nothing_staged_is_not_released_and_is_one_generation_on() {
    let book = staged_once().rearmed().unwrap();
    assert_eq!(book.staged, StagedWindow::EMPTY);
    assert_eq!(book.staged, StagedWindow { t: 0, position: 0, tokens: [0; 8], keep: 0 });
    assert!(!book.released);
    // a handle minted at generation 41 (a row or window of the previous request) no longer matches
    assert_eq!(book.generation, 42);
}

#[test]
fn every_rearm_advances_the_generation_by_exactly_one_and_the_counter_never_wraps() {
    let mut book = staged_once();
    for expected in 42..46 {
        book = book.rearmed().unwrap();
        assert_eq!(book.generation, expected);
    }
    let last = Book { generation: u64::MAX, ..staged_once() };
    assert_eq!(last.rearmed(), Err(Error::InvalidSize));
}

#[test]
fn a_re_armed_bank_zeroes_every_mapped_allocation_the_arena_and_the_profile_stamps() {
    let layout = OriginalVerifyLayout::new(kernels::test_geometry()).unwrap();
    let plan = ResetPlan::of(&layout, Some(profile_stamp_words(48) * 8));
    // all fifteen mapped allocations: the token/step/position words (0..=2), the commit record (3), the PLE rows (4),
    // the sampled ids (5), the CPU activation, id and weight rows (6..=8), the doorbell and the three flag words
    // (9..=12), the CPU output (13) and the published GPU plan (14)
    assert_eq!(plan.mapped, 15);
    assert!(layout.mapped_bytes.iter().all(|&bytes| bytes > 0));
    assert!(layout.mapped_bytes[9..=12].iter().all(|&bytes| bytes == 64));
    assert_eq!(plan.arena_bytes, layout.bytes);
    assert_eq!(plan.profile_bytes, Some(profile_stamp_words(48) * 8));
    assert_eq!(ResetPlan::of(&layout, None).profile_bytes, None);
}

#[test]
fn the_arena_plan_covers_the_spans_the_graphs_read_back_the_first_window() {
    let layout = OriginalVerifyLayout::new(kernels::test_geometry()).unwrap();
    // every span, including the snapshots the commit graph restores and the plan copy, lies inside the zeroed bytes
    for name in ["tail_snap", "hist_snap", "plan", "staging", "head_logits", "commit", "tok"] {
        let span = layout.span(name).unwrap();
        assert!(span.offset + span.bytes <= layout.bytes, "{name} is inside the arena");
    }
}
