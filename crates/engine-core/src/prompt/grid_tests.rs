//! Functions: `cuts`, `assert_cuts_sit_on_the_grid_and_a_resume_reads_the_rest`, `a_grid_puts_every_chunk_end_but_th...
//! Split out of `prompt` to keep its files under the line limit.

use super::*;

fn cuts(tokens: &[u32], resume: usize, o: PromptOptions, capacity: usize) -> Vec<(usize, usize)> {
    PromptPlan::new(tokens, ResumePoint::at(resume), None, PlanLimits::new(o, capacity))
        .unwrap()
        .filter(|a| a.path != PromptPath::FinalSeed)
        .map(|a| (a.first, a.count))
        .collect()
}

fn assert_cuts_sit_on_the_grid_and_a_resume_reads_the_rest(tokens: &[u32], o: PromptOptions, capacity: usize) {
    let full = cuts(tokens, 0, o, capacity);
    let (last, rest) = full.split_last().unwrap();
    assert!(rest.iter().all(|(first, count)| (first + count) % 512 == 0), "{capacity}: {full:?}");
    assert_eq!(last.0 + last.1, 4999);
    assert!(full.iter().all(|(_, count)| *count <= capacity.min(512)));
    // contiguous
    assert!(full.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0));
    // resuming on any grid point reads exactly the remaining chunks of the full read
    for resume in [512usize, 1024, 2560, 4608] {
        let read = cuts(tokens, resume, o, capacity);
        let expected: Vec<_> = full.iter().copied().filter(|(first, _)| *first >= resume).collect();
        assert_eq!(read, expected, "capacity {capacity} resume {resume}");
    }
}

#[test]
fn a_grid_puts_every_chunk_end_but_the_last_on_a_multiple_and_a_resume_on_the_grid_reads_the_same_chunks() {
    let o = PromptOptions {
        grid: 512,
        prompt_cache: false,
        turn_token: None,
        root_min: 0,
        force_batched: true,
        ..PromptOptions::original_mode17(262144)
    };
    let mut tokens = vec![7u32; 5000];
    // turn tokens must not add cuts (the prefix cache has no turn/root cuts)
    tokens[300] = 248_045;
    tokens[3000] = 248_045;
    for capacity in [512, 1024, 2048, 8192] {
        assert_cuts_sit_on_the_grid_and_a_resume_reads_the_rest(&tokens, o, capacity);
    }
    // a prompt that ends inside a block has a short last chunk, and a short prompt a single one
    assert_eq!(cuts(&tokens[..700], 0, o, 2048), vec![(0, 512), (512, 187)]);
    assert_eq!(cuts(&tokens[..100], 0, o, 2048), vec![(0, 99)]);
}

#[test]
fn a_grid_must_be_a_multiple_of_256_within_the_admitted_capacity() {
    let tokens = vec![1u32; 3000];
    for (grid, capacity, ok) in [
        (0, 1024, true),
        (256, 1024, true),
        (1024, 1024, true),
        (2048, 1024, false),
        (300, 2048, false),
        (512, 256, false),
    ] {
        let o = PromptOptions { grid, force_batched: true, ..PromptOptions::original_mode17(262144) };
        assert_eq!(
            PromptPlan::new(&tokens, ResumePoint::START, None, PlanLimits::new(o, capacity)).is_ok(),
            ok,
            "grid {grid} capacity {capacity}"
        );
    }
}

#[test]
fn grid_zero_is_the_originals_plan() {
    let o = PromptOptions { force_batched: true, ..PromptOptions::original_mode17(262144) };
    let tokens = vec![3u32; 5000];
    assert_eq!(cuts(&tokens, 0, o, 2048), vec![(0, 2048), (2048, 2048), (4096, 903)]);
    assert_eq!(cuts(&tokens, 1000, o, 2048), vec![(1000, 2048), (3048, 1951)]);
}
