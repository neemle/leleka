//! The ahead gather asks for exactly the rows the window's own fold asks for.

use super::*;

/// `InputStage::original_window_ple`'s fold: row `i` sees the last two tokens of `predecessors ++ tokens[..i]`.
fn folded_before(predecessors: [i32; 2], tokens: &[i32]) -> Vec<[i32; 2]> {
    let mut before = predecessors;
    let mut out = Vec::new();
    for &token in tokens {
        out.push(before);
        before = [before[1], token];
    }
    out
}

#[test]
fn the_predecessors_of_every_input_match_the_window_fold() {
    let start = WindowStart { first: 700, before: [-1, 12] };
    let drafted = [101, 102, 103, 104, 105, 106, 107];
    for len in 0..=drafted.len() {
        let mut tokens = vec![start.first];
        tokens.extend_from_slice(&drafted[..len]);
        let want = folded_before(start.before, &tokens);
        for (k, want) in want.iter().enumerate() {
            assert_eq!(window_before(start, k, &drafted[..len]), *want, "input {k} of {len} drafts");
            assert_eq!(window_input(start, k, &drafted[..len]), tokens[k]);
        }
    }
}

#[test]
fn a_row_is_gathered_only_for_a_known_token_and_never_past_eight_inputs() {
    assert!(enabled(PleOnChain::On, true, false));
    assert!(enabled(PleOnChain::Verify, true, false));
    assert!(!enabled(PleOnChain::Off, true, false));
    assert!(!enabled(PleOnChain::On, false, false));
    assert!(!enabled(PleOnChain::On, true, true));
}
