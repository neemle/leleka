//! Teacher forcing for the model quality gate (`docs/quality-gate.md`). Off unless a test installs a sequence.
//!
//! With a sequence installed (the full token list of a request: its prompt followed by the tokens another engine
//! produced) every verify window's picks are replaced by the sequence's tokens, so the engine decodes along that
//! text instead of its own. Window row `r` at absolute position `p` has consumed token `p + r` and predicts token
//! `p + r + 1`; the pick is `sequence[p + r + 1]` while the sequence reaches that far, and the engine's own argmax
//! after it. The speculative controller still verifies drafts against these picks, so acceptance, the stop token and
//! the length limit follow the forced text. The logits (and `LELEKA_TRACE_LOGPROBS` rows) of every row are the
//! engine's own; only the token that is committed next is replaced.
//!
//! Production code never installs a sequence: the only caller is the Original serve smoke
//! (`LELEKA_SMOKE_FORCE_DIR`), and with nothing installed [`apply`] is one uncontended lock and an empty check.
use std::sync::Mutex;

static FORCED: Mutex<Option<Vec<i32>>> = Mutex::new(None);

/// Install (or, with `None`, remove) the forced sequence: prompt followed by the tokens to force.
pub(crate) fn set(sequence: Option<Vec<i32>>) {
    *FORCED.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = sequence;
}

/// Replace the picks `ids[r]` of a window that starts at absolute `position` by the forced tokens. Returns how many
/// picks were replaced by a token different from the engine's own (the places where the engine disagrees).
pub(crate) fn apply(position: i64, ids: &mut [i32]) -> usize {
    let guard = FORCED.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(sequence) = guard.as_ref() else { return 0 };
    let Ok(first) = usize::try_from(position) else { return 0 };
    let mut changed = 0;
    for (row, pick) in ids.iter_mut().enumerate() {
        if let Some(&forced) = sequence.get(first + row + 1) {
            if *pick != forced {
                changed += 1;
            }
            *pick = forced;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    // One test touches the process-wide sequence (the harness runs tests on several threads).
    #[test]
    fn forcing_replaces_picks_by_absolute_position_and_stops_at_the_sequence_end() {
        set(None);
        let mut free = [5, 6, 7];
        assert_eq!(apply(10, &mut free), 0);
        assert_eq!(free, [5, 6, 7]);

        // sequence: positions 0..=6; a window at position 3 predicts tokens at 4, 5, 6, 7
        set(Some(vec![100, 101, 102, 103, 104, 105, 106]));
        let mut ids = [104, 9, 9, 9];
        assert_eq!(apply(3, &mut ids), 2, "rows 1 and 2 differ, row 3 is past the sequence");
        assert_eq!(ids, [104, 105, 106, 9], "the engine's own pick stands past the end of the sequence");

        let mut agree = [101, 102];
        assert_eq!(apply(0, &mut agree), 0);
        assert_eq!(agree, [101, 102]);

        let mut beyond = [1, 2];
        assert_eq!(apply(50, &mut beyond), 0);
        assert_eq!(beyond, [1, 2]);
        set(None);
        let mut after = [3];
        assert_eq!(apply(0, &mut after), 0);
        assert_eq!(after, [3]);
    }
}
