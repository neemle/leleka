//! Which cached conversation a prompt should continue (pure policy, no model).
//!
//! A worker can keep the keys and values of several conversations in "slots". With a pool of agents sending requests
//! one after the other, the right slot is not simply the one with the longest common prefix: continuing a slot that
//! the prompt only partly matches cuts off the rest of its cache (`Model::prefill_reuse` truncates to the common
//! prefix), and that rest may be another agent's whole history. So the choice is:
//!
//! 1. A slot that is entirely a prefix of the prompt (the same agent's next turn, or a retry) is continued in place;
//!    nothing is lost. The longest such slot wins, ties go to the most recently used.
//! 2. Otherwise the slot sharing the longest prefix is the donor. Continuing it would drop its tail (everything it
//!    holds past the shared part); copying the shared part into another slot drops that slot's whole content instead.
//!    The cheaper loss in cached tokens wins: a new agent that shares only the system prompt and tools with others
//!    gets a copy of that part in a free (or least recently used) slot and leaves the donor intact, while an agent
//!    whose own history changed slightly continues its slot and loses only the changed tail.
//! 3. A prompt sharing nothing takes a new slot, then an empty one, then the least recently used.
//!
//! The first token of a prompt that no slot can supply is always computed, as is the last token of every prompt, so a
//! reusable prefix is at most `prompt.len() - 1` tokens.

/// What the planner needs to know about one slot.
pub struct SlotView<'a> {
    /// The tokens whose keys and values the slot holds (empty for a slot that was never used).
    pub tokens: &'a [u32],
    /// Larger is more recent.
    pub last_used: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    /// Run the prompt in `slot`, keeping the longest prefix it shares with the slot's tokens.
    Continue { slot: usize },
    /// Run the prompt in `slot`, whose content is not worth keeping. An index equal to the number of slots means a
    /// new slot.
    Fresh { slot: usize },
    /// Copy the first `len` tokens of slot `from` into slot `into` (replacing its content; an index equal to the
    /// number of slots means a new slot), then run the prompt in `into`. `from` keeps everything.
    Copy {
        from: usize,
        into: usize,
        len: usize,
    },
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// A slot index and how many prompt tokens it can supply.
type Match = (usize, usize);

/// Pick the slot for `prompt` among `slots`, of which at most `max_slots` may exist.
pub fn choose(slots: &[SlotView<'_>], max_slots: usize, prompt: &[u32]) -> Choice {
    let max_slots = max_slots.max(slots.len()).max(1);
    let cap = prompt.len().saturating_sub(1);
    let more_recent =
        |candidate: usize, best: usize| slots[candidate].last_used > slots[best].last_used;

    // (slot, reusable tokens) of the best slot that is wholly a prefix of the prompt, and of the best other one
    let mut whole: Option<Match> = None;
    let mut partial: Option<Match> = None;
    for (index, slot) in slots.iter().enumerate() {
        let shared = common(slot.tokens, prompt);
        let reusable = shared.min(cap);
        if reusable == 0 {
            continue;
        }
        let best = if shared == slot.tokens.len() {
            &mut whole
        } else {
            &mut partial
        };
        let better = match *best {
            None => true,
            Some((other, tokens)) => {
                reusable > tokens || (reusable == tokens && more_recent(index, other))
            }
        };
        if better {
            *best = Some((index, reusable));
        }
    }

    if let Some((slot, reusable)) = whole
        && partial.is_none_or(|(_, other)| reusable >= other)
    {
        return Choice::Continue { slot };
    }

    // a slot to overwrite: a new one, an empty one, else the least recently used (never `keep`)
    let victim = |keep: Option<usize>| -> Option<(usize, usize)> {
        if slots.len() < max_slots {
            return Some((slots.len(), 0));
        }
        let candidates = slots
            .iter()
            .enumerate()
            .filter(|(index, _)| Some(*index) != keep);
        let empty = candidates
            .clone()
            .find(|(_, slot)| slot.tokens.is_empty())
            .map(|(index, _)| index);
        let chosen = empty.or_else(|| {
            candidates
                .min_by_key(|(index, slot)| (slot.last_used, *index))
                .map(|(index, _)| index)
        })?;
        Some((chosen, slots[chosen].tokens.len()))
    };

    if let Some((donor, reusable)) = partial {
        let tail = slots[donor].tokens.len() - reusable;
        if let Some((into, lost)) = victim(Some(donor))
            && lost < tail
        {
            return Choice::Copy {
                from: donor,
                into,
                len: reusable,
            };
        }
        return Choice::Continue { slot: donor };
    }
    let (slot, _) = victim(None).expect("at least one slot can be used");
    Choice::Fresh { slot }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(tokens: &[u32], last_used: u64) -> SlotView<'_> {
        SlotView { tokens, last_used }
    }

    fn range(from: u32, to: u32) -> Vec<u32> {
        (from..to).collect()
    }

    #[test]
    fn a_single_slot_behaves_as_before() {
        let held = range(0, 100);
        // extension: continue
        let mut prompt = held.clone();
        prompt.extend(1000..1010);
        assert_eq!(
            choose(&[view(&held, 1)], 1, &prompt),
            Choice::Continue { slot: 0 }
        );
        // partial overlap: the only slot is used in place whatever it loses
        let mut diverging = range(0, 50);
        diverging.extend(2000..2010);
        assert_eq!(
            choose(&[view(&held, 1)], 1, &diverging),
            Choice::Continue { slot: 0 }
        );
        // no overlap: the same slot, freshly
        assert_eq!(
            choose(&[view(&held, 1)], 1, &range(500, 520)),
            Choice::Fresh { slot: 0 }
        );
    }

    #[test]
    fn each_agent_finds_its_own_slot_whatever_the_order() {
        let a = range(0, 300);
        let b = range(10_000, 10_400);
        let slots = [view(&a, 1), view(&b, 2)];
        let mut next_a = a.clone();
        next_a.extend(50_000..50_020);
        let mut next_b = b.clone();
        next_b.extend(60_000..60_020);
        assert_eq!(choose(&slots, 2, &next_b), Choice::Continue { slot: 1 });
        assert_eq!(choose(&slots, 2, &next_a), Choice::Continue { slot: 0 });
    }

    #[test]
    fn a_new_agent_copies_the_shared_system_prompt_and_leaves_the_donor_intact() {
        let a: Vec<u32> = range(0, 100).into_iter().chain(1000..1400).collect();
        let mut c = range(0, 100);
        c.extend(7000..7050);
        // room for another slot: copy into a new one
        assert_eq!(
            choose(&[view(&a, 1)], 4, &c),
            Choice::Copy {
                from: 0,
                into: 1,
                len: 100
            }
        );
        // no room: the least recently used other slot is overwritten, not the donor
        let b = range(20_000, 20_300);
        let slots = [view(&a, 1), view(&b, 5)];
        assert_eq!(
            choose(&slots, 2, &c),
            Choice::Copy {
                from: 0,
                into: 1,
                len: 100
            }
        );
        let slots = [view(&a, 9), view(&b, 5)];
        assert_eq!(
            choose(&slots, 2, &c),
            Choice::Copy {
                from: 0,
                into: 1,
                len: 100
            }
        );
        // the donor is the older slot: it is still never the victim
        let slots = [view(&a, 1), view(&b, 5)];
        let Choice::Copy { into, .. } = choose(&slots, 2, &c) else {
            panic!("a copy was expected")
        };
        assert_ne!(into, 0);
    }

    #[test]
    fn an_agent_whose_history_changed_a_little_continues_its_slot_and_keeps_the_others() {
        let a = range(0, 5000);
        let b = range(20_000, 23_000);
        // the same agent, the last 100 tokens of its previous turn were rewritten
        let mut prompt = range(0, 4900);
        prompt.extend(9000..9300);
        let slots = [view(&a, 3), view(&b, 1)];
        assert_eq!(choose(&slots, 2, &prompt), Choice::Continue { slot: 0 });
    }

    #[test]
    fn a_short_shared_prefix_does_not_destroy_a_long_history_when_a_slot_is_free() {
        let a = range(0, 5000);
        let mut prompt = range(0, 60);
        prompt.extend(9000..9300);
        let slots = [view(&a, 3)];
        assert_eq!(
            choose(&slots, 3, &prompt),
            Choice::Copy {
                from: 0,
                into: 1,
                len: 60
            }
        );
    }

    #[test]
    fn a_whole_slot_beats_a_longer_partial_match_only_when_it_reuses_at_least_as_much() {
        let own = range(0, 40);
        let other: Vec<u32> = range(0, 200).into_iter().chain(5000..5500).collect();
        let mut prompt = range(0, 200);
        prompt.extend(8000..8010);
        // the other agent's slot shares 200 tokens, the own slot only 40: copy the longer prefix
        let slots = [view(&own, 9), view(&other, 1)];
        assert_eq!(
            choose(&slots, 3, &prompt),
            Choice::Copy {
                from: 1,
                into: 2,
                len: 200
            }
        );
        // reversed sizes: the whole slot wins and is continued
        let own = range(0, 300);
        let mut prompt = range(0, 320);
        prompt.extend(8000..8010);
        let slots = [view(&own, 1), view(&other, 9)];
        assert_eq!(choose(&slots, 3, &prompt), Choice::Continue { slot: 0 });
    }

    #[test]
    fn the_longest_whole_slot_wins_and_ties_go_to_the_most_recent() {
        let short = range(0, 100);
        let long = range(0, 250);
        let mut prompt = range(0, 400);
        prompt.push(99_999);
        assert_eq!(
            choose(&[view(&short, 9), view(&long, 1)], 2, &prompt),
            Choice::Continue { slot: 1 }
        );
        let twin = range(0, 250);
        assert_eq!(
            choose(&[view(&long, 1), view(&twin, 2)], 2, &prompt),
            Choice::Continue { slot: 1 }
        );
    }

    #[test]
    fn an_identical_retry_reuses_all_but_the_last_token_in_place() {
        let held = range(0, 100);
        assert_eq!(
            choose(&[view(&held, 1)], 2, &held),
            Choice::Continue { slot: 0 }
        );
        // one-token prompts have nothing to reuse
        assert_eq!(
            choose(&[view(&held, 1)], 1, &[0]),
            Choice::Fresh { slot: 0 }
        );
    }

    #[test]
    fn a_prompt_sharing_nothing_takes_a_new_then_an_empty_then_the_oldest_slot() {
        let a = range(0, 50);
        let b = range(100, 150);
        let prompt = range(900, 950);
        assert_eq!(
            choose(&[view(&a, 1)], 3, &prompt),
            Choice::Fresh { slot: 1 }
        );
        let empty: [u32; 0] = [];
        assert_eq!(
            choose(&[view(&a, 1), view(&empty, 0)], 2, &prompt),
            Choice::Fresh { slot: 1 }
        );
        assert_eq!(
            choose(&[view(&a, 7), view(&b, 3)], 2, &prompt),
            Choice::Fresh { slot: 1 }
        );
        assert_eq!(
            choose(&[view(&a, 3), view(&b, 3)], 2, &prompt),
            Choice::Fresh { slot: 0 }
        );
    }

    #[test]
    fn a_prompt_shorter_than_the_cache_that_starts_it_is_a_partial_match() {
        // the agent resends a shorter history: continuing loses the tail, a free slot keeps it
        let held = range(0, 500);
        let prompt = range(0, 300);
        assert_eq!(
            choose(&[view(&held, 1)], 1, &prompt),
            Choice::Continue { slot: 0 }
        );
        assert_eq!(
            choose(&[view(&held, 1)], 2, &prompt),
            Choice::Copy {
                from: 0,
                into: 1,
                len: 299
            }
        );
    }
}
