//! Per-round checks over the request's whole token history, made proportional to what changed since the last round.
//!
//! The serve loop keeps the committed tokens of a request twice (the controller's `consumed` and the ledger's
//! `committed`) and, every round, authenticated them against each other and range-checked all of them again: five
//! passes over up to 262,144 `i32` per round (about 0.15 ms at 247k tokens, growing linearly with the context). Both
//! sequences only ever GROW inside one request (a token is appended when a window commits; nothing rewrites a committed
//! token), so a pass that succeeded over the first `n` tokens of a buffer stays true for them and only the tokens
//! appended since need examining.
//!
//! A [`PrefixMemo`] records `(address, length)` of the buffer a check last passed over, plus three of its tokens
//! (first, middle, last) as a cheap identity probe against a different buffer that happens to reuse the address. The
//! next check starts at that length when it sees the same address, the same probe tokens and a buffer at least as long
//! (a reallocated, shorter or different buffer starts over at 0), and every `FULL_EVERY`-th use examines everything
//! again, so an in-place rewrite of an old token (nothing does this; the owners are append-only) would still be found
//! within a bounded number of rounds. The checks are assertions: an answer that passes is the same answer as before;
//! the only difference is that a corrupted old prefix, which cannot happen through the owners' interfaces, is reported
//! up to `FULL_EVERY` rounds later instead of at once.

/// How many consecutive partial checks may pass before the whole history is examined again (about 1/32 of the former
/// cost).
pub(crate) const FULL_EVERY: u32 = 32;
/// The `key` of an equality memo (a range memo is keyed by its vocabulary, which is positive).
const EQUAL_KEY: i32 = -1;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PrefixMemo {
    address: usize,
    len: usize,
    partial: u32,
    probe: [i32; 3],
    /// What the remembered pass checked (the vocabulary of a range check): a pass for another criterion does not carry
    /// over.
    key: i32,
}

fn probe_of(tokens: &[i32]) -> [i32; 3] {
    match tokens.len() {
        0 => [0; 3],
        n => [tokens[0], tokens[n / 2], tokens[n - 1]],
    }
}

impl PrefixMemo {
    pub(crate) const fn new() -> Self {
        Self { address: 0, len: 0, partial: 0, probe: [0; 3], key: 0 }
    }
    /// The index the next check of `tokens` would start at: everything before it passed on an earlier use of the same
    /// buffer.
    #[cfg(test)]
    pub(crate) fn start(&self, tokens: &[i32]) -> usize {
        self.start_for(tokens, self.key)
    }
    fn start_for(&self, tokens: &[i32], key: i32) -> usize {
        if self.len == 0
            || self.key != key
            || self.address != tokens.as_ptr() as usize
            || tokens.len() < self.len
            || self.partial >= FULL_EVERY
            || probe_of(&tokens[..self.len]) != self.probe
        {
            0
        } else {
            self.len
        }
    }
    /// The check of `tokens[start..]` passed: the whole of `tokens` has now passed.
    fn passed_for(&mut self, tokens: &[i32], start: usize, key: i32) {
        self.key = key;
        self.partial = if start == 0 { 0 } else { self.partial + 1 };
        self.address = tokens.as_ptr() as usize;
        self.len = tokens.len();
        self.probe = probe_of(tokens);
    }
    /// A check failed: nothing about this buffer is remembered.
    pub(crate) fn forget(&mut self) {
        *self = Self::new();
    }
    /// `tokens` all lie in `0..vocabulary`, examining only what the memo has not seen.
    pub(crate) fn in_range(&mut self, tokens: &[i32], vocabulary: i32) -> bool {
        let start = self.start_for(tokens, vocabulary);
        if tokens[start..].iter().any(|&t| !(0..vocabulary).contains(&t)) {
            self.forget();
            return false;
        }
        self.passed_for(tokens, start, vocabulary);
        true
    }
    /// `a == b`, examining only what the memo has not seen. The memo follows `a` (the longer-lived buffer is the
    /// caller's choice); `b` is the other owner's buffer, only appended to as well.
    pub(crate) fn equal(&mut self, a: &[i32], b: &[i32]) -> bool {
        if a.len() != b.len() {
            return false;
        }
        let start = self.start_for(a, EQUAL_KEY);
        if a[start..] != b[start..] {
            self.forget();
            return false;
        }
        self.passed_for(a, start, EQUAL_KEY);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_first_use_examines_everything_and_a_grown_buffer_only_its_new_tail() {
        let mut v: Vec<i32> = Vec::with_capacity(64);
        v.extend(0..10);
        let mut m = PrefixMemo::new();
        assert_eq!(m.start(&v), 0);
        assert!(m.in_range(&v, 100));
        v.extend(10..14);
        assert_eq!(m.start(&v), 10, "only the four appended tokens");
        assert!(m.in_range(&v, 100));
        assert_eq!(m.start(&v), 14, "an unchanged buffer needs no examination");
    }

    #[test]
    fn a_new_address_a_shorter_buffer_or_a_failure_starts_over() {
        let mut v: Vec<i32> = (0..10).collect();
        let mut m = PrefixMemo::new();
        assert!(m.in_range(&v, 100));
        let w = v.clone();
        assert_eq!(m.start(&w), 0, "another buffer with the same contents is not the remembered one");
        assert_eq!(m.start(&v[..5]), 0, "a shorter view of the same address");
        v.truncate(4);
        assert_eq!(m.start(&v), 0);
        let mut m = PrefixMemo::new();
        assert!(m.in_range(&w, 100));
        assert!(!m.in_range(&w, 5), "tokens 5.. are out of range");
        assert_eq!(m.start(&w), 0, "a failed check is not remembered");
    }

    #[test]
    fn a_different_buffer_at_the_same_address_is_caught_by_the_probe() {
        let mut v: Vec<i32> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let mut m = PrefixMemo::new();
        assert!(m.in_range(&v, 100));
        // the same allocation now holds other tokens (as a freed and reused buffer would): first, middle or last differ
        for at in [0usize, 4, 7] {
            let saved = v[at];
            v[at] = 99;
            assert_eq!(m.start(&v), 0, "probe position {at}");
            v[at] = saved;
        }
        assert_eq!(m.start(&v), 8);
    }

    #[test]
    fn the_examined_tail_finds_a_bad_token_and_a_bad_old_token_waits_for_the_next_full_pass() {
        let mut v: Vec<i32> = Vec::with_capacity(4096);
        v.extend(0..100);
        let mut m = PrefixMemo::new();
        assert!(m.in_range(&v, 1000));
        // a bad token appended: found at once
        v.push(-1);
        assert!(!m.in_range(&v, 1000));
        v.pop();
        assert!(m.in_range(&v, 1000));
        // an old token rewritten in place (no owner does this): found at the next full pass, within FULL_EVERY uses
        v[3] = 5000;
        let mut found_after = None;
        for round in 1..=(FULL_EVERY + 2) {
            v.push(7);
            if !m.in_range(&v, 1000) {
                found_after = Some(round);
                break;
            }
        }
        let round = found_after.expect("the full pass must find it");
        assert!(round <= FULL_EVERY + 1, "found after {round} rounds");
        assert!(round > 1, "a partial pass does not re-read the old prefix");
    }

    fn xorshift(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    /// Appends the same 1 to 7 random tokens to both buffers.
    fn grow_both(a: &mut Vec<i32>, b: &mut Vec<i32>, state: &mut u64) {
        let grow = 1 + (xorshift(state) % 7) as usize;
        for _ in 0..grow {
            let t = (xorshift(state) % 1000) as i32;
            a.push(t);
            b.push(t);
        }
    }

    fn assert_equality_follows_the_slices(m: &mut PrefixMemo, a: &[i32], b: &mut Vec<i32>, at: (i32, i32)) {
        let (case, round) = at;
        // a different token appended to one side only is a mismatch of the examined tail
        if round % 17 == 5 {
            let n = a.len();
            b[n - 1] ^= 1;
            assert!(!m.equal(a, b), "case {case} round {round}: the new tail differs");
            b[n - 1] ^= 1;
        }
        assert!(m.equal(a, b), "case {case} round {round}: equal buffers");
        assert_eq!(m.equal(a, b), a == b.as_slice());
        // lengths differ: never equal, whatever was remembered
        b.push(1);
        assert!(!m.equal(a, b));
        b.pop();
    }

    #[test]
    fn equality_examines_the_tail_and_agrees_with_the_slice_comparison_on_random_growth() {
        let mut state = 0x2545F4914F6CDD1Du64;
        for case in 0..50 {
            let mut a: Vec<i32> = Vec::with_capacity(5000);
            let mut b: Vec<i32> = Vec::with_capacity(5000);
            let mut m = PrefixMemo::new();
            for round in 0..200 {
                grow_both(&mut a, &mut b, &mut state);
                assert_equality_follows_the_slices(&mut m, &a, &mut b, (case, round));
            }
        }
    }

    #[test]
    fn a_full_pass_every_fixed_number_of_uses_bounds_the_work() {
        let mut v: Vec<i32> = Vec::with_capacity(1 << 16);
        v.extend(0..1000);
        let mut m = PrefixMemo::new();
        let mut examined = 0usize;
        for _ in 0..(FULL_EVERY as usize * 4) {
            v.push(1);
            let s = m.start(&v);
            examined += v.len() - s;
            assert!(m.in_range(&v, 10_000));
        }
        // 128 uses over a history of 1,000..1,128 tokens: one full pass per FULL_EVERY+1 uses, one new token otherwise
        assert!(examined < 5 * 1200 + 128 * 2, "examined {examined} tokens");
    }
}
