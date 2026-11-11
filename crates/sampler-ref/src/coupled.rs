//! Coupled draft sampling arithmetic and the host penalty-history helpers.
//!
//! Sources: `engine/strata/include/strata/core/coupled_draft.hpp` (cell /
//! counter / ring arithmetic), `engine/strata/include/strata/kernels/sampler.hpp`
//! (`penalty_rows`) and the coupled kernels of `sampler.cu`
//! (`coupled_penalize_kernel`, `coupled_merge_kernel`).
//!
//! Counter rule (all positions are sequence indices): a verify window at
//! `pos0` draws row `t` with Philox counter `pos0 + t`; a draft made at MTP
//! cell `c` is checked by the row drawn at counter `c + 1`, whatever the
//! window size or accepted count. A draft is kept only when it EQUALS the
//! verifying row's pick, so the output is a function of the seed alone.

use crate::chain::{
    MAX_SELECT, Pick, SamplerParams, Selection, apply_penalties, pick_from_list, sampled_k, select_topk,
};

/// serve's `kPenaltyWindowCap` as mirrored by the draft ring.
pub const COUPLED_HIST_CAP: i32 = 4096;

/// MTP cell of chain step `j` after a window at `p` with `a` drafts accepted.
pub fn coupled_draft_cell(p: i64, a: i32, j: i32) -> i64 {
    p.wrapping_add(i64::from(a)).wrapping_add(i64::from(j))
}

/// Philox counter the verify window draws for the row that checks the draft
/// made at `cell` (`(uint64_t)(cell + 1)`).
pub fn coupled_draft_counter(cell: i64) -> u64 {
    cell.wrapping_add(1) as u64
}

/// Penalty window shared by the draft layer and the target:
/// `min(penalty_last_n, cap)`, 0 when penalties are off.
pub fn coupled_hist_len(penalty_last_n: i32, cap: i32) -> i32 {
    if penalty_last_n <= 0 {
        0
    } else if penalty_last_n < cap {
        penalty_last_n
    } else {
        cap
    }
}

/// Where draft `j`'s penalty window starts in the ring (base in
/// `[cap - h, cap)`, draft `i` written at `cap + i`).
pub fn coupled_hist_start(cap: i32, j: i32, h: i32) -> i32 {
    cap + j - h
}

/// `penalty_rows`: row `t` of the returned `T x h` matrix is the last `h`
/// tokens of `tail ++ window[0..=t]`, most recent LAST, `-1` in unused front
/// slots. `tail` is what the state consumed before the window, `window[0]`
/// the fed-back token and `window[1..]` the drafts.
pub fn penalty_rows(tail: &[i32], window: &[i32], rows: usize, h: usize) -> Vec<i32> {
    assert!(
        rows <= window.len(),
        "penalty_rows: window shorter than rows"
    );
    let n_tail = tail.len() as i64;
    let mut out = vec![-1i32; rows * h];
    for t in 0..rows {
        let row = &mut out[t * h..(t + 1) * h];
        let avail = n_tail + t as i64 + 1;
        let take = (h as i64).min(avail);
        for j in 0..take {
            let i = avail - take + j;
            row[(h as i64 - take + j) as usize] = if i < n_tail {
                tail[i as usize]
            } else {
                window[(i - n_tail) as usize]
            };
        }
    }
    out
}

/// `coupled_hist_base`: the ring base on the host, the last `h` tokens of
/// `tail ++ [next]`, `-1` padded in front. Empty when `h <= 0`.
pub fn coupled_hist_base(tail: &[i32], next: i32, h: i32) -> Vec<i32> {
    if h <= 0 {
        return Vec::new();
    }
    penalty_rows(tail, &[next], 1, h as usize)
}

/// Speculative acceptance (generate.cpp): `a` is the longest prefix of the
/// drafts `window[1..]` that equals the verify picks, `window[a + 1] == picks[a]`
/// while `a < T - 1`. Returns `a`; the window yields `a + 1` tokens.
pub fn accepted_drafts(window: &[i32], picks: &[i32]) -> usize {
    let t = window.len().min(picks.len());
    let mut a = 0;
    while a + 1 < t && window[a + 1] == picks[a] {
        a += 1;
    }
    a
}

/// The draft head: the maps between token ids and the head's subset entries, the vocabulary size they cover and the
/// request's sampler parameters.
#[derive(Clone, Copy)]
pub struct DraftHead<'a> {
    pub sub_to_id: Option<&'a [i32]>,
    pub id_to_sub: Option<&'a [i32]>,
    pub id_vocab: usize,
    pub params: &'a SamplerParams,
}

/// Draft `j` of a chain over a history ring of capacity `cap`: it is written to `ring[cap + j]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingSlot {
    pub cap: i32,
    pub j: i32,
}

/// What `coupled_draft_sample` produces for one draft.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftSample {
    /// Token id written to `*out_id` (after the optional subset -> id map).
    pub id: i32,
    /// Probability under the final distribution (`*out_prob`).
    pub prob: f32,
    /// Index in the draft head's subset (before mapping).
    pub sub_index: i32,
}

/// `coupled_penalize_kernel`: penalise `logits` (the draft head's `nv` logits)
/// in place for draft `j`, over the ring window `[cap + j - h, cap + j)`. Each
/// distinct subset entry is penalised once, with the count of its token id over
/// the whole window. A history token outside the subset has no logit here.
pub fn coupled_penalize(logits: &mut [f32], head: &DraftHead<'_>, ring: &[i32], slot: RingSlot) {
    let DraftHead {
        id_to_sub,
        id_vocab,
        params: p,
        ..
    } = *head;
    let RingSlot { cap, j } = slot;
    let h = coupled_hist_len(p.penalty_last_n, cap);
    if h <= 0 {
        return;
    }
    let start = coupled_hist_start(cap, j, h) as usize;
    let hrow = &ring[start..start + h as usize];
    let nv = logits.len();
    let mut seen = vec![false; nv];
    for &v in hrow {
        let Some(s) = subset_slot(v, id_to_sub, id_vocab, nv) else {
            continue;
        };
        if std::mem::replace(&mut seen[s], true) {
            continue;
        }
        let count = hrow.iter().filter(|&&x| x == v).count() as i32;
        logits[s] = apply_penalties(logits[s], count, p);
    }
}

/// Subset index of history token `v`, or `None` when it is outside the vocabulary or the subset.
fn subset_slot(v: i32, id_to_sub: Option<&[i32]>, id_vocab: usize, nv: usize) -> Option<usize> {
    if v < 0 || v as usize >= id_vocab {
        return None;
    }
    let s = id_to_sub.map_or(v, |m| m[v as usize]);
    (s >= 0 && (s as usize) < nv).then_some(s as usize)
}

/// `coupled_draft_sample`: draft `j` of the chain from one row of `nv` logits.
/// Penalises `logits` in place, selects the request's top_k, then runs the
/// target's tail with the Philox counter `coupled_draft_counter(step_rec0)`.
/// Writes the id to `ring[cap + j]` and returns it with its probability.
/// Greedy parameters take the argmax with probability 1 (the Original never
/// launches this for greedy, "defensively" it picks entry 0).
pub fn coupled_draft_sample(
    logits: &mut [f32],
    head: &DraftHead<'_>,
    ring: &mut [i32],
    slot: RingSlot,
    step_rec0: i32,
) -> DraftSample {
    coupled_penalize(logits, head, ring, slot);
    let RingSlot { cap, j } = slot;
    let mut p = *head.params;
    p.counter = coupled_draft_counter(i64::from(step_rec0));
    let k = sampled_k(p.top_k, logits.len());
    debug_assert!(k <= MAX_SELECT);
    // The split-part kernels run with default (empty) params: the penalties are already applied.
    let sel = select_topk(logits, k);
    let pick = draft_pick(&sel, &p);
    let s = pick.token;
    let id = head.sub_to_id.map_or(s, |m| m[s as usize]);
    ring[(cap + j) as usize] = id;
    DraftSample {
        id,
        prob: pick.prob,
        sub_index: s,
    }
}

/// The draft's pick: entry 0 for greedy parameters, otherwise the chain tail over the selection.
fn draft_pick(sel: &Selection, p: &SamplerParams) -> Pick {
    if p.greedy || p.temperature <= 0.0 {
        Pick {
            token: sel.ids[0],
            index: 0,
            n_keep: 1,
            prob: 1.0,
            uniform: 0.0,
        }
    } else {
        pick_from_list(sel, p, p.counter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) as u32
    }

    /// `check_chain` of coupled_draft_test.cpp: a draft's cell predicts its
    /// position in the next window, and its counter is the verifying row's.
    fn check_chain(p: i64, a: i32, n: i32, p_next: i64) {
        for j in 0..n {
            let cell = coupled_draft_cell(p, a, j);
            assert_eq!(cell + 2, p_next + i64::from(j) + 1);
            assert_eq!(coupled_draft_counter(cell), (p_next + i64::from(j)) as u64);
        }
    }

    #[test]
    fn serve_style_decode_counters() {
        let mut s = 20260930u64;
        for run in 0..200i64 {
            let mut p = 100 + run * 37;
            let mut t = 1u32;
            for _ in 0..300 {
                let a = (lcg(&mut s) % t) as i32;
                let p_next = p + i64::from(a) + 1;
                check_chain(p, a, 7, p_next);
                p = p_next;
                t = 1 + lcg(&mut s) % 8;
            }
        }
        let mut p = 1i64;
        while p < 5000 {
            check_chain(p - 1, 0, 7, p);
            p += 13;
        }
    }

    fn check_ring_history(s: &mut u64, cap: i32, h: i32, n_consumed: usize, n_drafts: usize) {
        let consumed: Vec<i32> = (0..n_consumed).map(|_| (lcg(s) % 1000) as i32).collect();
        let drafts: Vec<i32> = (0..n_drafts).map(|_| (lcg(s) % 1000) as i32).collect();
        let next = (lcg(s) % 1000) as i32;
        let mut ring = vec![888_888i32; cap as usize + n_drafts];
        let base = coupled_hist_base(&consumed, next, h);
        ring[(cap - h) as usize..cap as usize].copy_from_slice(&base);
        let mut window = vec![next];
        window.extend_from_slice(&drafts);
        let rows = penalty_rows(&consumed, &window, window.len(), h as usize);
        for (j, &draft) in drafts.iter().enumerate() {
            let st = coupled_hist_start(cap, j as i32, h) as usize;
            assert_eq!(&ring[st..st + h as usize], &rows[j * h as usize..(j + 1) * h as usize]);
            ring[cap as usize + j] = draft;
        }
    }

    #[test]
    fn ring_history_equals_penalty_rows() {
        let mut s = 99u64;
        for cap in [8i32, 64, COUPLED_HIST_CAP] {
            for h in [1i32, 3, 8, cap] {
                if h > cap {
                    continue;
                }
                for n_consumed in [0usize, 1, 2, 5, 7, 20, 100, 5000] {
                    for n_drafts in [1usize, 3, 7] {
                        check_ring_history(&mut s, cap, h, n_consumed, n_drafts);
                    }
                }
            }
        }
    }

    #[test]
    fn window_length_matches_the_target() {
        for pln in [-1i32, 0, 1, 64, 4095, 4096, 4097, 100_000] {
            let hist_n = pln.clamp(0, 4096);
            let target = if hist_n > 0 { pln.min(hist_n) } else { 0 };
            assert_eq!(coupled_hist_len(pln, COUPLED_HIST_CAP), target);
        }
    }

    #[test]
    fn penalty_rows_matches_plain_definition() {
        let tail = [10, 11, 12];
        let window = [20, 21, 22];
        let rows = penalty_rows(&tail, &window, 3, 5);
        assert_eq!(&rows[0..5], &[-1, 10, 11, 12, 20]);
        assert_eq!(&rows[5..10], &[10, 11, 12, 20, 21]);
        assert_eq!(&rows[10..15], &[11, 12, 20, 21, 22]);
        let none = penalty_rows(&[], &[7], 1, 3);
        assert_eq!(none, vec![-1, -1, 7]);
    }

    #[test]
    fn acceptance_is_exact_match_prefix() {
        // window = [x, d0, d1, d2]; picks[a] must equal window[a + 1]
        assert_eq!(accepted_drafts(&[5, 1, 2, 3], &[1, 2, 9, 0]), 2);
        assert_eq!(accepted_drafts(&[5, 1, 2, 3], &[0, 2, 3, 0]), 0);
        assert_eq!(accepted_drafts(&[5, 1, 2, 3], &[1, 2, 3, 0]), 3);
        assert_eq!(accepted_drafts(&[5], &[1]), 0);
    }

    fn pinned_chain_params() -> SamplerParams {
        SamplerParams {
            top_k: 12,
            top_p: 0.9,
            temperature: 0.8,
            seed: 31337,
            penalty_last_n: 4,
            penalty_repeat: 1.3,
            ..SamplerParams::default()
        }
    }

    #[test]
    fn draft_sample_appends_to_ring_and_matches_target_pick_for_same_counter() {
        // Same logits, same chain, same counter => the draft equals the target's pick.
        let nv = 40usize;
        let logits: Vec<f32> = (0..nv).map(|i| ((i * 37 % 11) as f32) * 0.37 - 1.0).collect();
        let p = pinned_chain_params();
        let cap = 16i32;
        let mut ring = vec![-1i32; cap as usize + 4];
        ring[(cap - 3) as usize..cap as usize].copy_from_slice(&[3, 5, 3]);
        let cell = 99i64;
        let mut l = logits.clone();
        let head = DraftHead {
            sub_to_id: None,
            id_to_sub: None,
            id_vocab: nv,
            params: &p,
        };
        let slot = RingSlot { cap, j: 0 };
        let d = coupled_draft_sample(&mut l, &head, &mut ring, slot, cell as i32);
        assert_eq!(ring[cap as usize], d.id);
        // the target's verify row: history row = the same window, counter = cell + 1
        let hist = &ring[(cap - 4) as usize..cap as usize];
        let target = SamplerParams {
            counter: coupled_draft_counter(cell),
            ..p
        };
        let want = crate::chain::sample_row(&logits, hist, &target, 0).unwrap();
        assert_eq!(d.id, want);
        assert!(d.prob > 0.0 && d.prob <= 1.0);
    }
}
